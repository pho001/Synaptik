import groovy.json.JsonSlurper
import java.io.File
import java.security.MessageDigest
import java.util.HexFormat
import java.util.Locale
import java.util.Properties
import org.gradle.api.tasks.Exec
import org.gradle.api.tasks.JavaExec
import org.gradle.api.tasks.SourceSetContainer
import org.gradle.api.tasks.testing.Test

// The XLA backend owns its pinned native compiler and runtime resources.
dependencies {
    add("api", project(":runtime"))
    add("implementation", project(":compilers:stablehlo"))
    add("testImplementation", project(":artifact"))
    add("testImplementation", project(":training"))
    add("testImplementation", project(":nn"))
}

val nativeResourcePath = "io/github/pho001/synaptik/xla/internal/native"
val nativeLockFile = layout.projectDirectory.file("src/main/resources/$nativeResourcePath/toolchain.properties")
val hostOs = System.getProperty("os.name").lowercase(Locale.ROOT)
val hostArch = System.getProperty("os.arch").lowercase(Locale.ROOT)
val nativeHost = when {
    hostOs.contains("mac") && hostArch in listOf("aarch64", "arm64") -> "macos-arm64"
    hostOs.contains("linux") && hostArch in listOf("aarch64", "arm64") -> "linux-aarch64"
    hostOs.contains("linux") && hostArch in listOf("amd64", "x86_64") -> "linux-x86_64"
    hostOs.contains("windows") && hostArch in listOf("amd64", "x86_64") -> "windows-amd64"
    else -> error("The fixed XLA CPU distribution does not support $hostOs/$hostArch")
}
// Resolve through the build's PATH, not the daemon launcher's native PATH.
val pythonExecutable = providers.environmentVariable("PATH").getOrElse("")
    .split(File.pathSeparatorChar).asSequence()
    .map { File(it, if (hostOs.contains("windows")) "python3.exe" else "python3") }
    .firstOrNull { it.isFile && it.canExecute() }?.absolutePath
    ?: error("Preparing the pinned XLA dependency requires Python 3.12+ on PATH")
val generatedNativeResources = layout.buildDirectory.dir("generated/pjrtResources")
val preparePjrtCpu by tasks.registering(Exec::class) {
    group = "build"
    description = "Prepares the checksum-pinned original upstream cyxla CPU wheel"
    val nativeSources = layout.projectDirectory.dir("src/main/resources/$nativeResourcePath")
    inputs.files(nativeLockFile, nativeSources.file("pjrt_c_api.h"), nativeSources.file("prepare-cpu.py"))
    inputs.property("nativeHost", nativeHost)
    outputs.dir(generatedNativeResources)
    // Python is a dependency BUILD tool only. Runtime loading/execution is Java FFM.
    // A standard Exec task retains configuration-cache compatibility.
    commandLine(pythonExecutable, nativeSources.file("prepare-cpu.py").asFile.absolutePath,
        "--cache", layout.buildDirectory.dir("toolchain").get().asFile.absolutePath,
        "--output", generatedNativeResources.get().asFile.absolutePath)
    workingDir(layout.projectDirectory)
}

val metalLockFile = layout.projectDirectory.file("src/main/resources/$nativeResourcePath/graft-metal.properties")
val metalNoticeResources = layout.projectDirectory.dir("src/main/resources/META-INF/native-notices/graft-metal")
val generatedMetalResources = layout.buildDirectory.dir("generated/metalResources")
val prepareGraftMetal by tasks.registering(Exec::class) {
    group = "build"
    description = "Prepares the pinned experimental Graft Metal wheel on Apple Silicon hosts"
    val script = layout.projectDirectory.file("src/main/resources/$nativeResourcePath/prepare-metal.py")
    inputs.files(metalLockFile, script)
    inputs.dir(metalNoticeResources)
    inputs.property("nativeHost", nativeHost)
    outputs.dir(generatedMetalResources)
    enabled = nativeHost == "macos-arm64"
    commandLine(pythonExecutable, script.asFile.absolutePath,
        "--cache", layout.buildDirectory.dir("graft-wheel-cache").get().asFile.absolutePath,
        "--output", generatedMetalResources.get().asFile.absolutePath)
    workingDir(layout.projectDirectory)
}

val verifyGraftMetalNotices by tasks.registering {
    group = "verification"
    description = "Verifies exact upstream Graft license and dependency notices against their inventory"
    val directory = metalNoticeResources.asFile
    val lockFile = metalLockFile.asFile
    inputs.dir(directory)
    inputs.file(lockFile)
    doLast {
        val manifest = JsonSlurper().parse(File(directory, "manifest.json"), "UTF-8") as Map<*, *>
        require(manifest["schema_version"] == 1) { "Unsupported Graft notice schema" }
        val lock = Properties().apply { lockFile.inputStream().use { load(it) } }
        (manifest["pinned_toolchain"] as Map<*, *>).forEach { (key, value) ->
            require(lock.getProperty(key as String) == value) { "Stale Graft notice inventory: $key" }
        }
        val records = manifest["files"] as List<*>
        val paths = records.map { (it as Map<*, *>)["path"] as String }
        require(paths.size == paths.toSet().size) { "Duplicate Graft notice payload" }
        require(directory.walkTopDown().filter { it.isFile }
            .map { it.relativeTo(directory).invariantSeparatorsPath }.toSet() == paths.toSet() + "manifest.json") {
            "Graft notice payloads differ from inventory"
        }
        records.forEach { entry ->
            val record = entry as Map<*, *>
            val path = record["path"] as String
            val file = File(directory, path)
            require(file.canonicalPath.startsWith(directory.canonicalPath + File.separator)) {
                "Graft notice path escapes resource directory: $path"
            }
            require(file.length() == (record["bytes"] as Number).toLong()) { "Graft notice size mismatch: $path" }
            val digest = MessageDigest.getInstance("SHA-256")
            file.inputStream().use { stream ->
                val buffer = ByteArray(8192)
                var count = stream.read(buffer)
                while (count != -1) {
                    digest.update(buffer, 0, count)
                    count = stream.read(buffer)
                }
            }
            require(HexFormat.of().formatHex(digest.digest()) == record["sha256"]) {
                "Graft notice SHA-256 mismatch: $path"
            }
        }
    }
}

// Packaging-only notices deliberately do not participate in the native compiler
// fingerprint. Standard resources carry them in this JAR and, transitively, in
// both applications' install/ZIP/TAR distributions.
val nativeNoticeResources = layout.projectDirectory.dir(
    "src/main/resources/META-INF/native-notices/synaptik-pjrt-cpu")
val verifyNativeNotices by tasks.registering {
    group = "verification"
    description = "Checks the pinned native notice inventory and every packaged notice payload"
    val noticeDirectory = nativeNoticeResources.asFile
    val noticeLock = nativeLockFile.asFile
    inputs.dir(noticeDirectory)
    inputs.file(noticeLock)
    doLast {
        val manifest = JsonSlurper().parse(File(noticeDirectory, "manifest.json"), "UTF-8") as Map<*, *>
        require(manifest["schema_version"] == 1) { "Unsupported native notice manifest schema" }
        val lock = Properties().apply { noticeLock.inputStream().use { load(it) } }
        val pins = manifest["pinned_toolchain"] as Map<*, *>
        pins.forEach { (key, value) ->
            require(lock.getProperty(key as String) == value) {
                "Native notice inventory is stale for $key; refresh it from the pinned dependency closure"
            }
        }
        val entries = manifest["files"] as List<*>
        val paths = entries.map { (it as Map<*, *>)["path"] as String }
        require(paths.size == paths.toSet().size) { "Duplicate native notice payload" }
        val actualPaths = noticeDirectory.walkTopDown().filter { it.isFile }
            .map { it.relativeTo(noticeDirectory).invariantSeparatorsPath }.toSet()
        require(actualPaths == paths.toSet() + "manifest.json") {
            "Native notice payloads differ from the inventory"
        }
        entries.forEach { entry ->
            val record = entry as Map<*, *>
            val path = record["path"] as String
            val file = File(noticeDirectory, path)
            require(file.canonicalPath.startsWith(noticeDirectory.canonicalPath + File.separator)) {
                "Native notice path escapes its resource directory: $path"
            }
            require(file.length() == (record["bytes"] as Number).toLong()) {
                "Native notice length mismatch: $path"
            }
            val digest = MessageDigest.getInstance("SHA-256")
            file.inputStream().use { stream ->
                val buffer = ByteArray(8192)
                var count = stream.read(buffer)
                while (count != -1) {
                    digest.update(buffer, 0, count)
                    count = stream.read(buffer)
                }
            }
            require(HexFormat.of().formatHex(digest.digest()) == record["sha256"]) {
                "Native notice SHA-256 mismatch: $path"
            }
        }
    }
}

extensions.configure<SourceSetContainer> {
    named("main") {
        resources.srcDir(generatedNativeResources)
        if (nativeHost == "macos-arm64") resources.srcDir(generatedMetalResources)
        resources.exclude("**/prepare-cpu.py")
        resources.exclude("**/prepare-metal.py")
    }
}
tasks.named("processResources") { dependsOn(preparePjrtCpu, verifyNativeNotices, prepareGraftMetal, verifyGraftMetalNotices) }
val nativeLibraries = listOf("*.dll", "*.so", "*.dylib")
val sdkJar = tasks.named<Jar>("jar")
val xlaMain = the<SourceSetContainer>().named("main")
val applicationJar = tasks.register<Jar>("applicationJar") {
    archiveFileName.set(sdkJar.flatMap { it.archiveFileName })
    destinationDirectory.set(layout.buildDirectory.dir("application-libs"))
    from(xlaMain.map { it.output })
    exclude(nativeLibraries.map { "$nativeResourcePath/**/$it" })
}
val applicationXlaDirectory = layout.buildDirectory.dir("application-xla")
val prepareXlaApplicationFiles = tasks.register<Sync>("prepareXlaApplicationFiles") {
    dependsOn(preparePjrtCpu)
    into(applicationXlaDirectory)
    from(applicationJar) { into("lib") }
    from(generatedNativeResources.map { it.dir("$nativeResourcePath/$nativeHost") }) {
        include(nativeLibraries)
        into("lib/xla-native")
    }
    if (nativeHost == "macos-arm64") {
        dependsOn(prepareGraftMetal)
        from(generatedMetalResources.map { it.dir("$nativeResourcePath/metal/$nativeHost") }) {
            include(nativeLibraries)
            into("lib/xla-native")
        }
    }
}
configurations.create("xlaApplicationFiles") {
    isCanBeConsumed = true
    isCanBeResolved = false
    outgoing.artifact(applicationXlaDirectory) { builtBy(prepareXlaApplicationFiles) }
}
tasks.named<Jar>("sourcesJar") {
    dependsOn(preparePjrtCpu, verifyNativeNotices, prepareGraftMetal, verifyGraftMetalNotices)
    exclude("$nativeResourcePath/$nativeHost/**", "$nativeResourcePath/metal/**")
    from(layout.projectDirectory.dir("src/main/resources/$nativeResourcePath")) {
        include("prepare-cpu.py", "prepare-metal.py")
        into(nativeResourcePath)
    }
}
tasks.named("check") { dependsOn(verifyNativeNotices, verifyGraftMetalNotices) }
tasks.withType<Test>().configureEach { jvmArgs("--enable-native-access=ALL-UNNAMED") }
tasks.withType<JavaExec>().configureEach { jvmArgs("--enable-native-access=ALL-UNNAMED") }
