import java.io.File
import java.util.Locale
import org.gradle.api.tasks.JavaExec
import org.gradle.api.tasks.SourceSetContainer
import org.gradle.api.tasks.testing.Test

// Compiler subprocesses exist only at compilation; invocation uses the C HAL/VM
// bridge and retains device buffers across calls and executable lifetimes.
dependencies {
    add("api", project(":runtime"))
    add("implementation", project(":compilers:stablehlo"))
    add("testImplementation", project(":execution"))
}

val nativeSources = layout.projectDirectory.dir("native")
val generatedIreeResources = layout.buildDirectory.dir("generated/ireeResources")
val hostOs = System.getProperty("os.name").lowercase(Locale.ROOT)
val hostArch = System.getProperty("os.arch").lowercase(Locale.ROOT)
val pythonExecutable = providers.environmentVariable("PATH").getOrElse("")
    .split(File.pathSeparatorChar).asSequence()
    .map { File(it, if (hostOs.contains("windows")) "python3.exe" else "python3") }
    .firstOrNull { it.isFile && it.canExecute() }?.absolutePath
    ?: error("Preparing pinned IREE native resources requires Python 3.12+ on PATH")

val prepareIreeNative by tasks.registering(Exec::class) {
    group = "build"
    description = "Prepares the pinned IREE compiler and runtime-only native FFM bridge"
    inputs.dir(nativeSources)
    inputs.property("hostOs", hostOs)
    inputs.property("hostArch", hostArch)
    outputs.dir(generatedIreeResources)
    commandLine(pythonExecutable, nativeSources.file("prepare.py").asFile.absolutePath,
        "--cache", layout.buildDirectory.dir("iree-toolchain").get().asFile.absolutePath,
        "--output", generatedIreeResources.get().asFile.absolutePath)
    workingDir(layout.projectDirectory)
}

extensions.configure<SourceSetContainer> {
    named("main") { resources.srcDir(generatedIreeResources) }
}
tasks.named("processResources") { dependsOn(prepareIreeNative) }
val nativeResourcePath = "io/github/pho001/synaptik/iree/internal/native"
val compilerFiles = listOf("iree-compile", "iree-lld", "libIREECompiler.dylib", "libIREECompiler.so")
val sdkJar = tasks.named<Jar>("jar")
val ireeMain = the<SourceSetContainer>().named("main")
val applicationJar = tasks.register<Jar>("applicationJar") {
    archiveFileName.set(sdkJar.flatMap { it.archiveFileName })
    destinationDirectory.set(layout.buildDirectory.dir("application-libs"))
    from(ireeMain.map { it.output })
    exclude(compilerFiles.map { "$nativeResourcePath/*/$it" })
}
val applicationIreeDirectory = layout.buildDirectory.dir("application-iree")
val prepareIreeApplicationFiles = tasks.register<Sync>("prepareIreeApplicationFiles") {
    dependsOn(prepareIreeNative)
    into(applicationIreeDirectory)
    from(applicationJar) { into("lib") }
    from(generatedIreeResources.map { it.dir(nativeResourcePath) }) {
        include(compilerFiles.map { "*/$it" })
        includeEmptyDirs = false
        eachFile { relativePath = org.gradle.api.file.RelativePath(true, "lib", "iree-toolchain", name) }
        filePermissions { unix("755") }
        duplicatesStrategy = DuplicatesStrategy.FAIL
    }
}
configurations.create("ireeApplicationFiles") {
    isCanBeConsumed = true
    isCanBeResolved = false
    outgoing.artifact(applicationIreeDirectory) { builtBy(prepareIreeApplicationFiles) }
}
tasks.named<Jar>("sourcesJar") {
    dependsOn(prepareIreeNative)
    exclude("io/github/pho001/synaptik/iree/internal/native/**")
    from(nativeSources) { into("native") }
}
tasks.withType<Test>().configureEach { jvmArgs("--enable-native-access=ALL-UNNAMED") }
tasks.withType<JavaExec>().configureEach { jvmArgs("--enable-native-access=ALL-UNNAMED") }
