import java.util.Locale

plugins {
    application
}

version = providers.gradleProperty("releaseVersion").getOrElse("0.1.0-SNAPSHOT")
val sdkVersion = providers.gradleProperty("synaptikVersion").getOrElse("0.1.0-SNAPSHOT")
val platform = providers.systemProperty("os.name").zip(providers.systemProperty("os.arch")) { system, cpu ->
    val os = system.lowercase(Locale.ROOT)
    val arch = cpu.lowercase(Locale.ROOT)
    when {
        os.startsWith("mac") && arch in setOf("aarch64", "arm64") -> "macos-arm64"
        os == "linux" && arch in setOf("amd64", "x86_64") -> "linux-x86_64"
        else -> error("Studio requires Synaptik SDK backends for macOS arm64 or Linux x86-64 (found $os/$arch)")
    }
}

java.toolchain.languageVersion.set(JavaLanguageVersion.of(27))

dependencies {
    for (module in listOf("artifact", "data", "execution", "graph", "nn", "onnx", "runtime",
            "state", "tensor", "trace", "training")) {
        implementation("io.github.pho001.synaptik:synaptik-$module:$sdkVersion")
    }
    implementation("io.github.pho001.synaptik.apps:model-catalog:$sdkVersion")
    implementation("org.jline:jline-terminal:4.5.0")
    runtimeOnly("org.jline:jline-terminal-ffm:4.5.0")
    implementation("org.graalvm.polyglot:polyglot:25.0.5")
    runtimeOnly("org.graalvm.polyglot:js-community:25.0.5")

    testImplementation(platform("org.junit:junit-bom:6.1.3"))
    testImplementation("org.junit.jupiter:junit-jupiter")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
}

tasks.jar {
    from(files("LICENSE", "NOTICE")) { into("META-INF") }
}

application {
    mainClass.set("io.github.pho001.synaptik.extensions.studio.SynaptikStudio")
    applicationName = "synaptik"
    applicationDefaultJvmArgs = listOf("--enable-native-access=ALL-UNNAMED")
}

tasks.named<JavaExec>("run") { standardInput = System.`in` }

// The installed providers verify and load these files beside their JARs, even on a noexec temp volume.
fun installBackend(name: String, directory: String, nativeFiles: List<String>) {
    val sdk = configurations.create("${name}Sdk") {
        isCanBeConsumed = false
        isTransitive = false
    }
    val version = sdkVersion
    dependencies.addProvider(sdk.name, platform.map { "io.github.pho001.synaptik:synaptik-$name-$it:$version" })
    configurations.runtimeOnly { extendsFrom(sdk) }
    val jarFile = sdk.elements.map { it.single().asFile }
    val archive = zipTree(jarFile)
    val installed = tasks.register<Jar>("${name}ApplicationJar") {
        archiveFileName.set(jarFile.map { it.name })
        destinationDirectory.set(layout.buildDirectory.dir("application-libs"))
        from(archive) { exclude(nativeFiles + "META-INF/MANIFEST.MF") }
    }
    distributions.main {
        contents {
            exclude { entry -> entry.file == jarFile.get() }
            from(installed) { into("lib") }
            from(archive) {
                include(nativeFiles)
                includeEmptyDirs = false
                into("lib/$directory")
                eachFile { path = path.removeSuffix(sourcePath) + this.name }
                if (name == "iree") filePermissions { unix("755") }
            }
        }
    }
}

installBackend("xla", "xla-native", listOf("**/libpjrt_cpu.*", "**/pjrt_c_api_mtl_plugin.dylib"))
installBackend("iree", "iree-toolchain", listOf("**/iree-compile", "**/iree-lld", "**/libIREECompiler.*"))

tasks.withType<JavaCompile>().configureEach {
    options.release.set(27)
    options.encoding = "UTF-8"
    options.compilerArgs.add("-Xlint:all")
}
tasks.withType<Test>().configureEach {
    useJUnitPlatform()
    jvmArgs("--enable-native-access=ALL-UNNAMED")
}

val checkSdkBoundary = tasks.register("checkSdkBoundary") {
    val sources = files(sourceSets.map { it.allJava }, fileTree("tools") { include("**/*.java") })
    inputs.files(sources).withPathSensitivity(PathSensitivity.RELATIVE)
    doLast {
        val forbidden = Regex("""io\.github\.pho001\.synaptik\.(?:[\w.]*\.internal|xla|iree|stablehlo|runtime\.spi)\b""")
        sources.forEach { source ->
            check(!forbidden.containsMatchIn(source.readText())) { "Studio uses an internal or provider API in $source" }
        }
    }
}

tasks.check { dependsOn(checkSdkBoundary) }
