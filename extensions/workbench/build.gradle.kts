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
        else -> error("Workbench requires Synaptik SDK backends for macOS arm64 or Linux x86-64 (found $os/$arch)")
    }
}

java.toolchain.languageVersion.set(JavaLanguageVersion.of(27))

val notebookSources = configurations.create("notebookSources") {
    isCanBeConsumed = false
    isTransitive = false
}

dependencies {
    for (module in listOf("nn", "artifact", "signal", "image", "ml", "onnx", "execution")) {
        implementation("io.github.pho001.synaptik:synaptik-$module:$sdkVersion")
    }
    implementation("io.github.pho001.synaptik.apps:model-catalog:$sdkVersion")
    for (module in listOf("tensor", "nn", "state", "signal", "runtime")) {
        notebookSources("io.github.pho001.synaptik:synaptik-$module:$sdkVersion:sources@jar")
    }
    testImplementation(platform("org.junit:junit-bom:6.1.3"))
    testImplementation("org.junit.jupiter:junit-jupiter")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")

    implementation("com.formdev:flatlaf:3.7.2")
    implementation("com.fifesoft:rsyntaxtextarea:4.0.1")
    implementation("com.google.code.gson:gson:2.13.2")
    implementation("org.jfree:jfreechart:1.5.6")
    implementation("org.eclipse.elk:org.eclipse.elk.alg.layered:0.12.0")
    // ELK's generated layout metadata uses Xbase, which its Maven POM omits.
    runtimeOnly("org.eclipse.xtext:org.eclipse.xtext.xbase.lib:2.36.0")
}

tasks.jar {
    from(files("LICENSE", "NOTICE")) { into("META-INF") }
}

application {
    mainClass.set("io.github.pho001.synaptik.extensions.workbench.Workbench")
    applicationName = "synaptik-workbench"
    applicationDefaultJvmArgs = listOf("-Dflatlaf.useNativeLibrary=false", "--enable-native-access=ALL-UNNAMED")
}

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

distributions.main {
    contents.from("examples") {
        include("README.md", "**/*.ipynb", "**/*.workflow.json", "ceskaslova.txt", "data/*.csv", "data/*.png",
            "**/*.wav", "audio-classification/tone-classifier.synmodel", "gusty/forecast.synmodel",
            "gusty/synthetic-weather.synbatches", "gusty/ConvertGusty.java")
        into("examples")
    }
}

val unpackNotebookSources = tasks.register<Sync>("unpackNotebookSources") {
    from(notebookSources.map { zipTree(it) })
    include("**/*.java")
    into(layout.buildDirectory.dir("notebook-sources"))
}

val notebookDoclet = sourceSets.create("notebookDoclet")
val notebookJavadoc = tasks.register<Javadoc>("notebookJavadoc") {
    dependsOn(notebookDoclet.classesTaskName)
    inputs.files(notebookDoclet.output).withPropertyName("notebookDoclet")
    destinationDir = layout.buildDirectory.dir("notebook-javadoc").get().asFile
    source(unpackNotebookSources)
    exclude("**/internal/**")
    source(sourceSets.main.get().java.matching {
        include("**/NotebookDisplay.java")
    })
    classpath = sourceSets.main.get().compileClasspath + files(tasks.compileJava.flatMap { it.destinationDirectory })
    (options as StandardJavadocDocletOptions).apply {
        doclet = "io.github.pho001.synaptik.extensions.workbench.doc.NotebookDoclet"
        docletpath = notebookDoclet.output.classesDirs.toList()
        addStringOption("-index-output", destinationDir!!.resolve("notebook-javadoc.tsv").absolutePath)
        quiet()
    }
}

tasks.processResources {
    from(notebookJavadoc)
}

sourceSets.test { java.srcDir("examples/gusty") }

tasks.withType<JavaCompile>().configureEach {
    options.release.set(27)
    options.encoding = "UTF-8"
    options.compilerArgs.add("-Xlint:all")
}
tasks.compileJava { options.compilerArgs.add("-parameters") }
tasks.withType<Test>().configureEach {
    useJUnitPlatform()
    jvmArgs("--enable-native-access=ALL-UNNAMED")
    inputs.files(fileTree("examples/audio-classification"))
        .withPathSensitivity(PathSensitivity.RELATIVE)
    inputs.files(fileTree("examples/gusty") { include("*.workflow.json", "*.synmodel", "*.synbatches") })
        .withPathSensitivity(PathSensitivity.RELATIVE)
}

val checkSdkBoundary = tasks.register("checkSdkBoundary") {
    val sources = files(sourceSets.map { it.allJava })
    inputs.files(sources).withPathSensitivity(PathSensitivity.RELATIVE)
    doLast {
        val internal = Regex("""io\.github\.pho001\.synaptik\.[\w.]*\.internal\b""")
        sources.forEach { source ->
            check(!internal.containsMatchIn(source.readText())) { "Workbench uses an internal API in $source" }
        }
    }
}

tasks.check { dependsOn(checkSdkBoundary) }
