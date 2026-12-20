plugins { java }

java.toolchain.languageVersion.set(JavaLanguageVersion.of(27))

val sdk = "io.github.pho001.synaptik:synaptik-"
val version = providers.gradleProperty("synaptikVersion").getOrElse("0.1.0-SNAPSHOT")
val platform = if (System.getProperty("os.name").startsWith("Mac")) "macos-arm64" else "linux-x86_64"
val native = sourceSets.main.get()
val onnx = sourceSets.create("onnx") {
    compileClasspath += native.output + native.compileClasspath
    runtimeClasspath += native.runtimeClasspath
}
dependencies {
    implementation("${sdk}execution:$version")
    runtimeOnly("${sdk}xla-$platform:$version")
    runtimeOnly("${sdk}iree-$platform:$version")
    add(onnx.implementationConfigurationName, "${sdk}onnx:$version")
}

val directory = layout.buildDirectory.dir("exchange")
val fixture = layout.projectDirectory.file("src/test/resources/scores.onnx")

fun phase(name: String, sources: SourceSet) = tasks.register<JavaExec>(name) {
    classpath = sources.runtimeClasspath
    mainClass.set(if (sources == native) "NativeEdit" else "Exchange")
    workingDir = directory.get().asFile
    args(name)
    enableAssertions = true
    jvmArgs("--enable-native-access=ALL-UNNAMED")
}

val importModel = phase("importModel", onnx)
importModel.configure {
    doFirst {
        workingDir.mkdirs()
        fixture.asFile.copyTo(workingDir.resolve("scores.onnx"), overwrite = true)
    }
}
val editNative = phase("editNative", native)
editNative.configure {
    dependsOn(importModel)
    // These classpaths are resolved solely from the staged POMs and their dependencies.
    val forbidden = listOf("synaptik-onnx", "protobuf", "synaptik-studio", "synaptik-workbench", "model-catalog")
    doFirst {
        for (file in native.compileClasspath + classpath) {
            check(forbidden.none { it in file.name }) { "Unexpected native dependency: $file" }
        }
    }
}
phase("exportModel", onnx).configure { dependsOn(editNative) }
tasks.check { dependsOn("exportModel") }
