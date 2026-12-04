plugins {
    id("com.google.protobuf") version "0.10.1"
}

val protobufVersion = "4.36.2"

dependencies {
    api(project(":artifact"))
    implementation(project(":signal"))
    implementation(project(":image"))
    implementation(project(":ml"))
    implementation(project(":training"))
    implementation("com.google.protobuf:protobuf-java:$protobufVersion")
    testImplementation(project(":execution"))
    testRuntimeOnly(project(":backends:xla"))
    testRuntimeOnly(project(":backends:iree"))
}

tasks.withType<Test>().configureEach {
    jvmArgs("--enable-native-access=ALL-UNNAMED")
}

val onnxTools = layout.projectDirectory.dir("tools")
val onnxPython = providers.gradleProperty("onnxPython").map {
    if ('/' in it || '\\' in it) rootProject.file(it).absolutePath else it
}.getOrElse("python3")

tasks.withType<Test>().configureEach {
    if (providers.gradleProperty("onnxNativeOracle").isPresent) {
        systemProperty("synaptik.onnx.oracle.python", onnxPython)
        systemProperty("synaptik.onnx.oracle.script", onnxTools.file("reference.py").asFile.absolutePath)
        providers.gradleProperty("onnxSynaptikRevision").orNull?.let { systemProperty("synaptik.onnx.revision", it) }
        inputs.files(onnxTools.asFileTree.matching { include("*.py") })
    }
}
val onnxCorpus = providers.gradleProperty("onnxCorpus").map { rootProject.file(it) }
    .getOrElse(layout.buildDirectory.dir("onnx-corpus").get().asFile)
val onnxReports = providers.gradleProperty("onnxReportDir").map { rootProject.file(it) }
    .getOrElse(layout.buildDirectory.dir("reports").get().asFile)
val onnxCatalog = onnxReports.resolve("onnx-schema-catalog.json")

fun JavaExec.configureOnnxConformance(backend: String) {
    require(backend == "xla" || backend == "iree") { "Expected -PonnxRuntime=xla or -PonnxRuntime=iree" }
    group = "verification"
    description = "Measures ONNX conformance on $backend CPU using the independent ONNX Python tests."
    classpath = sourceSets.test.get().runtimeClasspath
    mainClass.set("io.github.pho001.synaptik.extensions.onnx.OnnxConformance")
    javaLauncher.set(javaToolchains.launcherFor(java.toolchain))
    jvmArgs("--enable-native-access=ALL-UNNAMED")
    providers.gradleProperty("onnxSynaptikRevision").orNull?.let { systemProperty("synaptik.onnx.revision", it) }
    args(onnxCorpus.absolutePath, backend,
        onnxReports.resolve("onnx-conformance-$backend.tsv").absolutePath,
        onnxPython, onnxTools.file("reference.py").asFile.absolutePath,
        providers.gradleProperty("onnxFixture").getOrElse(""))
    if (providers.gradleProperty("onnxRequirePass").isPresent) args("--require-pass")
}

val onnxConformance = tasks.register<JavaExec>("onnxConformance") {
    configureOnnxConformance(providers.gradleProperty("onnxRuntime").getOrElse("xla"))
}
val onnxConformanceXla = tasks.register<JavaExec>("onnxConformanceXla") { configureOnnxConformance("xla") }
val onnxConformanceIree = tasks.register<JavaExec>("onnxConformanceIree") { configureOnnxConformance("iree") }

val onnxSchemaCatalog = tasks.register<Exec>("onnxSchemaCatalog") {
    group = "verification"
    description = "Generates the ONNX 1.23.2 schema and IR catalog."
    commandLine(onnxPython, "-B", onnxTools.file("catalog.py").asFile, "catalog", "--output", onnxCatalog)
}

tasks.register<Exec>("onnxParityReport") {
    group = "verification"
    description = "Joins XLA and IREE fixture evidence against the complete ONNX schema catalog."
    dependsOn(onnxSchemaCatalog)
    mustRunAfter(onnxConformance, onnxConformanceXla, onnxConformanceIree)
    mustRunAfter(tasks.named("test"))
    commandLine(onnxPython, "-B", onnxTools.file("catalog.py").asFile, "report",
        "--catalog", onnxCatalog, "--corpus", onnxCorpus,
        "--result", "xla=${onnxReports.resolve("onnx-conformance-xla.tsv").absolutePath}",
        "--result", "iree=${onnxReports.resolve("onnx-conformance-iree.tsv").absolutePath}",
        "--output", onnxReports.resolve("onnx-parity.json"), "--tsv", onnxReports.resolve("onnx-parity.tsv"),
        "--types-tsv", onnxReports.resolve("onnx-types.tsv"))
    providers.gradleProperty("onnxNativeEvidence").orNull?.let {
        args("--native-evidence", rootProject.file(it).absolutePath)
    }
    providers.gradleProperty("onnxIrEvidence").orNull?.let {
        args("--ir-evidence", rootProject.file(it).absolutePath)
    }
}

tasks.register<Exec>("onnxParityToolTest") {
    group = "verification"
    description = "Tests ONNX catalog, evidence correlation and the independent export oracle."
    workingDir(layout.projectDirectory)
    commandLine(onnxPython, "-B", "-m", "unittest", "discover", "-s", "tools", "-p", "test_*.py")
}

protobuf {
    protoc {
        artifact = "com.google.protobuf:protoc:$protobufVersion"
    }
}
