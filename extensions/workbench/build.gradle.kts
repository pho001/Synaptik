import java.util.Locale

plugins {
    application
}

val osName = System.getProperty("os.name").lowercase(Locale.ROOT)
val arch = System.getProperty("os.arch").lowercase(Locale.ROOT)
val bundledIree = osName.contains("mac") && arch in setOf("aarch64", "arm64") ||
    osName.contains("linux") && arch in setOf("aarch64", "arm64", "amd64", "x86_64")

dependencies {
    implementation(project(":nn"))
    implementation(project(":artifact"))
    implementation(project(":signal"))
    implementation(project(":image"))
    implementation(project(":ml"))
    implementation(project(":extensions:model-catalog"))
    implementation(project(":extensions:onnx"))
    implementation(project(":execution"))
    runtimeOnly(project(":backends:xla"))
    if (bundledIree) runtimeOnly(project(":backends:iree"))
    implementation("com.formdev:flatlaf:3.7.2")
    implementation("com.fifesoft:rsyntaxtextarea:4.0.1")
    implementation("com.google.code.gson:gson:2.13.2")
    implementation("org.jfree:jfreechart:1.5.6")
    implementation("org.eclipse.elk:org.eclipse.elk.alg.layered:0.12.0")
    // ELK's generated layout metadata uses Xbase, which its Maven POM omits.
    runtimeOnly("org.eclipse.xtext:org.eclipse.xtext.xbase.lib:2.36.0")
}

apply(from = rootProject.file("gradle/app-backends.gradle.kts"))

application {
    mainClass.set("io.github.pho001.synaptik.extensions.workbench.Workbench")
    applicationName = "synaptik-workbench"
    applicationDefaultJvmArgs = listOf("-Dflatlaf.useNativeLibrary=false", "--enable-native-access=ALL-UNNAMED")
}

distributions.main {
    contents.from("examples") {
        include("README.md", "**/*.ipynb", "**/*.workflow.json", "ceskaslova.txt", "data/*.csv", "data/*.png",
            "**/*.wav", "audio-classification/tone-classifier.synmodel", "gusty/forecast.synmodel",
            "gusty/synthetic-weather.synbatches", "gusty/ConvertGusty.java")
        into("examples")
    }
}

val notebookDoclet = sourceSets.create("notebookDoclet")
val notebookJavadoc = tasks.register<Javadoc>("notebookJavadoc") {
    dependsOn(notebookDoclet.classesTaskName)
    inputs.files(notebookDoclet.output).withPropertyName("notebookDoclet")
    destinationDir = layout.buildDirectory.dir("notebook-javadoc").get().asFile
    source(listOf("tensor", "nn", "state", "signal", "runtime").map {
        rootProject.fileTree("$it/src/main/java") { include("**/*.java") }
    })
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

tasks.compileJava { options.compilerArgs.add("-parameters") }
tasks.withType<Test>().configureEach {
    jvmArgs("--enable-native-access=ALL-UNNAMED")
    inputs.files(fileTree("examples/audio-classification"))
        .withPathSensitivity(PathSensitivity.RELATIVE)
    inputs.files(fileTree("examples/gusty") { include("*.workflow.json", "*.synmodel", "*.synbatches") })
        .withPathSensitivity(PathSensitivity.RELATIVE)
    inputs.file(rootProject.file("artifact/src/test/resources/legacy/tone-classifier-v22.synmodel"))
        .withPathSensitivity(PathSensitivity.RELATIVE)
}
