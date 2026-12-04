import org.gradle.api.tasks.JavaExec
import org.gradle.api.tasks.testing.Test

plugins {
    application
}

dependencies {
    implementation(project(":execution"))
    runtimeOnly(project(":backends:xla"))
    testImplementation(project(":backends:xla"))
}

application {
    mainClass.set("io.github.pho001.synaptik.examples.TextClassifier")
    applicationDefaultJvmArgs = listOf("--enable-native-access=ALL-UNNAMED")
}

tasks.withType<Test>().configureEach { jvmArgs("--enable-native-access=ALL-UNNAMED") }
tasks.withType<JavaExec>().configureEach { jvmArgs("--enable-native-access=ALL-UNNAMED") }

tasks.register<JavaExec>("languageModel") {
    group = "application"
    description = "Train, resume or generate with the small tied-embedding language model."
    classpath = sourceSets["main"].runtimeClasspath
    mainClass.set("io.github.pho001.synaptik.examples.LanguageModel")
}

tasks.register<JavaExec>("mnistCnn") {
    group = "application"
    description = "Prepare real MNIST batches and a trainable CNN for Studio."
    classpath = sourceSets["main"].runtimeClasspath
    mainClass.set("io.github.pho001.synaptik.examples.MnistCnn")
}

// Topic classes contain snippet regions, not a standalone application per API call.
val documentation = sourceSets.create("documentation") {
    compileClasspath += sourceSets["main"].output
    runtimeClasspath += sourceSets["main"].output
}
dependencies {
    listOf("tensor", "trace", "state", "graph", "checkpoint", "nn", "training", "signal", "image", "ml", "data",
        "runtime", "stablehlo", "artifact", "execution", "backends:xla", "backends:iree").forEach {
        add(documentation.implementationConfigurationName, project(":$it"))
    }
}
tasks.register<JavaExec>("verifyDocumentationExamples") {
    group = "verification"
    description = "Runs shared manual/Javadoc examples and verifies real values and state transitions."
    dependsOn(documentation.classesTaskName)
    classpath = documentation.runtimeClasspath
    mainClass.set("io.github.pho001.synaptik.examples.docs.DocumentationExamples")
}
