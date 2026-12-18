import org.gradle.api.tasks.JavaExec
import org.gradle.api.tasks.testing.Test

plugins {
    application
}

dependencies {
    // Declare the public modules used by Studio; provider implementations stay runtime-only.
    implementation(project(":execution"))
    implementation(project(":artifact"))
    implementation(project(":extensions:model-catalog"))
    implementation(project(":extensions:onnx"))
    implementation(project(":data"))
    implementation(project(":state"))
    implementation(project(":nn"))
    implementation(project(":tensor"))
    implementation(project(":graph"))
    implementation(project(":runtime"))
    implementation(project(":training"))
    implementation(project(":trace"))
    runtimeOnly(project(":backends:xla"))
    runtimeOnly(project(":backends:iree"))
    implementation("org.jline:jline-terminal:4.5.0")
    runtimeOnly("org.jline:jline-terminal-ffm:4.5.0")
    implementation("org.graalvm.polyglot:polyglot:25.0.5")
    runtimeOnly("org.graalvm.polyglot:js-community:25.0.5")
}

apply(from = rootProject.file("gradle/app-backends.gradle.kts"))

application {
    mainClass.set("io.github.pho001.synaptik.extensions.studio.SynaptikStudio")
    applicationName = "synaptik"
    applicationDefaultJvmArgs = listOf("--enable-native-access=ALL-UNNAMED")
}

tasks.withType<Test>().configureEach { jvmArgs("--enable-native-access=ALL-UNNAMED") }
tasks.withType<JavaExec>().configureEach { jvmArgs("--enable-native-access=ALL-UNNAMED") }
tasks.named<JavaExec>("run") { standardInput = System.`in` }
tasks.named("check") { dependsOn(rootProject.tasks.named("checkExtensionBoundaries"), rootProject.tasks.named("checkPublicApi")) }
