import org.gradle.api.tasks.testing.Test

dependencies {
    add("api", project(":tensor"))
    add("testImplementation", project(":execution"))
    add("testRuntimeOnly", project(":backends:xla"))
    add("testRuntimeOnly", project(":backends:iree"))
}

tasks.withType<Test>().configureEach { jvmArgs("--enable-native-access=ALL-UNNAMED") }
