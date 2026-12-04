import org.gradle.api.tasks.testing.Test

dependencies {
    add("api", project(":graph"))
    add("api", project(":runtime"))
    add("testImplementation", project(":backends:xla"))
}

tasks.withType<Test>().configureEach { jvmArgs("--enable-native-access=ALL-UNNAMED") }
