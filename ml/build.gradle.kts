dependencies {
    api(project(":tensor"))
    api(project(":artifact"))
    testImplementation(project(":execution"))
    testRuntimeOnly(project(":backends:xla"))
    testRuntimeOnly(project(":backends:iree"))
}

tasks.withType<Test>().configureEach {
    jvmArgs("--enable-native-access=ALL-UNNAMED")
}
