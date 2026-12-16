dependencies {
    add("api", project(":tensor"))
    add("testImplementation", project(":execution"))
    add("testImplementation", project(":compilers:stablehlo"))
    add("testRuntimeOnly", project(":backends:xla"))
    add("testRuntimeOnly", project(":backends:iree"))
}

tasks.withType<Test>().configureEach { jvmArgs("--enable-native-access=ALL-UNNAMED") }
