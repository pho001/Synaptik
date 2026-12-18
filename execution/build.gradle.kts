import org.gradle.api.tasks.JavaExec
import org.gradle.api.tasks.PathSensitivity
import org.gradle.api.tasks.testing.Test

dependencies {
    add("api", project(":runtime"))
    add("api", project(":graph"))
    add("implementation", project(":compilers:stablehlo"))
    add("implementation", project(":image"))
    add("implementation", "com.google.re2j:re2j:1.8")
    add("runtimeOnly", "com.github.jai-imageio:jai-imageio-jpeg2000:1.4.0")
    add("runtimeOnly", "com.twelvemonkeys.imageio:imageio-pnm:3.15.3")
    add("runtimeOnly", "io.github.darkxanter:webp-imageio:0.3.3")
    add("testImplementation", project(":backends:xla"))
    add("testImplementation", project(":backends:iree"))
    add("api", project(":training"))
    add("api", project(":nn"))
    add("api", project(":artifact"))
    add("api", project(":data"))
}

tasks.withType<Test>().configureEach { jvmArgs("--enable-native-access=ALL-UNNAMED") }
tasks.withType<JavaExec>().configureEach { jvmArgs("--enable-native-access=ALL-UNNAMED") }

tasks.named<Test>("test") {
    inputs.files(rootProject.files(
        "artifact/src/test/resources/legacy/model-v1.synmodel",
        "artifact/src/test/resources/legacy/nn-symbolic-full.synmodel",
        "artifact/src/test/resources/legacy/projected-zero-repeat-v22.synmodel",
        "extensions/workbench/src/test/resources/legacy/gusty-forecast-v5.synmodel",
        "extensions/workbench/src/test/resources/legacy/tone-classifier-v6.synmodel",
    )).withPathSensitivity(PathSensitivity.RELATIVE)
}
