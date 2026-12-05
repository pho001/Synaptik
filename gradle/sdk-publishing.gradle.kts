import java.util.Locale
import org.gradle.api.publish.PublishingExtension
import org.gradle.api.publish.maven.MavenPublication
import org.gradle.api.publish.tasks.GenerateModuleMetadata
import org.gradle.api.tasks.javadoc.Javadoc
import org.gradle.jvm.tasks.Jar

val sourceUrl = "https://github.com/pho001/Synaptik"
val sdkRepository = providers.gradleProperty("sdkRepository").map { file(it) }
    .orElse(layout.buildDirectory.dir("sdk-repository").map { it.asFile }).get()
val architecture = System.getProperty("os.arch").lowercase(Locale.ROOT)
val sdkHost = when (System.getProperty("os.name").lowercase(Locale.ROOT)) {
    "linux" -> if (architecture in listOf("x86_64", "amd64")) "linux-x86_64" else null
    "mac os x" -> if (architecture in listOf("aarch64", "arm64")) "macos-arm64" else null
    else -> null
}

val sdkLibraries = listOf("artifact", "checkpoint", "data", "execution", "graph", "image", "ml", "nn",
    "runtime", "signal", "stablehlo", "state", "tensor", "trace", "training", "extensions:onnx")
    .map { project(":$it") }
val sdkBackends = if (sdkHost == null) emptyList() else listOf(project(":backends:xla"), project(":backends:iree"))

configure(sdkLibraries + sdkBackends) {
    val native = this in sdkBackends
    val moduleName = name
    val coordinates = "synaptik-$moduleName" + if (native) "-$sdkHost" else ""
    val javaComponent = components["java"]
    pluginManager.apply("maven-publish")

    // Keep an identical dependency model in Maven and Gradle; each native platform is an explicit module.
    tasks.withType<GenerateModuleMetadata>().configureEach { enabled = false }
    val apiDocs = tasks.register<Jar>("sdkJavadocJar") {
        archiveClassifier.set("javadoc")
        from(tasks.named<Javadoc>("javadoc"))
    }

    extensions.configure<PublishingExtension> {
        repositories.maven {
            name = "sdkStaging"
            url = sdkRepository.toURI()
        }
        publications.register<MavenPublication>("sdk") {
            artifactId = coordinates
            from(javaComponent)
            artifact(apiDocs)
            pom {
                name.set(coordinates)
                description.set(if (native) "Synaptik's $moduleName runtime and native binaries for $sdkHost."
                    else "The $moduleName module of the Synaptik Java tensor and neural-network framework.")
                url.set(sourceUrl)
                licenses {
                    license {
                        name.set("The Apache License, Version 2.0")
                        url.set("https://www.apache.org/licenses/LICENSE-2.0.txt")
                        distribution.set("repo")
                    }
                }
                developers {
                    developer {
                        id.set("pho001")
                        name.set("Petr Hujka")
                        url.set("https://github.com/pho001")
                    }
                }
                scm {
                    connection.set("scm:git:$sourceUrl.git")
                    developerConnection.set("scm:git:ssh://git@github.com/pho001/Synaptik.git")
                    url.set(sourceUrl)
                }
            }
        }
    }
}

tasks.register("stageSdkLibraries") {
    group = "publishing"
    description = "Stages the platform-neutral SDK in a local Maven-format directory."
    dependsOn(sdkLibraries.map { "${it.path}:publishSdkPublicationToSdkStagingRepository" })
}

tasks.register("stageSdkBackends") {
    group = "publishing"
    description = "Stages the two native backend JARs for the local SDK release platform."
    dependsOn(sdkBackends.map { "${it.path}:publishSdkPublicationToSdkStagingRepository" })
    if (sdkHost == null) {
        doFirst { throw GradleException("SDK backend staging requires Linux x86-64 or macOS arm64.") }
    }
}
