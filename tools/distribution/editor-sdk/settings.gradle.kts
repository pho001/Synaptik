rootProject.name = "editor-sdk"

dependencyResolutionManagement {
    repositories {
        exclusiveContent {
            forRepository {
                maven {
                    url = uri(providers.gradleProperty("sdkRepository").get())
                    metadataSources { mavenPom(); ignoreGradleMetadataRedirection() }
                }
            }
            filter { includeGroup("io.github.pho001.synaptik") }
        }
        mavenCentral()
    }
}
