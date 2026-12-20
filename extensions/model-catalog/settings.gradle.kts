rootProject.name = "model-catalog"

dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        providers.gradleProperty("sdkRepository").orNull?.let { repository ->
            exclusiveContent {
                forRepository { maven { url = uri(repository) } }
                filter {
                    includeGroup("io.github.pho001.synaptik")
                }
            }
        }
        mavenCentral()
    }
}
