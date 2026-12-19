rootProject.name = "synaptik-workbench"

dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        providers.gradleProperty("sdkRepository").orNull?.let { repository ->
            exclusiveContent {
                forRepository { maven { url = uri(repository) } }
                filter {
                    includeGroup("io.github.pho001.synaptik")
                    includeGroup("io.github.pho001.synaptik.apps")
                }
            }
        }
        mavenCentral()
    }
}
