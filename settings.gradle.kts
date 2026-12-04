rootProject.name = "synaptik"

dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        mavenCentral()
    }
}

include("tensor", "trace", "state", "graph", "checkpoint", "nn", "training", "signal", "image", "ml",
    "data", "runtime", "stablehlo", "artifact", "execution", "examples")
include("backends:xla", "backends:iree", "extensions:onnx", "extensions:studio", "extensions:workbench")
