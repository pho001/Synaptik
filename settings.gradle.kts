rootProject.name = "synaptik"

dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        mavenCentral()
    }
}

include("tensor", "trace", "state", "graph", "nn", "training", "signal", "image", "ml",
    "data", "runtime", "artifact", "execution", "examples")
include("compilers:stablehlo", "backends:xla", "backends:iree",
    "extensions:model-catalog", "extensions:onnx", "extensions:studio", "extensions:workbench")
