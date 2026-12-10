import org.gradle.api.artifacts.ProjectDependency
import org.gradle.api.distribution.DistributionContainer
import org.gradle.jvm.tasks.Jar

val installedBackends = configurations.create("installedBackends") {
    isCanBeConsumed = false
    isTransitive = false
}
val sdkJars = configurations.getByName("runtimeOnly").dependencies.withType<ProjectDependency>()
    .map { it.path }
    .filter { it == ":backends:iree" || it == ":backends:xla" }
    .map { backend ->
        val name = backend.substringAfterLast(':')
        dependencies.add(installedBackends.name, dependencies.project(mapOf(
            "path" to backend, "configuration" to "${name}ApplicationFiles"
        )))
        project(backend).tasks.named<Jar>("jar").flatMap { it.archiveFile }
    }
extensions.configure<DistributionContainer> {
    named("main") {
        val embeddedJars = sdkJars.map { it.get().asFile }.toSet()
        contents {
            exclude { entry -> entry.file in embeddedJars }
            from(installedBackends) {
                filesMatching(listOf("lib/iree-toolchain/iree-compile", "lib/iree-toolchain/iree-lld")) {
                    permissions { unix("755") }
                }
            }
        }
    }
}
