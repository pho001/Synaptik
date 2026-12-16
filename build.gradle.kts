import org.gradle.api.plugins.JavaPluginExtension
import org.gradle.api.artifacts.ProjectDependency
import org.gradle.api.file.ConfigurableFileCollection
import org.gradle.api.provider.ListProperty
import org.gradle.api.tasks.Input
import org.gradle.api.tasks.InputFiles
import org.gradle.api.tasks.PathSensitive
import org.gradle.api.tasks.PathSensitivity
import org.gradle.api.tasks.TaskAction
import org.gradle.api.tasks.compile.JavaCompile
import org.gradle.api.tasks.testing.Test
import org.gradle.api.tasks.SourceSetContainer
import org.gradle.api.tasks.javadoc.Javadoc
import org.gradle.external.javadoc.StandardJavadocDocletOptions
import org.gradle.jvm.tasks.Jar
import org.gradle.jvm.toolchain.JavaToolchainService
import org.gradle.api.attributes.LibraryElements
import org.gradle.api.attributes.Usage

plugins {
    base
}

val releaseVersion = providers.gradleProperty("releaseVersion").orElse("0.1.0-SNAPSHOT").get()

allprojects {
    group = "io.github.pho001.synaptik"
    version = releaseVersion
    tasks.withType<Javadoc>().configureEach {
        isFailOnError = true
        exclude("**/internal/**")
        inputs.dir(rootProject.file("examples/src/documentation/java"))
            .withPropertyName("canonicalDocumentationExamples")
        (options as StandardJavadocDocletOptions).apply {
            encoding = "UTF-8"
            charSet = "UTF-8"
            docEncoding = "UTF-8"
            addBooleanOption("Xdoclint:all", true)
            addStringOption("-snippet-path", rootProject.file("examples/src/documentation/java").absolutePath)
            tags("apiNote:a:API Note:", "implSpec:a:Implementation Requirements:", "implNote:a:Implementation Note:")
        }
    }
}

// Grouping projects have no Java sources or dependencies.
val groupingProjects = setOf(":backends", ":compilers", ":extensions")
val javaProjects = subprojects.filter { it.path !in groupingProjects }

configure(javaProjects) {
    apply(plugin = "java-library")

    extensions.configure<JavaPluginExtension> {
        toolchain {
            languageVersion.set(JavaLanguageVersion.of(27))
        }
        withSourcesJar()
    }

    tasks.withType<Jar>().configureEach {
        from(rootProject.files("LICENSE", "NOTICE")) {
            into("META-INF")
        }
    }

    dependencies {
        add("testImplementation", platform("org.junit:junit-bom:6.1.3"))
        add("testImplementation", "org.junit.jupiter:junit-jupiter")
        add("testRuntimeOnly", "org.junit.platform:junit-platform-launcher")
    }

    tasks.withType<JavaCompile>().configureEach {
        options.release.set(27)
        options.encoding = "UTF-8"
        options.compilerArgs.add("-Xlint:all")
    }

    tasks.withType<Test>().configureEach {
        useJUnitPlatform()
    }

}

apply(from = "gradle/sdk-publishing.gradle.kts")

abstract class CheckExtensionBoundaries : DefaultTask() {
    @get:InputFiles
    @get:PathSensitive(PathSensitivity.RELATIVE)
    abstract val extensionSources: ConfigurableFileCollection

    @get:InputFiles
    @get:PathSensitive(PathSensitivity.RELATIVE)
    abstract val studioSources: ConfigurableFileCollection

    @get:InputFiles
    @get:PathSensitive(PathSensitivity.RELATIVE)
    abstract val frameworkSources: ConfigurableFileCollection

    @get:Input
    abstract val forbiddenDependencies: ListProperty<String>

    @TaskAction
    fun verify() {
        val internalApi = Regex("""io\.github\.pho001\.synaptik\.(?!extensions\.)[\w.]*\.internal\b""")
        extensionSources.forEach { source ->
            if (internalApi.containsMatchIn(source.readText())) {
                throw GradleException("Extension uses framework internals: $source")
            }
        }
        val providerImplementation = Regex("""io\.github\.pho001\.synaptik\.(?:xla|iree|stablehlo|runtime\.spi|runtime\.RuntimeProvider)(?:\.|\b)""")
        studioSources.forEach { source ->
            if (providerImplementation.containsMatchIn(source.readText())) {
                throw GradleException("Studio must select providers through public runtime APIs, not provider implementation/SPI: $source")
            }
        }
        frameworkSources.forEach { source ->
            if (source.readText().contains("io.github.pho001.synaptik.extensions.")) {
                throw GradleException("Framework source depends on an extension: $source")
            }
        }
        if (forbiddenDependencies.get().isNotEmpty()) {
            throw GradleException("Framework depends on application-only dependencies:\n" + forbiddenDependencies.get().joinToString("\n"))
        }
    }
}

val frameworkProjects = javaProjects.filter { !it.path.startsWith(":extensions:") }
val checkExtensionBoundaries = tasks.register<CheckExtensionBoundaries>("checkExtensionBoundaries") {
    group = "verification"
    description = "Checks that extensions use public APIs and framework modules remain independent of extensions."
    extensionSources.from(javaProjects.filter { it.path.startsWith(":extensions:") }.map {
        it.fileTree("src") { include("**/*.java") }
    })
    studioSources.from(fileTree("extensions/studio/src/main/java") { include("**/*.java") })
    frameworkSources.from(frameworkProjects.map {
        it.fileTree("src/main/java") { include("**/*.java") }
    })
}

// Capture plain dependency coordinates during configuration, keeping the check cache-compatible.
gradle.projectsEvaluated {
    val forbidden = frameworkProjects.flatMap { candidate ->
        candidate.configurations.flatMap { configuration ->
            configuration.dependencies.filter { dependency ->
                (dependency is ProjectDependency && dependency.path.startsWith(":extensions")) ||
                    dependency.group == "org.jline" || dependency.group?.startsWith("org.graalvm.") == true
            }.map { "${candidate.path}:${configuration.name}: $it" }
        }
    }
    checkExtensionBoundaries.configure { forbiddenDependencies.set(forbidden) }
}

tasks.named("check") { dependsOn(checkExtensionBoundaries) }

listOf("clean", "assemble", "check").forEach { taskName ->
    tasks.named(taskName) {
        dependsOn(subprojects.map { "${it.path}:$taskName" })
    }
}

val compileDocumentationDoclet = tasks.register<JavaCompile>("compileDocumentationDoclet") {
    group = "documentation"
    description = "Compiles the standard-doclet extension used to inventory public API documentation."
    source(fileTree("tools/documentation/src") { include("**/*.java") })
    classpath = files()
    destinationDirectory.set(layout.buildDirectory.dir("documentation-tools/classes"))
    javaCompiler.set(project(":tensor").extensions.getByType<JavaToolchainService>().compilerFor {
        languageVersion.set(JavaLanguageVersion.of(27))
    })
    sourceCompatibility = "27"
    targetCompatibility = "27"
    options.release.set(27)
    options.encoding = "UTF-8"
}

// One public API tree gives cross-module Java links a single stable publication root.
val publicApiProjects = javaProjects.filter {
    it.path != ":examples" && !it.path.startsWith(":extensions:")
}
// Resolve through a root-owned configuration: serializing another project's compileClasspath
// violates Gradle's project-state locking when this task is requested with filtered tests.
val documentationClasspath = configurations.create("documentationClasspath") {
    isCanBeConsumed = false
    isCanBeResolved = true
    attributes {
        // Javadoc parses implementation sources as well as exported declarations.
        attribute(Usage.USAGE_ATTRIBUTE, objects.named(Usage.JAVA_RUNTIME))
        attribute(LibraryElements.LIBRARY_ELEMENTS_ATTRIBUTE, objects.named(LibraryElements.CLASSES))
    }
}
dependencies {
    publicApiProjects.forEach { add(documentationClasspath.name, project(it.path)) }
}
tasks.register<Javadoc>("documentationJavadoc") {
    group = "documentation"
    description = "Generates the linked public Java API with the same source snippets as the manual."
    val mainSources = publicApiProjects.map {
        it.extensions.getByType<SourceSetContainer>().getByName("main")
    }
    dependsOn(publicApiProjects.map { it.tasks.named("compileJava") })
    dependsOn(compileDocumentationDoclet)
    inputs.dir(compileDocumentationDoclet.flatMap { it.destinationDirectory })
        .withPropertyName("documentationDoclet")
    outputs.file(layout.buildDirectory.file("documentation/api-coverage.json"))
    source(mainSources.map { it.allJava })
    classpath = documentationClasspath
    destinationDir = layout.buildDirectory.dir("documentation/api/java").get().asFile
    javadocTool.set(project(":tensor").extensions.getByType<JavaToolchainService>().javadocToolFor {
        languageVersion.set(JavaLanguageVersion.of(27))
    })
    (options as StandardJavadocDocletOptions).apply {
        windowTitle = "Synaptik Java API"
        docTitle = "Synaptik public Java API"
        doclet = "io.github.pho001.synaptik.documentation.DocumentationDoclet"
        docletpath = listOf(compileDocumentationDoclet.get().destinationDirectory.get().asFile)
        addStringOption("-coverage-report", layout.buildDirectory.file("documentation/api-coverage.json").get().asFile.absolutePath)
        bottom = """<a href="{@docRoot}/../../docs/">Synaptik manual</a> · <a href="{@docRoot}/../../docs/appendix/glossary/">Terminological glossary</a>"""
    }
}

val generatePublicApi = tasks.register<Javadoc>("generatePublicApi") {
    group = "verification"
    description = "Inventories supported public/protected contracts, including generated record and enum members."
    dependsOn(publicApiProjects.map { it.tasks.named("compileJava") })
    dependsOn(compileDocumentationDoclet)
    source(publicApiProjects.map { it.extensions.getByType<SourceSetContainer>().getByName("main").allJava })
    classpath = documentationClasspath
    destinationDir = layout.buildDirectory.dir("api/work").get().asFile
    inputs.dir(compileDocumentationDoclet.flatMap { it.destinationDirectory })
    inputs.file("api/public-surface.properties")
    outputs.file(layout.buildDirectory.file("api/public-api.txt"))
    javadocTool.set(project(":tensor").extensions.getByType<JavaToolchainService>().javadocToolFor {
        languageVersion.set(JavaLanguageVersion.of(27))
    })
    (options as StandardJavadocDocletOptions).apply {
        doclet = "io.github.pho001.synaptik.documentation.PublicApiDoclet"
        docletpath = listOf(compileDocumentationDoclet.get().destinationDirectory.get().asFile)
        addStringOption("-api-policy", file("api/public-surface.properties").absolutePath)
        addStringOption("-api-output", layout.buildDirectory.file("api/public-api.txt").get().asFile.absolutePath)
    }
}

val checkPublicApi = tasks.register<JavaExec>("checkPublicApi") {
    group = "verification"
    description = "Checks supported public signatures against the reviewed contract baseline."
    dependsOn(generatePublicApi)
    classpath = files(compileDocumentationDoclet.flatMap { it.destinationDirectory })
    mainClass.set("io.github.pho001.synaptik.documentation.PublicApiCheck")
    javaLauncher.set(project(":tensor").extensions.getByType<JavaToolchainService>().launcherFor {
        languageVersion.set(JavaLanguageVersion.of(27))
    })
    inputs.file("api/public-api.txt")
    inputs.file(layout.buildDirectory.file("api/public-api.txt"))
    args(file("api/public-api.txt").absolutePath, layout.buildDirectory.file("api/public-api.txt").get().asFile.absolutePath)
}
tasks.named("check") { dependsOn(checkPublicApi) }

val compilePublicApiTests = tasks.register<JavaCompile>("compilePublicApiTests") {
    group = "verification"
    dependsOn(compileDocumentationDoclet)
    source(fileTree("tools/documentation/test") { include("**/*.java") })
    classpath = files(compileDocumentationDoclet.flatMap { it.destinationDirectory })
    destinationDirectory.set(layout.buildDirectory.dir("api-test-tools/classes"))
    javaCompiler.set(project(":tensor").extensions.getByType<JavaToolchainService>().compilerFor {
        languageVersion.set(JavaLanguageVersion.of(27))
    })
    options.release.set(27)
    sourceCompatibility = "27"
    targetCompatibility = "27"
    options.encoding = "UTF-8"
}
val testPublicApi = tasks.register<JavaExec>("testPublicApi") {
    group = "verification"
    description = "Tests API inventory coverage and rejection of accidental contract/boundary changes."
    dependsOn(compilePublicApiTests)
    classpath = files(compileDocumentationDoclet.flatMap { it.destinationDirectory }, compilePublicApiTests.flatMap { it.destinationDirectory })
    mainClass.set("io.github.pho001.synaptik.documentation.PublicApiTest")
    javaLauncher.set(project(":tensor").extensions.getByType<JavaToolchainService>().launcherFor {
        languageVersion.set(JavaLanguageVersion.of(27))
    })
    args(layout.buildDirectory.dir("api-test-fixtures").get().asFile.absolutePath)
}
tasks.named("check") { dependsOn(testPublicApi) }
