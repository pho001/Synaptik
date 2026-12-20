plugins {
    `java-library`
    `maven-publish`
}

group = "io.github.pho001.synaptik.apps"
version = providers.gradleProperty("synaptikVersion").getOrElse("0.1.0-SNAPSHOT")
java.toolchain.languageVersion.set(JavaLanguageVersion.of(27))

dependencies {
    api("io.github.pho001.synaptik:synaptik-nn:$version")
    testImplementation(platform("org.junit:junit-bom:6.1.3"))
    testImplementation("org.junit.jupiter:junit-jupiter")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
}

tasks.test { useJUnitPlatform() }

val checkSdkBoundary = tasks.register("checkSdkBoundary") {
    val sources = files(sourceSets.map { it.allJava })
    inputs.files(sources).withPathSensitivity(PathSensitivity.RELATIVE)
    doLast {
        val internal = Regex("""io\.github\.pho001\.synaptik\.[\w.]*\.internal\b""")
        sources.forEach { source ->
            check(!internal.containsMatchIn(source.readText())) { "Editor palette uses an internal API in $source" }
        }
    }
}

tasks.check { dependsOn(checkSdkBoundary) }

tasks.jar {
    from(files("LICENSE", "NOTICE")) { into("META-INF") }
}

publishing {
    repositories {
        maven { url = uri(providers.gradleProperty("sdkRepository").getOrElse("build/repository")) }
    }
    publications {
        create<MavenPublication>("catalog") { from(components["java"]) }
    }
}
