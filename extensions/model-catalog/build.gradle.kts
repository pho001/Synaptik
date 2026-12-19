plugins {
    `maven-publish`
}

dependencies {
    add("api", project(":nn"))
}

// Only editor builds stage the shared palette. It is not a framework SDK module.
publishing {
    repositories {
        maven {
            url = rootProject.file(providers.gradleProperty("sdkRepository").getOrElse("build/app-dependencies")).toURI()
        }
    }
    publications {
        create<MavenPublication>("catalog") {
            groupId = "io.github.pho001.synaptik.apps"
            from(components["java"])
        }
    }
}
