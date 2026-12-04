import org.gradle.api.tasks.testing.Test

// Datasets, sampling and readers use only JDK APIs, never a numerical runtime.
tasks.withType<Test>().configureEach { systemProperty("java.awt.headless", "true") }
