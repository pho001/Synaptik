plugins {
    application
}

dependencies {
    implementation(project(":nn"))
    implementation(project(":artifact"))
    runtimeOnly(project(":execution"))
    runtimeOnly(project(":backends:xla"))
    implementation("com.formdev:flatlaf:3.7.2")
    implementation("com.fifesoft:rsyntaxtextarea:4.0.1")
    implementation("com.google.code.gson:gson:2.13.2")
    implementation("org.eclipse.elk:org.eclipse.elk.alg.layered:0.12.0")
    // ELK's generated layout metadata uses Xbase, which its Maven POM omits.
    runtimeOnly("org.eclipse.xtext:org.eclipse.xtext.xbase.lib:2.36.0")
}

application {
    mainClass.set("io.github.pho001.synaptik.extensions.workbench.Workbench")
    applicationName = "synaptik-workbench"
    applicationDefaultJvmArgs = listOf("-Dflatlaf.useNativeLibrary=false", "--enable-native-access=ALL-UNNAMED")
}

val notebookDoclet = sourceSets.create("notebookDoclet")
val notebookJavadoc = tasks.register<Javadoc>("notebookJavadoc") {
    dependsOn(notebookDoclet.classesTaskName)
    inputs.files(notebookDoclet.output).withPropertyName("notebookDoclet")
    destinationDir = layout.buildDirectory.dir("notebook-javadoc").get().asFile
    source(listOf("tensor", "nn", "state").map {
        rootProject.fileTree("$it/src/main/java") { include("**/*.java") }
    })
    source(sourceSets.main.get().java.matching { include("**/NotebookDisplay.java") })
    classpath = sourceSets.main.get().compileClasspath
    (options as StandardJavadocDocletOptions).apply {
        doclet = "io.github.pho001.synaptik.extensions.workbench.doc.NotebookDoclet"
        docletpath = notebookDoclet.output.classesDirs.toList()
        addStringOption("-index-output", destinationDir!!.resolve("notebook-javadoc.tsv").absolutePath)
        quiet()
    }
}

tasks.processResources {
    from(notebookJavadoc)
}
