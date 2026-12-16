plugins {
    base
}

listOf("clean", "assemble", "check").forEach { taskName ->
    tasks.named(taskName) {
        dependsOn(subprojects.map { "${it.path}:$taskName" })
    }
}
