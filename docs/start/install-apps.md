<!-- docusaurus
title: Install Studio or Workbench
sidebar_position: 4
-->

# Install Studio or Workbench

## Choose an application

| If you want to… | Application guide | Launch from the extracted directory | Bundled backends |
|---|---|---|---|
| Work with models from a terminal | [Studio](../extensions/studio.md) | `./bin/synaptik --help` | XLA and IREE |
| Run Java cells in a desktop notebook | [Workbench](../extensions/workbench.md) | `./bin/synaptik-workbench` | XLA and IREE |

These are separate application downloads, not Java SDK dependencies.

## Install and check the launcher

1. **Check the application prerequisites.** The Studio release ZIP includes Java. Workbench needs JDK 27 (`JAVA_HOME` or `java` on `PATH`) and a graphical desktop session.
2. **Choose the release ZIP.** When available on [GitHub Releases](https://github.com/pho001/Synaptik/releases), use `macos-arm64` for Apple Silicon or `linux-x86_64` for Linux x86-64.
3. **Extract and launch.** Open a terminal in the extracted distribution directory and run the command above. Studio should print its CLI help. Workbench should open the notebook window; [run one cell](../extensions/workbench.md#open-run-and-save) to check the editor.

The launchers grant Java native access. You do not need Gradle, Maven, Python, CMake, or a separately installed SDK or compiler. A successful launch does not qualify every device or model: see [compilers and backends](../backends/index.md) for platform support and experimental Metal.

## Related topics

- [Build application ZIPs from source](../development/build-from-source.md#build-studio-and-workbench)
- [Install the Java SDK](./install-sdk.md)
