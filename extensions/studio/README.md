# Synaptik Studio

Studio is a standalone terminal application. Its Gradle build uses JDK 27, the public Synaptik SDK and the editor palette shared with Workbench. You can copy this directory outside the framework checkout. The command-line launcher is `synaptik`.

## Edit and exchange models

Use **F4 → Import ONNX...** to save a native `.synmodel`, then **Edit model...** for a verified definition. **w** updates an editable document and **Shift-W** chooses a destination. In the layer inspector you can promote eligible shared weights or explicitly replace an inactive Dropout. Confirm replacement to reuse an existing file. **Save or export active file...** offers standard ONNX, optional Synaptik operators and a separate inference-only option.

## Build and run

Set `repo` to the absolute path of a Maven repository containing the SDK, the platform backends and `io.github.pho001.synaptik.apps:model-catalog`. In the Studio directory run

```bash
./gradlew -PsdkRepository="$repo" check distZip installDist
build/install/synaptik/bin/synaptik --help
build/install/synaptik/bin/synaptik
```

The default dependency version is `0.1.0-SNAPSHOT`. Use `-PsynaptikVersion=0.1.0-rc.1` to select another SDK and matching palette. Set the application version independently with `-PreleaseVersion=1.0.0`. Tests and distributions require macOS arm64 or Linux x86-64. The ZIP under `build/distributions/` includes the XLA and IREE providers and uses the installed JDK. The release script in `tools/bundle-studio.sh` adds a pinned Temurin JRE and tests both CPU providers.

## Stage dependencies from source

When building locally, run these commands in the Synaptik repository first. Pass the same absolute repository path to Studio.

```bash
repo="$PWD/build/app-dependencies"
./gradlew -PsdkRepository="$repo" stageSdkLibraries stageSdkBackends
./gradlew -p extensions/model-catalog -PsdkRepository="$repo" check publish
```

For a versioned build, pass `-PreleaseVersion` to the SDK staging command and the same value as `-PsynaptikVersion` to the palette and Studio builds.

## Application boundary

Studio owns its CLI, terminal screens, diagrams, training forms, experiment directories and snapshot naming. It stores experiment references relative to the model document. Synaptik owns model state, graph semantics, execution, continuation and the portable file formats. Studio's `checkSdkBoundary` task rejects internal APIs and direct dependencies on provider implementations or their SPI.
