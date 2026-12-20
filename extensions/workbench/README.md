# Synaptik Workbench

Workbench is a standalone Gradle application. Open this directory as its own project with JDK 27. Java compilation needs only the portable libraries and editor palette. Running, testing and packaging also require the native SDK for macOS arm64 or Linux x86-64. The build uses Maven artifacts and the Gradle wrapper in this directory. You can move the directory outside the Synaptik checkout.

## Edit and exchange models

Open `.onnx` and `.synmodel` files in the same editor. **Save** writes a native model with its current weights. **File → Export ONNX…** writes a valid edit without clearing the undo history or marking it saved. Confirm replacement to reuse the import path. Choose **Keep ONNX batch dynamic** to resolve a reported batch conflict. Captured or structured programs support inspection and copying when editable boundaries are unavailable.

## Build and run

Set `repo` to an absolute path to the staged application dependencies. With the default `0.1.0-SNAPSHOT` SDK, run the following commands in this directory.

```bash
./gradlew -PsdkRepository="$repo" check distZip
./gradlew -PsdkRepository="$repo" run
```

For a different SDK, pass `-PsynaptikVersion=0.1.0-rc.1` to both commands. The separate `-PreleaseVersion=1.0.0` option sets the Workbench distribution version. The ZIP in `build/distributions/` contains the examples, the application and both CPU providers. The build installs the PJRT libraries and IREE compiler tools beside the provider JARs. To exercise the packaged launcher and save a notebook, run `bash tools/verify-distribution.sh 0.1.0-SNAPSHOT` with the application version. This needs a graphical desktop or Xvfb on Linux, a JDK, Python 3 and unzip.

## Prepare dependencies from a Synaptik checkout

Run this once in the **framework** checkout when you need to stage a local SDK. Keep the same absolute repository path when building Workbench elsewhere.

```bash
repo="$PWD/build/app-dependencies"
./gradlew -PsdkRepository="$repo" stageSdkLibraries stageSdkBackends
./gradlew -p extensions/model-catalog -PsdkRepository="$repo" check publish
```

For a versioned SDK pass `-PreleaseVersion=0.1.0-rc.1` to the first Gradle command and `-PsynaptikVersion=0.1.0-rc.1` to the second. The first command supplies the SDK, including ONNX, the source JARs for offline notebook help and the two native backend JARs for the host. The second builds and stages the shared editor palette, `io.github.pho001.synaptik.apps:model-catalog`, at the same version. The palette is an application dependency shared with Studio and stays outside the SDK release.

Workbench owns document tabs, diagram layout, workflow files, notebook execution and save dialogs. Use public Synaptik APIs to inspect, edit, train and persist models. The `check` task includes the application tests and rejects imports of internal packages.
