<!-- docusaurus
title: Build from source
sidebar_position: 2
-->

# Build from source

These tools are for building a Synaptik checkout. They are not required to run an application using the [SDK](../start/install-sdk.md) or one of the [packaged applications](../start/install-apps.md).

## Prerequisites

| Tool | When and why you need it |
| --- | --- |
| **JDK 27** | Point `JAVA_HOME` at it; the build compiles with release 27. Gradle Java execution tasks and packaged launchers grant native access for FFM. |
| Checked-in Gradle Wrapper | Use `gradlew` or `gradlew.bat`. It selects 9.9.1 with a distribution SHA-256 checksum. Do not substitute an arbitrary local version when diagnosing reproducibility. |
| **Python 3.12+** | Put `python3` (`python3.exe` on Windows) on `PATH` before Gradle configures XLA or IREE. Preparation uses it as well. |
| **IREE native tools** | CMake 3.26+, C/C++ and a generator such as Ninja; on macOS, use Xcode Command Line Tools for the compiler and SDK. |

The first native preparation needs access to the locked downloads. IREE builds the runtime and C bridge and extracts compiler binaries from a pinned wheel. XLA uses pinned native downloads rather than compiling XLA.

The [backend pages](../backends/index.md) describe platform support, provider-specific tools and optional integrations. A successful local build does not qualify every host and backend combination.

## Build and verify

From the repository root:

```bash
./gradlew build
```

- **Find the outputs:** `build` writes classes, resources and distributions under each module's `build/` directory and runs its checks. These outputs are not source dependencies to commit or copy from another machine.
- **Verify without assembling:** `./gradlew check` includes tests and architectural boundaries. For a targeted change, use [Verifying changes](./verifying-changes.md) to choose the smallest relevant checks.

A clean checkout does not require `../Synaptik`, a particular home directory, old diagnostic dumps or an existing MNIST training run. Introductory examples use explicit tiny values; the [data guide](../guides/data.md) explains separate preparation for real-data examples.

## Build Studio and Workbench

Studio and Workbench each have a separate Gradle build and wrapper. Stage the SDK for the current host, then build the shared editor palette against it. From the repository root run

```bash
repo="$PWD/build/app-dependencies"
./gradlew -PsdkRepository="$repo" stageSdkLibraries stageSdkBackends
./gradlew -p extensions/model-catalog -PsdkRepository="$repo" check publish
(cd extensions/studio && ./gradlew -PsdkRepository="$repo" check distZip)
(cd extensions/workbench && ./gradlew -PsdkRepository="$repo" check distZip)
```

The root `check` covers the framework and its Gradle subprojects. The palette and application checks run separately. Either application directory can move outside the checkout and use the same absolute Maven repository path. The palette belongs to the applications and stays outside the SDK release.

Look in `extensions/studio/build/distributions/` and `extensions/workbench/build/distributions/`. Follow the [application installation guide](../start/install-apps.md) to run the extracted launchers, or the [release guide](./releases.md#package-studio-and-workbench) to build and verify release ZIPs.

## Documentation tools

Node.js and npm are a separate toolchain. They are needed for the website, not to build or run the Java framework. See [documentation development](./documentation.md#build-and-verify) for the website, public Javadocs and shared example checks.
