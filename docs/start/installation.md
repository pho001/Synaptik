---
title: Installation and build prerequisites
sidebar_position: 2
---

# Installation and build prerequisites

Synaptik has two distinct build environments: the Java framework/native adapters and the optional documentation website. Keeping them separate prevents an application using Tensor or Model from acquiring a documentation-tooling dependency.

## Download Studio or Workbench

Studio and Workbench are separate applications, not SDK dependencies. When an application release is available, choose its ZIP for macOS arm64 (Apple Silicon) or Linux x86-64 on [GitHub Releases](https://github.com/pho001/Synaptik/releases). Extract it and run `./bin/synaptik` for Studio or `./bin/synaptik-workbench` for the desktop notebook application. Both use a locally installed **JDK 27**; neither needs Gradle, Maven, Python, CMake or a separately installed SDK to run.

The Studio ZIP includes XLA and IREE; the Workbench ZIP includes XLA. The [backend pages](../backends/index.md) explain native prerequisites and experimental Metal support. A Workbench installation also needs a graphical desktop.

## Framework tools

Use **JDK 27**. The build configures the Java toolchain and compiles with release 27. Java's Foreign Function and Memory API is used at the native boundary; packaged launchers and Gradle Java execution tasks grant the required native access. If you launch your own classpath application, include the appropriate native-access JVM option, such as `--enable-native-access=ALL-UNNAMED` for these unnamed-module examples.

The checked-in `gradlew`, `gradlew.bat`, wrapper JAR and wrapper properties select Gradle 9.9.1 with a distribution SHA-256 checksum. Do not replace this with an arbitrary locally installed Gradle version when diagnosing a reproducibility problem.

Native dependency preparation requires Python 3.12 or newer. IREE's runtime and C bridge additionally require CMake and a working C/C++ compiler/toolchain. Compiler/native packages are pinned by the backend metadata; first preparation needs access to the configured dependency sources. XLA/IREE do not require a separately installed Python framework merely to execute the packaged Java application.

```bash
# From the repository root; JAVA_HOME must select JDK 27.
./gradlew check
./gradlew build

# Build the distributions for the current host from source.
./gradlew :extensions:studio:distZip :extensions:workbench:distZip
```

`check` includes tests and architectural boundary checks. `build` produces generated classes, resources and distributions below module `build/` directories. Those directories are not source dependencies to commit or copy from a previous developer machine.

To produce and verify both release-style ZIPs on the current host, run `bash tools/distribution/package-apps.sh 0.1.0-rc.1`. It runs the extracted launchers, opens a notebook in Workbench, computes a result with XLA CPU and checks that saving preserves that result. On Linux without a graphical session it requires `xvfb-run` and `xauth`. Verified ZIPs are copied to `build/app-distributions/<platform>/`. The GitHub Actions **Application distributions** workflow can build test assets on demand. Pushing a version tag such as `v0.1.0-rc.1` builds the same ZIPs and attaches them to a draft GitHub Release only after both platforms pass; publication is manual.

## Choose a compiler and target explicitly

A compiler provider and a device kind answer different questions. The provider identifies a native compilation/execution integration; the target identifies the kind of device requested from it. CPU versus Metal is not the same choice as XLA versus IREE. Read [compilers and backends](../backends/index.md) before assuming that two providers support identical dtypes, operations or diagnostics.

Unsupported combinations must be reported rather than silently changing the requested compiler, device or stored dtype. Native resources are opened by runtime creation, not simply by reading provider metadata.

## Documentation tools

The website uses Node.js 26 or newer and npm; the supported older LTS branches are Node 22.22.2+ and Node 24.15+. The exact accepted version ranges are in `website/package.json`, and its package lock pins the resolved dependencies. This toolchain is needed to author or publish the manual, not to use a deployed Java model.

```bash
cd website
npm ci
npm start
```

The complete publication process also generates the public Javadocs and verifies the shared examples. Follow [documentation development](../development/documentation.md) rather than publishing a partial site with missing API assets.

## External data is optional

A clean checkout does not require `../Synaptik`, a particular home directory, old diagnostic dumps or an existing MNIST training run. Introductory examples use explicit tiny values. Real-data examples explain their data files and preparation separately in the [data guide](../guides/data.md).

The framework is under active development. Host and backend qualification is documented on the relevant [backend pages](../backends/index.md); a successful local build is not a universal compatibility guarantee.

## Related topics

- [First computation](./first-computation.md)
- [Studio](../extensions/studio.md)
- [Verification and contribution workflow](../development/verifying-changes.md)
