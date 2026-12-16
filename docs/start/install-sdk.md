<!-- docusaurus
title: Install the Java SDK
sidebar_position: 3
-->

# Install the Java SDK

Use **JDK 27**. To run models, add `synaptik-execution` and one native backend for the machine that will run your application. If you only build symbolic expressions, `synaptik-tensor` needs no backend. Add `synaptik-onnx` only for [ONNX import or export](../extensions/onnx.md).

For [model artifacts or standalone state snapshots](../guides/persistence.md), use `synaptik-artifact`. No native backend is needed to read or write these files.

## Choose where to get the SDK

- **Published release:** choose a version listed in [Maven Central](https://central.sonatype.com/namespace/io.github.pho001.synaptik) and use the [Central configuration](#use-maven-central).
- **Staged build:** use the exact version from your artifacts and [configure the staged repository](#use-a-staged-repository). The examples use `0.1.0-rc.1` as a staged version; they do not imply it is published.

## Choose a native backend

All artifacts use the Maven group `io.github.pho001.synaptik`. Choose one column for the platform you deploy on:

| Backend | macOS arm64 (Apple Silicon) | Linux x86-64 |
|---|---|---|
| XLA | `synaptik-xla-macos-arm64` | `synaptik-xla-linux-x86_64` |
| IREE | `synaptik-iree-macos-arm64` | `synaptik-iree-linux-x86_64` |

The backend JAR contains its native binaries. You do not need to install or build XLA or IREE separately. Add both backends only if you need both; never mix different platform variants of the same backend on one classpath.

## Configure the repository

### Use Maven Central

Maven already uses Central for public releases. For Gradle, add it to `settings.gradle.kts`:

```kotlin
dependencyResolutionManagement {
    repositories { mavenCentral() }
}
```

### Use a staged repository

Obtain the unsigned Maven-format artifacts from the same **Stage SDK repository** workflow run, or [stage from source](../development/releases.md#stage-an-sdk-release-without-publishing).

- **Linux x86-64:** use the Linux artifact; it has the shared Java libraries and Linux backends.
- **macOS arm64:** also obtain the macOS artifact. It only adds macOS backends. After extracting to `sdk-linux` and `sdk-macos`, combine their Maven trees:

```bash
mkdir sdk-repository
cp -R sdk-linux/. sdk-repository/
cp -R sdk-macos/. sdk-repository/
```

Point the consumer at the directory containing `io/github/pho001/synaptik`, not an individual artifact folder. Replace the example `file:` URL with the absolute URL of that directory. The [Gradle and Maven consumer fixtures](../../tools/distribution/test-sdk.py) use this layout.

**Gradle:** use this block in `settings.gradle.kts` instead of the Central-only block:

```kotlin
dependencyResolutionManagement {
    repositories {
        exclusiveContent {
            forRepository {
                maven {
                    url = uri("file:///absolute/path/to/sdk-repository")
                    metadataSources { mavenPom(); ignoreGradleMetadataRedirection() }
                }
            }
            filter { includeGroup("io.github.pho001.synaptik") }
        }
        mavenCentral()
    }
}
```

**Maven:** add this block inside `<project>` and keep Central available for other dependencies:

```xml
<repositories>
  <repository>
    <id>staged-synaptik</id>
    <url>file:///absolute/path/to/sdk-repository</url>
  </repository>
</repositories>
```

## Add the dependencies

The examples use XLA on macOS arm64. Swap the backend artifact ID for your [deployment platform](#choose-a-native-backend) and set **every** Synaptik dependency to the version from the repository you chose.

### Gradle

In `build.gradle.kts` for a Java project:

```kotlin
plugins { java }

java { toolchain { languageVersion = JavaLanguageVersion.of(27) } }

dependencies {
    implementation("io.github.pho001.synaptik:synaptik-execution:0.1.0-rc.1")
    runtimeOnly("io.github.pho001.synaptik:synaptik-xla-macos-arm64:0.1.0-rc.1")
}
```

### Maven

Add the following to your `pom.xml`. The API uses the default compile scope; the native backend uses runtime scope. Maven uses Central by default for a public release.

```xml
<properties>
  <maven.compiler.release>27</maven.compiler.release>
</properties>
<dependencies>
  <dependency>
    <groupId>io.github.pho001.synaptik</groupId>
    <artifactId>synaptik-execution</artifactId>
    <version>0.1.0-rc.1</version>
  </dependency>
  <dependency>
    <groupId>io.github.pho001.synaptik</groupId>
    <artifactId>synaptik-xla-macos-arm64</artifactId>
    <version>0.1.0-rc.1</version>
    <scope>runtime</scope>
  </dependency>
</dependencies>
<build>
  <plugins>
    <plugin>
      <groupId>org.apache.maven.plugins</groupId>
      <artifactId>maven-compiler-plugin</artifactId>
      <version>3.14.1</version>
    </plugin>
  </plugins>
</build>
```


## Run with native access

For a classpath application, give the JVM that runs your code `--enable-native-access=ALL-UNNAMED`.

- **Direct Java launch:** put the flag before the main class or `-jar` option.
- **Gradle `application` plugin:** set `applicationDefaultJvmArgs = listOf("--enable-native-access=ALL-UNNAMED")` inside `application`. This covers Gradle runs and generated start scripts.

**Choose both a provider and a device.** XLA or IREE selects the compiler/runtime; CPU or Metal selects the device kind. Opening the runtime uses the backend already installed and compiles the model locally when asked. It does not install a missing backend or silently switch provider, device or dtype. See [compilers and backends](../backends/index.md) for target support.

**Check the installation:** run [First computation](./first-computation.md#supply-input-values-and-execute-a-real-graph) with your provider. It should print `29.0`.

## Related topics

- [Install Studio or Workbench](./install-apps.md)
- [Build from source](../development/build-from-source.md)
