<!-- docusaurus
title: Stage and publish releases
sidebar_position: 3
-->

# Stage and publish releases

**Staging is not publication.** Prepare the unsigned Java SDK or the application ZIPs first. Publish the SDK through Maven Central and the applications through GitHub Releases only after reviewing the packaged artifacts. Packaging hosts need the [source build prerequisites](./build-from-source.md).

## Stage an SDK release without publishing

On Linux x86-64, build the platform-neutral Java libraries and the Linux backends. On macOS arm64, build the macOS backends. Use a fresh output directory on each host and the **same checkout revision and release version** for both:

```bash
# Linux x86-64:
./gradlew -PreleaseVersion=0.1.0-rc.1 -PsdkRepository=build/sdk-linux stageSdkLibraries stageSdkBackends

# macOS arm64:
./gradlew -PreleaseVersion=0.1.0-rc.1 -PsdkRepository=build/sdk-macos stageSdkBackends
```

Alternatively run the manual [Stage SDK repository workflow](../../.github/workflows/sdk-staging.yml). It stages each host's artifacts and uses [test-sdk.py](../../tools/distribution/test-sdk.py) with Gradle and Maven to compile and run independent JDK 27 consumers.

| Workflow artifact | Contents |
| --- | --- |
| `sdk-staged-linux-x86_64` | Platform-neutral Java libraries and Linux backends. |
| `sdk-staged-macos-arm64` | macOS backends only. |

Neither staging route contacts the Central publishing endpoint. See [SDK installation from staging](../start/install-sdk.md#use-a-staged-repository) if the goal is to use the artifacts before publication.

## Sign and publish the SDK

Copy or extract the two unsigned repositories into `build/sdk-linux` and `build/sdk-macos` on a machine with Python, GPG and the private signing key in its GPG keyring. Run from the repository root, with `GPG_FINGERPRINT` set to the full fingerprint of the signing key:

```bash
export GPG_TTY="$(tty)"  # Lets pinentry unlock a protected key from the terminal.
python3 tools/distribution/central-bundle.py --version 0.1.0-rc.1 \
    --signing-key "$GPG_FINGERPRINT" --output build/synaptik-sdk-0.1.0-rc.1.zip \
    build/sdk-linux build/sdk-macos
```

The [bundle helper](../../tools/distribution/central-bundle.py) packages POMs, library, sources and Javadoc JARs, detached signatures and checksums. The private key remains in the signing machine's GPG keyring.

**For a release, after signing:**

1. Sign in to [Central Publisher Portal](https://central.sonatype.com/) as `pho001`. Check that the verified `io.github.pho001` namespace covers `io.github.pho001.synaptik`.
2. Make the **public** key available through a [Central-supported keyserver](https://central.sonatype.org/publish/requirements/gpg/#distributing-your-public-key).
3. [Upload the bundle manually](https://central.sonatype.org/publish/publish-portal-upload/) and review Central's validation. Publish only when ready.

## Package Studio and Workbench

The [application packaging helper](../../tools/distribution/package-apps.sh) runs only on macOS arm64 and Linux x86-64. In addition to the source build tools, install `unzip`. On Linux without a graphical session, install Xvfb (providing `xvfb-run`) and `xauth` for the Workbench smoke test.

From the repository root, pass the version without the `v` prefix:

```bash
bash tools/distribution/package-apps.sh 0.1.0-rc.1
```

The helper launches Studio from the finished ZIP with the host JDK unavailable to its launcher and checks one prediction with each CPU backend. Studio bundles an unchanged, checksum-pinned Temurin JRE. The extracted Workbench launcher opens a notebook, computes with XLA and IREE on CPU and verifies that saving preserves the results. Both applications install XLA PJRT libraries in `lib/xla-native` and IREE compiler files in `lib/iree-toolchain`. Each application extracts these files from the SDK backend JARs for the host. The helper stages the SDK, builds the shared editor palette against it, then runs the independent application builds and tests. The Studio packaging script and its launch probe live in `extensions/studio/tools`. Verified ZIPs are in `build/app-distributions/<platform>/`.

The [Application distributions workflow](../../.github/workflows/app-distributions.yml) builds test assets for both platforms. A manual run can select just Studio and set a version such as `0.1.0-beta.1`; it does not create releases. Pushing a version tag such as `v0.1.0-rc.1` builds both applications and attaches the ZIPs and the corresponding JRE source archive to a draft GitHub Release only after both platforms pass. Publication is manual.

## Related topics

- [Install Studio or Workbench](../start/install-apps.md)
- [Build and verify the documentation website](./documentation.md#build-and-verify), including public Javadocs and shared examples
