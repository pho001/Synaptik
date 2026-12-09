<!-- docusaurus
title: Installation
sidebar_position: 2
-->

# Installation

The SDK and source builds require **JDK 27**; the Studio release ZIP bundles Java. Start with what you want to run:

| Goal | Start here | Bring your own |
|---|---|---|
| Add Synaptik to a Java project | [Java SDK](./install-sdk.md) | Gradle or Maven and a backend for your platform |
| Run a standalone app | [Studio or Workbench ZIP](./install-apps.md) | A desktop session for Workbench; no build tools |
| Build a checkout | [Source build](../development/build-from-source.md) | Python and the native build toolchain |

## Use the Java SDK from a project

[Install the Java SDK](./install-sdk.md) with Gradle or Maven. Add the Java API you use and a native backend for your deployment platform.

### Stage an SDK release without publishing

[Stage the SDK locally](../development/releases.md#stage-an-sdk-release-without-publishing) or [point a consumer project at an existing staged repository](./install-sdk.md#use-a-staged-repository).

## Download Studio or Workbench

[Install Studio or Workbench](./install-apps.md) from a platform ZIP. Studio bundles Java; Workbench uses an installed JDK 27. Neither requires build tools to run.

## Framework tools

[Build from source](../development/build-from-source.md) for the Gradle wrapper, Python and native toolchain requirements, verification commands, and application ZIP builds.

## Choose a compiler and target explicitly

[Compare compilers and backends](../backends/index.md) before choosing a provider and a device such as CPU or Metal.

## Documentation tools

The website has a separate toolchain. Follow [documentation development](../development/documentation.md#build-and-verify) to build the site and generate public Javadocs.

## External data is optional

The introductory examples need no external data. For real datasets, see the [data guide](../guides/data.md).

## Related topics

- [First computation](./first-computation.md)
- [Stage and publish releases](../development/releases.md)
