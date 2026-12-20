# Synaptik

Synaptik is a Java tensor and neural-network framework with a **symbolic frontend**, automatic differentiation, explicit model state and pluggable native compiler backends. You compose calculations with `Tensor` and build neural networks with `Model`; the framework captures a logical program and prepares it for execution through XLA or IREE.

A Tensor expression is a description of a value, not automatically an allocated array on a CPU or GPU. This distinction lets the same frontend prepare forward calculations, gradients and stateful training transitions without coupling mathematical operations to a particular device runtime.

## Find the right part of the documentation

Start with the task you want to complete. The [manual](docs/index.md) is readable in Markdown without running a website.

| Your question | Start here |
| --- | --- |
| How do I install Synaptik and execute my first calculation? | [Start here](docs/start/index.md) |
| What is a Tensor, and when do its values actually exist? | [Your first computation](docs/start/first-computation.md) and [tensors and state](docs/guides/tensors-and-state.md) |
| What does a particular operation do, including all its parameters? | [Frontend operation catalogue](docs/reference/frontend/index.md) |
| How does a neural-network layer work mathematically and in code? | [NN layer catalogue](docs/reference/nn/index.md) |
| How do I train, validate, save and resume a model? | [Training guides](docs/guides/training.md) · [Save and resume](docs/guides/training-resume.md) |
| How do I choose a compiler or understand native limitations? | [Compilers and backends](docs/backends/index.md) |
| How do I add the Java SDK to a Gradle or Maven project? | [Install the SDK](docs/start/install-sdk.md) |
| How do I install and use the apps? | [Install Studio or Workbench](docs/start/install-apps.md) · [Studio](docs/extensions/studio.md) · [Workbench](docs/extensions/workbench.md) |
| How do I import a model, run it, or export ONNX? | [ONNX in Studio and Java](docs/extensions/onnx.md) |
| What happens inside each module and package? | [Architecture](docs/architecture/index.md) |
| How do I implement an operation, layer, backend or extension? | [Extending Synaptik](docs/development/index.md) |
| What does an unfamiliar term mean? | [Terminological glossary](docs/appendix/glossary.md) |
| Where are exact Java signatures and overloads? | [Java API reference](docs/reference/api/index.md) |

Use the [Java API](docs/reference/api/index.md) for exact signatures. The manual uses the same canonical source examples where a call needs context or a worked result.

## A small symbolic example

```java
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;

// x describes FLOAT32 values with two rows and three columns:
// [[2, 2, 2],
//  [2, 2, 2]]
Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2));

// Axis 1 is the column axis. Keeping it makes its result size one.
Tensor rowSums = x.sum(1, true);

// rowSums describes shape [2, 1], with expected evaluated values [[6], [6]].
// x is unchanged. No numerical execution or device readback happened here.
```

The [first-computation guide](docs/start/first-computation.md) continues to real compilation, input upload, execution and readback. The [first-gradient guide](docs/start/first-gradient.md) explains how a derivative becomes another executable expression rather than mutable gradient storage on a Tensor.

## Download Studio

Choose the Studio ZIP for Linux x86-64 or macOS arm64 on [GitHub Releases](https://github.com/pho001/Synaptik/releases). Extract it and run `./bin/synaptik` from the extracted directory. The release ZIP bundles Java, XLA and IREE; no installed JDK or build tools are required. The plain Gradle `distZip` and Workbench still use an installed JDK.

## Build prerequisites and development

**Building a checkout:** use **JDK 27**, the checked-in Gradle Wrapper, and `python3` on `PATH` when Gradle configures the native backends. Native preparation needs Python 3.12 or newer; see [Build from source](docs/development/build-from-source.md) for IREE's additional tools and supported hosts. These are build prerequisites, not requirements for running a packaged app.

```sh
# Compile, test and check the module/public-API boundaries.
./gradlew check

# Build library artifacts and applications.
./gradlew build

# Compile and execute the shared documentation examples.
./gradlew :examples:verifyDocumentationExamples

# Generate the aggregated public Java API documentation.
./gradlew documentationJavadoc
```

Native compilers, libraries and caches are generated during the source build from checksum-pinned inputs. They are not prerequisites for [using a packaged SDK or app](docs/start/installation.md). Staging, signing and publication are covered by the [release runbook](docs/development/releases.md).

### Read the manual

The [manual](docs/index.md) is available as Markdown under `docs/`. No server or Node.js is needed to read the files. The rendered website expands the shared Java examples and adds diagrams, search and generated Javadocs. See [documentation development](docs/development/documentation.md) only if you want to build or preview that website.

## Module boundaries

- `tensor` owns symbolic values, typed operations, shape/dtype rules and symbolic differentiation.
- `graph` captures immutable Tensor-free logical programs and specializes symbolic dimensions.
- `state` defines named values; `artifact` stores portable models and standalone state snapshots.
- `nn`, `training` and `data` provide composition, training-program assembly and input pipelines.
- `signal`, `image` and `ml` provide native Synaptik operations for transforms, sampling and fitted models. ONNX uses these same operations.
- `trace` defines detached diagnostic events and their collection.
- `runtime` defines shared devices, buffers, compiled-function leases and backend SPI.
- `stablehlo` emits shared IR and physical publication metadata.
- `backends/xla` and `backends/iree` integrate their native compilers and execution engines.
- `execution` offers sessions, initialization, run control, inspection and resume above those boundaries.
- [Studio](extensions/studio/README.md) is a standalone Gradle application built against the SDK. It provides the [terminal interface and CLI](docs/extensions/studio.md).
- [Workbench](extensions/workbench/README.md) is a standalone Gradle application built against the SDK. It provides [desktop Java notebooks](docs/extensions/workbench.md), with one JShell session per tab, inline plots and model diagrams.
- `extensions/onnx` translates graphs and saved values, including supported graph-defined training phases, between [ONNX and Synaptik](docs/extensions/onnx.md). Execution belongs to Synaptik.
- `examples` contains runnable applications and shared documentation fragments.

The [module and package map](docs/architecture/index.md) explains these responsibilities and dependencies in detail. Public Java APIs and implementation packages are documented separately; publishing implementation source does not make every internal helper a supported extension point.

## Support, precision and release status

This repository is under active development. A backend's presence does not guarantee every operation, dtype, device and diagnostic facility. In particular, Metal support requires workload-specific qualification. Unsupported combinations must fail explicitly rather than silently move a computation to another compiler or device.

Mathematical definitions, declared result types, gradient semantics and checked publication are distinct from bit-for-bit numerical identity between compilers. The [precision guide](docs/guides/precision.md) and backend pages explain the actual boundaries instead of promising universal floating-point equivalence.

A binary release still requires a published support/versioning policy. Passing tests and benchmark results are scoped to the configurations they exercise.

## License

Synaptik's first-party source code and documentation, including Studio and Workbench, are licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution. Third-party components retain their own licenses and notice obligations.
