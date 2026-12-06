# Synaptik

Synaptik is a Java tensor and neural-network framework with a **symbolic frontend**, automatic differentiation, explicit model state and pluggable native compiler backends. You compose calculations with `Tensor` and build neural networks with `Model`; the framework captures a logical program and prepares it for execution through XLA or IREE.

A Tensor expression is a description of a value, not automatically an allocated array on a CPU or GPU. This distinction lets the same frontend prepare forward calculations, gradients and stateful training transitions without coupling mathematical operations to a particular device runtime.

## Find the right part of the documentation

The documentation is organized by what you want to accomplish, rather than requiring you to know implementation package names first.

| Your question | Start here |
| --- | --- |
| How do I install Synaptik and execute my first calculation? | [Start here](docs/start/index.md) |
| What is a Tensor, and when do its values actually exist? | [Your first computation](docs/start/first-computation.md) and [tensors and state](docs/guides/tensors-and-state.md) |
| What does a particular operation do, including all its parameters? | [Frontend operation catalogue](docs/reference/frontend/index.md) |
| How does a neural-network layer work mathematically and in code? | [NN layer catalogue](docs/reference/nn/index.md) |
| How do I train, validate, save and resume a model? | [Training](docs/guides/training.md), [data](docs/guides/data.md) and [persistence](docs/guides/persistence.md) |
| How do I choose a compiler or understand native limitations? | [Compilers and backends](docs/backends/index.md) |
| How do I add the Java SDK to a Gradle or Maven project? | [SDK dependency coordinates](docs/start/installation.md#use-the-java-sdk-from-a-project) |
| How do I install the terminal or desktop application? | [Studio and Workbench downloads](docs/start/installation.md#download-studio-or-workbench) |
| What happens inside each module and package? | [Architecture](docs/architecture/index.md) |
| How do I implement an operation, layer, backend or extension? | [Extending Synaptik](docs/development/index.md) |
| What does an unfamiliar term mean? | [Terminological glossary](docs/appendix/glossary.md) |
| Where are exact Java signatures and overloads? | [Java API reference](docs/reference/api/index.md) |

The manual includes explanatory prose, mathematical definitions, Mermaid diagrams and short annotated Java fragments. Shared example sources provide the same regions to the manual and Javadocs, so examples do not become separate, contradictory programs.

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

Use **JDK 27**. Native dependency preparation also uses Python 3.12 or newer; the IREE runtime/bridge build requires CMake and a working C/C++ toolchain. The Gradle Wrapper is checked in with a distribution checksum, so a separate Gradle installation is not required.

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

The first native build fetches checksum-pinned dependencies. Native compilers, libraries and build caches are generated artifacts, not source files to copy into the repository. Packaged execution must use its bundled dependencies instead of a developer's old diagnostic directories. See [installation](docs/start/installation.md) for the separation between build-time tools and runtime requirements.

### Read and preview the manual

The source manual lives in `docs/`. Its website uses Docusaurus, Mermaid and KaTeX, with a local search index rather than requiring a hosted search account.

```sh
cd website
npm ci
npm start
```

For an integrated, checked production build, follow [documentation development](docs/development/documentation.md). Website tooling is separate from the Java framework and is not a dependency of deployed models or Studio.

## Module boundaries

- `tensor` owns symbolic values, typed operations, shape/dtype rules and symbolic differentiation.
- `graph` captures immutable Tensor-free logical programs and specializes symbolic dimensions.
- `state`, `checkpoint` and `artifact` define named values and portable persistence boundaries.
- `nn`, `training` and `data` provide composition, training-program assembly and input pipelines.
- `runtime` defines shared devices, buffers, compiled-function leases and backend SPI.
- `stablehlo` emits shared IR and physical publication metadata.
- `backends/xla` and `backends/iree` integrate their native compilers and execution engines.
- `execution` offers sessions, initialization, run control, inspection and resume above those boundaries.
- `extensions/studio` is Studio: an optional application using the public framework API.
- `extensions/workbench` is a desktop application that opens and saves Java `.ipynb` notebooks in multiple tabs. Each tab has its own JShell session, inline plots, and ELK model diagrams. Use its [standalone ZIP](docs/start/installation.md#download-studio-or-workbench) or run from source with `./gradlew :extensions:workbench:run`.
- `extensions/onnx` converts supported ONNX inference graphs to and from Synaptik model artifacts. [ONNX in Java and Studio](docs/extensions/studio.md#onnx-import-and-export)
- `examples` contains runnable applications and shared documentation fragments.

The [module and package map](docs/architecture/index.md) explains these responsibilities and dependencies in detail. Public Java APIs and implementation packages are documented separately; publishing implementation source does not make every internal helper a supported extension point.

## Support, precision and release status

This repository is under active development. A backend's presence does not guarantee every operation, dtype, device and diagnostic facility. In particular, Metal support requires workload-specific qualification. Unsupported combinations must fail explicitly rather than silently move a computation to another compiler or device.

Mathematical definitions, declared result types, gradient semantics and checked publication are distinct from bit-for-bit numerical identity between compilers. The [precision guide](docs/guides/precision.md) and backend pages explain the actual boundaries instead of promising universal floating-point equivalence.

A binary release still requires a published support/versioning policy. Passing tests and benchmark results are scoped to the configurations they exercise.

## License

Synaptik's first-party source code and documentation, including Studio and Workbench, are licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution. Third-party components retain their own licenses and notice obligations.
