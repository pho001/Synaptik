<!-- docusaurus
title: Verifying changes
sidebar_position: 4
-->

# Verify the consumer-visible contract

Choose checks that prove the behavior you changed. Use the repository's Gradle wrapper and Java toolchain; native tests also require a supported provider host, its prerequisites and native access. See [module boundaries](../architecture/modules.md) and the [contribution guides](index.md) for what a change can affect.

## Follow the affected lifecycle, not just the edited file

- **Descriptor-only fix:** test frontend admission and inference.
- **New primitive:** cover each advertised consumer, including derivative, lowering or persistence behavior where applicable.
- **Stateful or persistence change:** check rejection and preservation of old state, or historical compatibility and malformed-input admission, as appropriate.
- **Backend optimization:** execute the public program and check its results. A different IR string alone does not prove either behavior or performance.

```mermaid
flowchart LR
  C[Public contract] --> U[Pure descriptor / expression tests]
  U --> A[AD value and higher-derivative tests]
  A --> G[Capture / specialize / persist]
  G --> N[Native public consumer]
  N --> D[Documentation snippet verification]
```

Not every change needs every box. Select the boxes it actually reaches and keep the negative cases that establish its boundary. A provider test cannot replace pure descriptor rejection, and a pure evaluator cannot establish a native compiler's dtype/precision support.

## Focused checks

The following are examples using existing projects and JUnit classes. Narrow the test selection to the actual change, then run its necessary integration consumers once all edits have landed.

```sh
# Pure typed descriptor semantics, no native execution required by this selected test.
./gradlew :tensor:test --tests '*OperationInferenceTest'

# Structural capture and concrete-shape rules.
./gradlew :graph:test --tests '*GraphCaptureTest' --tests '*GraphSpecializerTest'

# Artifact wire/validation boundary.
./gradlew :artifact:test --tests '*ProgramCodecTest'

# Supported Java signatures and extension dependency boundaries.
./gradlew checkPublicApi testPublicApi checkExtensionBoundaries

# A real shared lowering/native higher-derivative consumer.
./gradlew :compilers:stablehlo:test --tests '*ControlFlowHigherDerivativesTest'

# Provider-specific public consumer regressions.
./gradlew :backends:xla:test --tests '*ElementwiseLossRegressionTest'
./gradlew :backends:iree:test --tests '*IreeWorkflowTest'
```

Gradle project dependencies can prepare native resources even when one chosen test is structurally focused. Read the [XLA](../backends/xla.md) and [IREE](../backends/iree.md) setup/qualification pages before interpreting a toolchain failure as a mathematical regression. Do not claim a provider passed if it was unavailable or skipped.

For an intentional public declaration change, review the generated signature diff before explicitly updating the baseline. The [public surface guide](public-api.md) defines the exact policy, roles and limits of this check.

## Numerical tests need a stated reason

Use known values and descriptors first. For `sum(x*x)` at F64 `x=[2,-3]`, the scalar is `13`, the first derivative is `[4,-6]` and the derivative of its summed gradient is `[2,2]`. This checks actual mathematical behavior, not a particular private VJP node sequence. Broadcasting tests should choose unequal dimensions so an accidental reduction/expansion cannot pass unnoticed.

Finite differences are useful away from discontinuities, saturation and singularities. Specify the perturbation and dtype-aware tolerance; a finite-difference mismatch exactly at a tie does not override the documented subgradient policy. Test nonfinite values, signed zero, overflow/underflow or low precision only to the degree the operation/provider contract promises them. Avoid claiming universal bitwise cross-provider equality from one CPU execution.

For multi-output operations, select several live output cotangents together. For scope/control changes, include zero iterations, inactive branches/rows, aliases and higher AD where supported. A numerical-zero cotangent is not interchangeable with structural absence, especially around inactive singular arithmetic.

## Verify the actual boundary representation

- **Capture:** explicit unused input order, ordered forward aliases that share one physical output, rejection of duplicate targets within one gradient request, valid aliases across forward/gradient or separate gradient-request roles, canonical producer siblings, disconnected target metadata and no retained frontend body objects in primitives.
- **Specialization:** symbolic-to-concrete shapes, repeated-symbol constraints, fixed bindings, underdetermined equations and invalid concrete geometry.
- **State:** full schema/name/descriptor match, optional carry-forward updates, correct update/publication roles, accepted next state and unchanged old state after rejection.
- **Persistence:** new semantic attributes survive a public save/load/use roundtrip; historical fixtures still mean what their version promises; unknown IDs, bad fingerprints and bounded malformed data reject.
- **Native execution:** actual checked results and lifetime behavior through public runtime/Execution APIs, on each advertised provider/device configuration.
- **Diagnostics:** enabling/filtering observers leaves graph/numerical behavior unchanged; sink RuntimeExceptions are isolated; underlying failures remain the original failures.

## Documentation is executable consumer code

Keep short initialized fragments in shared documentation classes and reference their named snippet regions from Markdown/Javadocs. Their `verify()` methods must execute representative real behavior, not just construct objects or catch/ignore failures. GraphExamples.verify checks captured publications, concrete shape binding, successful diagnostic capture and native values/gradients/control-flow results through Execution.

The documentation workflow owns generated Javadocs, snippet expansion and website/link checking; use the current tasks described in [documentation development](documentation.md). A snippet that compiles can still be misleading if comments describe symbolic values as already read back. State dtype, shape, mathematical values and the exact boundary at which evaluation occurs.

## Reporting evidence

Report commands actually run, their observed results, and any unavailable target/toolchain. Distinguish a pure semantic test, an emitted-representation assertion, a native execution result and a documentation check. A successful build is evidence of integration, not blanket numerical qualification of every operation/backend.

## Related topics

- [Adding an operation](adding-operation.md)
- [Backend qualification](../backends/index.md)
- [Diagnostics versus capture](../architecture/diagnostics.md)
- [Documentation workflow](documentation.md)
