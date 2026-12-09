<!-- docusaurus
title: Graph control, randomness and gradients
-->

# Graph control, randomness and gradients

Use these types to construct structured bodies, pass RNG state explicitly, or inspect symbolic derivatives. For shape requirements, positional binding, and saved histories, see [RNG and structured control](random-control.md).

| Task | Entry point |
| --- | --- |
| Declare a closed branch or loop body | [`FunctionBody`](#functionbody) |
| Pick a branch or iterate to a runtime condition | [`If.apply`](#if), [`While.apply`](#while) |
| Run a custom step across time or use a named recurrent cell | [`ScanBody`](#scanbody) and [`Scan.apply`](#scan), or [`RecurrentScan`](#recurrentscan) |
| Inspect lexical scope without execution | [`StructuredScopes.validate`](#structuredscopes) |
| Draw a sample or apply dropout while carrying state | [`GraphRngState`](#graphrngstate) |
| Get a derivative expression by input identity | [`Gradients.get`](#gradients) |

[Reading the supporting API catalogues](support-api.md) explains the declaration and example conventions.

## FunctionBody {#functionbody}

Closed, immutable nested function with positional leaf formals and symbolic outputs. Every dependency must be declared or derived inside the body; recomputing selects replay rather than executing a Java callback at runtime.

```java
public final class FunctionBody
public FunctionBody(List<Tensor> formals, List<Tensor> outputs)
public static FunctionBody recomputing(List<Tensor> formals, List<Tensor> outputs)
public List<Tensor> formals()
public List<Tensor> outputs()
public List<Tensor> retainedValues()
public List<TensorProducer> producers()
public List<TensorDescriptor> inputDescriptors()
public List<TensorDescriptor> outputDescriptors()
```

<ApiExample file="FrontendExamples.java" region="supportFunctionBody" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/FunctionBody.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/FunctionBody.java)


## If {#if}

Structured runtime branch selected by one scalar BOOL predicate, with matching positional branch signatures and corresponding output descriptors.

```java
public final class If
public static List<Tensor> apply(Tensor predicate, List<Tensor> operands, FunctionBody whenTrue, FunctionBody whenFalse)
```

<ApiExample file="FrontendExamples.java" region="supportIf" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/If.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/If.java)


## While {#while}

Pre-test runtime loop over descriptor-invariant carry and explicit invariants. The shorter overload supplies no invariants. A false initial predicate returns initial carry unchanged.

```java
public final class While
public static List<Tensor> apply(List<Tensor> initialCarry, List<Tensor> invariants, FunctionBody condition, FunctionBody body)
public static List<Tensor> apply(List<Tensor> initialCarry, FunctionBody condition, FunctionBody body)
```

<ApiExample file="FrontendExamples.java" region="supportWhile" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/While.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/While.java)


## Scan {#scan}

Use the first `Scan.apply` overload when all rows are valid across the shared time extent. Use the second for explicit per-row lengths and row-isolation metadata. `ValueSemantics` records a row axis, terminal status, and sorted contributor indices.

```java
public final class Scan
public static ScanResult apply(List<Tensor> initialCarry, List<Tensor> sequences, List<Tensor> invariants, ScanBody body, boolean reverse)
public static ScanResult apply(List<Tensor> initialCarry, List<Tensor> sequences, List<Tensor> invariants, Tensor validLengths, int rowCarryCount, List<OptionalInt> sequenceRowAxes, ScanBody body, boolean reverse)
```

Nested public value types (component accessors follow record components):

```java
public record ValueSemantics(OptionalInt rowAxis, boolean terminal, List<Integer> directInputs)
```

<ApiExample file="FrontendExamples.java" region="supportScan" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/Scan.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/Scan.java)


## ScanBody {#scanbody}

Closed per-step DAG with separate carry, sequence-slice and invariant formals, descriptor-invariant next carry and emissions. Optional activity metadata describes lexical cotangent presence, not numeric zero replacement.

```java
public final class ScanBody
public ScanBody(List<Tensor> carry, List<Tensor> step, List<Tensor> invariants, List<Tensor> nextCarry, List<Tensor> emissions)
public ScanBody(List<Tensor> carry, List<Tensor> step, List<Tensor> invariants, List<Tensor> nextCarry, List<Tensor> emissions, ScanActivity activity)
public List<Tensor> carry()
public List<Tensor> step()
public List<Tensor> invariants()
public List<Tensor> nextCarry()
public List<Tensor> emissions()
public List<Tensor> retainedValues()
public List<TensorProducer> producers()
public Optional<ScanActivity> activity()
public List<Tensor> formals()
public static <T> Set<T> identitySet()
public static void requireShape(Shape shape, DynamicDimension batch)
```

See the [shared scan example](#scan) for body construction and results.

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/ScanBody.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ScanBody.java)


## RecurrentScan {#recurrentscan}

Named time-major length-aware RNN, GRU and LSTM factories, with explicit initial state, packed gate weights, optional rank-one bias and traversal direction. Floating inputs share one dtype and fully static shapes.

```java
public final class RecurrentScan
public static RecurrentScanResult rnn(Tensor input, Tensor validLengths, Tensor initialHidden, Tensor inputWeight, Tensor hiddenWeight, RecurrentDirection direction)
public static RecurrentScanResult rnn(Tensor input, Tensor validLengths, Tensor initialHidden, Tensor inputWeight, Tensor hiddenWeight, Tensor bias, RecurrentDirection direction)
public static RecurrentScanResult gru(Tensor input, Tensor validLengths, Tensor initialHidden, Tensor inputWeight, Tensor hiddenWeight, RecurrentDirection direction)
public static RecurrentScanResult gru(Tensor input, Tensor validLengths, Tensor initialHidden, Tensor inputWeight, Tensor hiddenWeight, Tensor bias, RecurrentDirection direction)
public static LstmRecurrentScanResult lstm(Tensor input, Tensor validLengths, Tensor initialHidden, Tensor initialCell, Tensor inputWeight, Tensor hiddenWeight, RecurrentDirection direction)
public static LstmRecurrentScanResult lstm(Tensor input, Tensor validLengths, Tensor initialHidden, Tensor initialCell, Tensor inputWeight, Tensor hiddenWeight, Tensor bias, RecurrentDirection direction)
```

<ApiExample file="FrontendExamples.java" region="supportRecurrentResults" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/RecurrentScan.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/RecurrentScan.java)


## StructuredScopes {#structuredscopes}

Validates lexical structured-body boundaries for symbolic roots; it does not lower, compile or execute them.

```java
public final class StructuredScopes
public static void validate(List<Tensor> roots)
```

<ApiExample file="FrontendExamples.java" region="supportProducer" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/StructuredScopes.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/StructuredScopes.java)


## GraphRngState {#graphrngstate}

Start a stream with `GraphRngState.initial` or use `fromTensor` with the exact INT64 `[2]` key/counter descriptor. Pass the returned `nextState` into the next sample or dropout operation; no ambient generator is modified.

```java
public final class GraphRngState
public static GraphRngState initial(long key, long counter)
public static GraphRngState fromTensor(Tensor tensor)
public Tensor tensor()
public RandomResult uniform(Shape shape, DataType dataType)
public RandomResult normal(Shape shape, DataType dataType)
public DropoutResult dropout(Tensor input, double probability)
```

<ApiExample file="FrontendExamples.java" region="supportRngResults" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/GraphRngState.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/GraphRngState.java)


## Gradients {#gradients}

Call `get(target)` to get the retained symbolic derivative of a floating scalar, or a fresh matching zero for a disconnected floating target. The map is immutable and keyed by tensor identity; lookup does not evaluate a tensor or add a new entry.

```java
public final class Gradients
public Gradients(Tensor output, Map<Tensor, Tensor> derivatives)
public Gradients(Tensor output, Map<Tensor, Tensor> derivatives, List<PrimalBinding> primalBindings)
public Tensor output()
public Tensor get(Tensor target)
public Map<Tensor, Tensor> asMap()
public List<PrimalBinding> primalBindings()
```

Nested public value types (component accessors follow record components):

```java
public record PrimalBinding(List<Tensor> originals, List<Tensor> replacements, List<Tensor> shared)
```

<ApiExample file="FrontendExamples.java" region="supportGradients" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/Gradients.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/Gradients.java)
