<!-- docusaurus
title: Explicit RNG, structured control and recurrent scans
-->

# Explicit RNG, structured control and recurrent scans

State here is an **explicit tensor operand and result**, not a mutable global RNG or a Java-side training mode.

| If you need to… | Start with | What you get |
| --- | --- | --- |
| Sample values or apply dropout | [`GraphRngState`](#rng) | Output and the next RNG state |
| Choose one runtime branch | [`If.apply`](#if-while) | The chosen branch's ordered outputs |
| Iterate until a runtime condition becomes false | [`While.apply`](#if-while) | The final carry |
| Iterate over a shared time axis | [`Scan.apply`](#scan) | Final carry and stacked emissions |
| Run a named recurrent cell over valid sequence prefixes | [`RecurrentScan.rnn`, `.gru`, or `.lstm`](#recurrent) | Sequence outputs and final states |

Java constructs the closed branch and loop bodies; it does not execute them at each device step. See [lazy value identity](concepts.md) and [gradient graphs](../../architecture/index.md).

## RNG and dropout {#rng}

1. Start with `GraphRngState.initial(key,counter)` or use `GraphRngState.fromTensor` to wrap a tensor with the matching INT64 `[2]` descriptor. Both longs carry exact 64-bit bits. Use `tensor()` to get the underlying value and [`RandomOps.initialState`](#initialState) if you need to construct that value directly.
2. Call `state.uniform(shape,dataType)` for floating unit-uniform samples or `state.normal(shape,dataType)` for floating standard-normal samples. Both return `RandomResult(output,nextState)`. Use [`dropout`](#dropout) instead to mask an existing floating tensor.
3. Pass `nextState` into the next stochastic operation. Reusing the old state repeats the same stream position rather than advancing ambient state.

**Current StableHLO stream:** counter-based SplitMix64 finalization. Uniform and dropout consume one position per logical element, even at dropout probability zero. Normal uses Box–Muller pairs and consumes $2\lceil N/2\rceil$ positions for $N$ outputs. Empty tensors consume none. Counter arithmetic wraps modulo $2^{64}$. These are implementation-linked guarantees, not a compatibility promise for unrelated runtimes.

Use `state.dropout(input,probability)`, `input.dropout(probability,state)`, or `RandomOps.dropout(input,probability,state)` for inverted dropout. For finite drop probability $p\in[0,1)$, keep indicator $m_i$, and floating input $x_i$:

$$y_i=\frac{m_i x_i}{1-p},\qquad \bar x_i=\frac{m_i\bar y_i}{1-p}.$$

**Saved mask:** backward reuses the saved BOOL result of the same producer; it does not resample. `DropoutResult` exposes output and next state. Use [`RandomOps.dropoutProducer`](#dropoutProducer) if you need the canonical saved mask port as well.

**Limits:** $p=1$ is rejected. Random samples, state, and probability are not differentiable parameters. Sample arithmetic and supported floating formats depend on the backend; a seed does not guarantee bit-identical distributions across providers.

<ApiExample file="FrontendExamples.java" region="randomState" />

```mermaid
flowchart LR
  S0["state 0: key/counter"] --> R1["uniform / normal / dropout"]
  R1 --> V1["output 1"]
  R1 --> S1["nextState 1"]
  S1 --> R2["next stochastic operation"]
  R2 --> V2["output 2"]
  R2 --> S2["nextState 2"]
```

## Closed branches and dynamic loops {#if-while}

**Define each closed body:** `FunctionBody(formals,outputs)` takes distinct, unbound formal leaves in positional order and rejects undeclared free inputs. Outputs may reuse formals and intermediate expressions. Accessors expose immutable formal/output/retained-producer lists. Use `FunctionBody.recomputing(...)` to request explicit replay/checkpointing, not mutable state in another graph.

**Declare separate formals:** give each branch, loop condition, and loop body its own `Tensor.input` objects, even when descriptors match. Only positional binding shares the actual operands. The lexical scope validator rejects formal reuse across templates.

**`If.apply`:** pass a scalar BOOL predicate, matching actual operands, and true and false bodies with identical corresponding output descriptors. Only the selected branch is active at runtime. Reverse mode routes through that branch and combines operand cotangents; it does not differentiate the predicate. Elementwise `where` instead broadcasts a mask and does not promise lazy execution of branch subgraphs.

<ApiExample file="FrontendExamples.java" region="structuredControl" />

**`While.apply`:** pass nonempty initial carry, invariants, a pre-test condition, and an update body. Both bodies receive carry then invariants; the condition returns one scalar BOOL and the update returns only next carry with unchanged descriptors. An initially false condition returns the initial carry.

**Runtime iteration count:** no automatic Java iteration cap is supplied; the caller must define a terminating program. Reverse mode uses structured replay/history and differentiates floating carry/invariants, not Boolean decisions. The scope validators check accepted operations and dynamic dimensions, not just output descriptors.

<ApiExample file="FrontendExamples.java" region="supportWhile" />

## Scan over a shared time axis {#scan}

Use `ScanBody(carry,step,invariants,nextCarry,emissions[,activity])` to declare formal roles, then bind actual values with `Scan.apply(initialCarry,sequences,invariants,body,reverse)`.

- **Sequence shape:** every sequence has the same leading time extent $T$; step formals match the sequences with that dimension removed. Next carry descriptors exactly match the carry formals.
- **Result:** `finalCarry` holds the terminal values. `outputs` stacks each emission with leading dimension $T$. Private retained histories support differentiation.
- **Symbolic time and RNG:** execution can specialize $T$ for both the scan and its pullback. Include RNG state in carry if it should advance between steps.

The recurrence is $(c_{t+1},e_t)=f(c_t,x_t,u)$, where $c$ is carry, $x_t$ the per-time sequence slice, $u$ invariant operands and $e_t$ emissions. `reverse=true` traverses time backward but does not reverse published time coordinates. Time is not unrolled by Java during construction.

**Different lengths per row:** pass INT64 `validLengths` for each row's valid prefix, `rowCarryCount` for the number of initial carry slots with a leading row axis, and one optional `sequenceRowAxes` entry per sequence. Remaining carries and sequences with an empty axis entry are shared. The declared row axis applies to the **per-step** shape (without time); sequence cotangents keep the original layout, even if the row axis is nonleading.

**Inactive rows and body checks:** invalid time rows keep their carry, emit zero, and do not enter inactive singular derivative arithmetic. The body must prove row isolation and shape compatibility; it cannot silently mix independent masked rows. Supported symbolic scan bodies use fixed extents or one declared named batch symbol, not arbitrary dynamic expressions.

`Scan.ValueSemantics(rowAxis,terminal,directInputs)` describes row/terminal provenance: a terminal result has no row axis, and direct-input contributor indices are nonnegative, strictly increasing. Most consumers use ordinary ScanBody construction; activity/semantics APIs serve advanced graph/autograd integration rather than replacing the closure validation.

## Fixed recurrent operations {#recurrent}

Start with `RecurrentScan.rnn`, `RecurrentScan.gru`, or `RecurrentScan.lstm`. All use fully static input `[T,B,F]`, INT64 `validLengths` `[B]`, initial hidden `[B,H]`, floating weights of the **same dtype**, and an explicit `FORWARD` or `REVERSE` `RecurrentDirection`. Input width $F$ and hidden width $H$ must be positive. With $g$ packed gates, pass input weights `[g*H,F]`, hidden weights `[g*H,H]`, and optionally bias `[g*H]`. Omitted bias is absent, not inferred trainable state.

| Cell | Packed gates | Additional state |
| --- | --- | --- |
| [`rnn`](#rnn) | One tanh update | None |
| [`gru`](#gru) | Reset, update, candidate | None |
| [`lstm`](#lstm) | Input, forget, candidate, output | Initial and final cell `[B,H]` |

All return sequence output `[T,B,H]` and final hidden `[B,H]`.

For one row, $a_t=W_xx_t+b$, $u_t=W_hh_{prev}$; the symbols denote the corresponding packed gate slices:

- RNN: $h_t=\tanh(a_t+u_t)$.
- GRU gate order is **reset, update, candidate**. $r=\sigma(a_r+u_r)$, $z=\sigma(a_z+u_z)$, $n=\tanh(a_n+r\odot u_n)$, $h_t=(1-z)\odot n+z\odot h_{prev}$. Reset therefore multiplies the projected hidden candidate, not the hidden vector before its matrix multiplication.
- LSTM gate order is **input, forget, candidate, output**. $i=\sigma(a_i+u_i)$, $f=\sigma(a_f+u_f)$, $g=\tanh(a_g+u_g)$, $o=\sigma(a_o+u_o)$, $c_t=f\odot c_{prev}+i\odot g$, $h_t=o\odot\tanh(c_t)$.

Here $\sigma$ is logistic sigmoid and $\odot$ elementwise multiplication. Direction changes traversal within each valid prefix while preserving output time coordinates. Zero-length rows retain their initial states and have zero sequence emissions; inactive padded values do not contribute gradients. Backpropagation traverses the recurrence in the opposite direction, sums shared weight/bias contributions over valid time/batch positions, and returns gradients for input/initial states/weights but not lengths. Higher derivatives use ordinary differentiable working trajectories and row-aware pullbacks rather than treating saved residuals as unrelated constants.

`RecurrentOps.rnn/gru/lstm(inputs,direction)` is the lower-level producer form: positional inputs follow the same order as RecurrentScan (input, lengths, initial hidden, initial cell only for LSTM, input weights, hidden weights, optional bias). Result ports follow sequence output, final hidden, final cell if present. Prefer the named wrapper when producer ports are not needed.

## Gradient and producer results

`TensorProducer(operation,inputs)` validates operation inference and creates canonical output tensors once; `output(i)`, `outputs()`, `outputDescriptors()`, `inputs()` and `operation()` expose that immutable relationship. `TensorProvenance(producer,outputIndex)` identifies a canonical port. Do not synthesize unrelated tensors and treat them as aliases of producer outputs. `TensorExpressions.substitute(outputs,replacements)` replays output expressions with descriptor-compatible identity substitutions and preserves closed-body boundaries; normal application arithmetic uses Tensor or ops factories.

`Gradients.output()` is the scalar root; `asMap()` is the retained identity-keyed derivative map; `get(tensor)` returns a retained derivative or a fresh typed zero for a disconnected floating target; querying does not add it to the immutable map. `primalBindings()` records replay dependencies needed by capture. Gradient tensors are still symbolic and can participate in higher derivatives; numerical readback requires execution. Read the [support API catalogue](support-api.md) for constructor and accessor signatures.

## Implementation and backend scope

[RandomOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/RandomOps.java), [IfOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/IfOps.java), [WhileOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/WhileOps.java), [ScanOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ScanOps.java), [StructuredInference](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/operation/StructuredInference.java) and [RecurrentVjpRules](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/autograd/RecurrentVjpRules.java) define these contracts. Nested body support, shape specialization and execution are qualified by the selected backend; no host fallback is silently inserted by the symbolic API.

**Host-directed runtime conditionals:** return the random value and dropout mask explicitly so the pullback can reuse them without another draw.

**Host-directed runtime loops:** emit the random values, masks, and next RNG values the step consumes. The reverse loop gets its count from the actual tape and reconstructs prior carry only from saved effects and pure computation. At `n` steps, it reads `n` rows per emitted residue for the pullbacks and runs at most `n(n−1)/2` pure prefix steps with tape reads for carry reconstruction. At zero steps it reads no rows. The tape requires consistent emission shape within an invocation; carry can still vary.

**Changed-point Jacobian:** takes an explicit starting state, makes its own primal tape, and does not update the original stream.

## Complete operation and overload catalogue

Use the named wrappers above for ordinary graph construction. These signatures show the factory forms and the fluent dropout form.


### `IfOps.apply` {#IfOps-apply}

Use this factory form of [`If.apply`](#if-while) to return the outputs of the selected closed branch.

<ApiExample file="FrontendExamples.java" region="opIfOpsApply" />

**IfOps**

```java
List<Tensor> apply(Tensor predicate, List<Tensor> operands, FunctionBody whenTrue, FunctionBody whenFalse)
```

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/IfOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/IfOps.html)


### `ScanOps.apply` {#ScanOps-apply}

Use this factory form of [`Scan.apply`](#scan) for final carry and stacked emissions. The second overload handles per-row valid lengths.

<ApiExample file="FrontendExamples.java" region="opScanOpsApply" />

**ScanOps**

```java
ScanResult apply(List<Tensor> initialCarry, List<Tensor> sequences, List<Tensor> invariants, ScanBody body, boolean reverse)
ScanResult apply(List<Tensor> initialCarry, List<Tensor> sequences, List<Tensor> invariants, Tensor validLengths, int rowCarryCount, List<OptionalInt> sequenceRowAxes, ScanBody body, boolean reverse)
```

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ScanOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ScanOps.html)


### `WhileOps.apply` {#WhileOps-apply}

Use this factory form of [`While.apply`](#if-while) for final carry from a pre-test loop.

<ApiExample file="FrontendExamples.java" region="opWhileOpsApply" />

**WhileOps**

```java
List<Tensor> apply(List<Tensor> initialCarry, List<Tensor> invariants, FunctionBody condition, FunctionBody body)
```

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/WhileOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/WhileOps.html)


### `dropout` {#dropout}

Applies inverted floating dropout using explicit graph RNG state and returns both output and continuation state.

<ApiExample file="FrontendExamples.java" region="opDropout" />

**RandomOps**

```java
DropoutResult dropout(Tensor input, double probability, GraphRngState state)
```

**Tensor**

```java
DropoutResult dropout(double probability, GraphRngState state)
```

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/RandomOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/RandomOps.html)


### `dropoutProducer` {#dropoutProducer}

Use this form when you need the saved BOOL mask in addition to the output and next-state ports. Pass the raw INT64 `[2]` state tensor rather than a `GraphRngState` wrapper.

<ApiExample file="FrontendExamples.java" region="opDropoutProducer" />

**RandomOps**

```java
TensorProducer dropoutProducer(Tensor input, double probability, Tensor state)
```

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/RandomOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/RandomOps.html)


### `gru` {#gru}

Returns the [GRU producer ports](#recurrent), with reset, update, and candidate gates.

<ApiExample file="FrontendExamples.java" region="opGru" />

**RecurrentOps**

```java
TensorProducer gru(List<Tensor> inputs, RecurrentDirection direction)
```

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/RecurrentOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/RecurrentOps.html)


### `initialState` {#initialState}

Constructs the raw INT64 [2] key/counter graph value without sampling.

<ApiExample file="FrontendExamples.java" region="opInitialState" />

**RandomOps**

```java
Tensor initialState(long key, long counter)
```

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/RandomOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/RandomOps.html)


### `lstm` {#lstm}

Returns the [LSTM producer ports](#recurrent), including final cell state.

<ApiExample file="FrontendExamples.java" region="opLstm" />

**RecurrentOps**

```java
TensorProducer lstm(List<Tensor> inputs, RecurrentDirection direction)
```

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/RecurrentOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/RecurrentOps.html)


### `normal` {#normal}

Returns standard-normal samples and continuation state. Like [`uniform`](#uniform), it takes a non-null logical shape and a floating `dataType`, independent of physical storage.

<ApiExample file="FrontendExamples.java" region="opNormal" />

**RandomOps**

```java
RandomResult normal(Shape shape, DataType dataType, GraphRngState state)
```

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/RandomOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/RandomOps.html)


### `rnn` {#rnn}

Returns the [tanh RNN producer ports](#recurrent).

<ApiExample file="FrontendExamples.java" region="opRnn" />

**RecurrentOps**

```java
TensorProducer rnn(List<Tensor> inputs, RecurrentDirection direction)
```

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/RecurrentOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/RecurrentOps.html)


### `uniform` {#uniform}

Returns unit-uniform samples and continuation state. As with [`normal`](#normal), pass a non-null logical shape and a floating `dataType`.

<ApiExample file="FrontendExamples.java" region="opUniform" />

**RandomOps**

```java
RandomResult uniform(Shape shape, DataType dataType, GraphRngState state)
```

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/RandomOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/RandomOps.html)

## Related topics

- [Frontend index and all operation names](index.md)
- [Dtype, shapes, precision and casting](concepts.md)
- [Supporting public API members](support-api.md)
- [Backend constraints](../../backends/index.md)
