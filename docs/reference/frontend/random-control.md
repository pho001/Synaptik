<!-- docusaurus
title: Explicit RNG, structured control and recurrent scans
-->

# Explicit RNG, structured control and recurrent scans

Prerequisites: [lazy value identity](concepts.md) and [gradient graphs](../../architecture/index.md). State in this page means an **explicit tensor operand/result**, not a mutable global RNG or a Java-side training mode. Loops and branches carry closed nested expression bodies; ordinary Java control flow only constructs those bodies and is not executed once per device timestep.

## RNG and dropout {#rng}

`GraphRngState.initial(key,counter)` creates a lazy INT64 `[2]` key/counter state; both longs carry exact 64-bit bits. `fromTensor` wraps a matching descriptor and `tensor()` exposes it. `uniform(shape,dataType)` returns floating unit-uniform samples, `normal` standard-normal samples, and both return `RandomResult(output,nextState)`. Identical explicit states describe the same stream position; using the same old state again repeats that position rather than advancing ambient state. Thread `nextState` into the next operation. The current StableHLO mapping uses counter-based SplitMix64 finalization: uniform and dropout consume one counter position per logical element (even dropout probability zero); normal uses Box–Muller pairs and consumes $2\lceil N/2\rceil$ positions for $N$ outputs. Empty tensors consume none and counter arithmetic wraps modulo $2^{64}$. These are implementation-linked guarantees, not a compatibility promise for unrelated runtimes.

`dropout(input,probability)` on state, `Tensor.dropout(probability,state)`, and `RandomOps.dropout` describe inverted dropout. For drop probability $p\in[0,1)$, keep indicator $m_i$, and floating input $x_i$,

$$y_i=\frac{m_i x_i}{1-p},\qquad \bar x_i=\frac{m_i\bar y_i}{1-p}.$$

The mask is a saved BOOL result of the same producer, so backward reuses it rather than resampling. Probability must be finite; $p=1$ is rejected. The public `DropoutResult` exposes output/nextState, while `RandomOps.dropoutProducer` also exposes canonical saved mask ports for advanced producer clients. `initialState` is the low-level tensor factory underlying GraphRngState. Random/state outputs and probability are not differentiable parameters. Backend sample arithmetic and supported floating formats remain backend qualifications; seeded graph construction is not a claim of bit-identical distributions across arbitrary providers.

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

`FunctionBody(formals,outputs)` declares a closed nested DAG. Formals are distinct unbound leaves in positional order; undeclared free inputs are rejected. Outputs may reuse formals and intermediate expressions. `FunctionBody.recomputing(...)` requests the explicit replay/checkpoint strategy, not a second graph's hidden mutable state. Accessors expose immutable formal/output/retained-producer lists for graph consumers.

Each distinct body template owns its formal leaves and local expressions. Allocate separate `Tensor.input` objects for the true and false branches, or for a while condition and update body, even when their descriptors match. Only the actual operands are shared between those templates through positional binding; reusing a formal tensor across templates is rejected by lexical scope validation.

`If.apply(predicate,operands,whenTrue,whenFalse)` requires a scalar BOOL predicate, actual operands matching branch formals, and corresponding branch outputs with identical descriptors. It returns an ordered output list; only the selected runtime branch is active. Reverse mode routes through the chosen closed body and combines operand cotangents. It does not differentiate the predicate. This is distinct from elementwise `where`, which broadcasts a mask and does not promise lazy execution of branch subgraphs.

<ApiExample file="FrontendExamples.java" region="structuredControl" />

`While.apply(initialCarry,invariants,condition,body)` is a pre-test loop. Carry is nonempty and its dtype/shape remains invariant; condition receives carry then invariants and yields one scalar BOOL; body receives the same formal signature and returns only next carry. False on the first test returns initial carry. Actual body iteration count is runtime-dependent and no automatic Java iteration cap is supplied. The caller must define a terminating program. Reverse mode uses structured replay/history rules and differentiates floating carried/invariant dependencies, not Boolean branch decisions. A lexical body's accepted operations and dynamic dimensions must satisfy the structured scope validators, not just its output descriptor.

<ApiExample file="FrontendExamples.java" region="supportWhile" />

## Scan over a shared time axis {#scan}

`ScanBody(carry,step,invariants,nextCarry,emissions[,activity])` separates formal roles. `Scan.apply(initialCarry,sequences,invariants,body,reverse)` binds actual values in those groups. Every sequence has the **same leading time extent** $T$; a step formal matches its sequence with that leading dimension removed. Next carry descriptors exactly match carry formals. Result `finalCarry` contains terminal values and `outputs` contains emissions stacked with leading dimension $T$; private retained histories support differentiation. Execution can specialize a symbolic time extent for both the scan and its pullback. An RNG used inside a scan must be a carry if its state should advance across steps.

The recurrence is $(c_{t+1},e_t)=f(c_t,x_t,u)$, where $c$ is carry, $x_t$ the per-time sequence slice, $u$ invariant operands and $e_t$ emissions. `reverse=true` traverses time backward but does not reverse published time coordinates. Time is not unrolled by Java during construction.

The length-aware overload additionally accepts `validLengths`, `rowCarryCount`, and one `OptionalInt sequenceRowAxis` per sequence. INT64 lengths define each row's valid prefix; the first rowCarryCount carries have a leading row axis, while the remaining carries are shared. Sequence row axes refer to **per-step** shapes, not shapes including time; empty declares a shared sequence. Sequence cotangents retain the original sequence layout, including a nonleading row axis. Invalid time rows preserve row carry, emit zero, and do not enter inactive singular derivative arithmetic. The body must satisfy row-isolation/shape proofs: it cannot silently mix independent masked rows. Supported symbolic scan bodies use fixed extents or one declared named batch symbol, not arbitrary dynamic shape expressions.

`Scan.ValueSemantics(rowAxis,terminal,directInputs)` describes row/terminal provenance: a terminal result has no row axis, and direct-input contributor indices are nonnegative, strictly increasing. Most consumers use ordinary ScanBody construction; activity/semantics APIs serve advanced graph/autograd integration rather than replacing the closure validation.

## Fixed recurrent operations {#recurrent}

`RecurrentScan.rnn`, `gru`, and `lstm` provide named, length-aware operations. All use fully static input `[T,B,F]`, INT64 validLengths `[B]`, initial hidden `[B,H]`, floating weights of the **same dtype**, and an explicit `RecurrentDirection`; omitted bias is absent, not inferred trainable state. Input feature width $F$ and hidden width $H$ are positive. RNN packs one gate, GRU three, LSTM four: input weights `[g*H,F]`, hidden weights `[g*H,H]`, optional bias `[g*H]`. LSTM additionally accepts initial cell `[B,H]`. Outputs have `[T,B,H]`, final hidden `[B,H]`, and final cell for LSTM.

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

For host-directed runtime conditionals, an explicitly returned random value and its dropout mask can be used by the pullback without executing a draw. In a runtime loop, emit the random values, masks and next RNG values consumed by the step. The reverse loop takes its count from the actual tape and reconstructs a prior carry only from saved effects and pure computation. At `n` steps it reads `n` tape rows per emitted residue for the pullbacks and runs at most `n(n−1)/2` pure prefix steps with tape reads for carry reconstruction. At zero steps it reads no row. The tape requires a consistent emission shape within the invocation (the carry itself can still vary). A changed-point Jacobian takes an explicit starting state, makes its own primal tape and does not update the original stream.

## Complete operation and overload catalogue
The signatures below include the fluent `Tensor` facade and the equivalent public factory forms. In a fluent signature the receiver is the input (or query/table/base) operand; in a static form that operand is explicit. Family rules above, the operation description below, and each parameter table apply together. Construction errors concern metadata/configuration; runtime value-domain and backend requirements still apply.


### `IfOps.apply` {#IfOps-apply}

Binds actual operands to a closed structured branch, loop or scan body; the owning class selects its semantics.

<ApiExample file="FrontendExamples.java" region="opIfOpsApply" />

**IfOps**

```java
List<Tensor> apply(Tensor predicate, List<Tensor> operands, FunctionBody whenTrue, FunctionBody whenFalse)
```

| Parameter | Meaning |
| --- | --- |
| `predicate` | scalar BOOL selecting one closed branch at runtime |
| `operands` | ordered actual values bound positionally to each branch formal list |
| `whenTrue` | closed branch body evaluated for a true scalar predicate |
| `whenFalse` | closed branch body evaluated for a false scalar predicate |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/IfOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/IfOps.html)


### `ScanOps.apply` {#ScanOps-apply}

Binds actual operands to a closed structured branch, loop or scan body; the owning class selects its semantics.

<ApiExample file="FrontendExamples.java" region="opScanOpsApply" />

**ScanOps**

```java
ScanResult apply(List<Tensor> initialCarry, List<Tensor> sequences, List<Tensor> invariants, ScanBody body, boolean reverse)
ScanResult apply(List<Tensor> initialCarry, List<Tensor> sequences, List<Tensor> invariants, Tensor validLengths, int rowCarryCount, List<OptionalInt> sequenceRowAxes, ScanBody body, boolean reverse)
```

| Parameter | Meaning |
| --- | --- |
| `initialCarry` | ordered initial loop/scan values with descriptor-invariant carry slots |
| `sequences` | ordered tensors with one common leading time extent |
| `invariants` | ordered values shared unchanged across all loop/scan iterations |
| `body` | closed iteration body with formal signatures matching carry, step and invariant operands |
| `reverse` | whether to traverse from the last coordinate toward the first |
| `validLengths` | INT64 per-row lengths defining valid time prefixes |
| `rowCarryCount` | number of leading carries with independent leading row axes; remaining carries are shared |
| `sequenceRowAxes` | one optional row-axis declaration per step sequence; empty denotes a shared sequence |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ScanOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ScanOps.html)


### `WhileOps.apply` {#WhileOps-apply}

Binds actual operands to a closed structured branch, loop or scan body; the owning class selects its semantics.

<ApiExample file="FrontendExamples.java" region="opWhileOpsApply" />

**WhileOps**

```java
List<Tensor> apply(List<Tensor> initialCarry, List<Tensor> invariants, FunctionBody condition, FunctionBody body)
```

| Parameter | Meaning |
| --- | --- |
| `initialCarry` | ordered initial loop/scan values with descriptor-invariant carry slots |
| `invariants` | ordered values shared unchanged across all loop/scan iterations |
| `condition` | closed pre-test body returning exactly one scalar BOOL |
| `body` | closed iteration body with formal signatures matching carry, step and invariant operands |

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

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `probability` | finite probability of dropping each element, in [0,1); retained values are divided by 1-probability |
| `state` | explicit INT64 [2] RNG graph state; thread nextState to advance the stream |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/RandomOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/RandomOps.html)


### `dropoutProducer` {#dropoutProducer}

Constructs dropout with canonical output, saved BOOL mask and next-state ports.

<ApiExample file="FrontendExamples.java" region="opDropoutProducer" />

**RandomOps**

```java
TensorProducer dropoutProducer(Tensor input, double probability, Tensor state)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `probability` | finite probability of dropping each element, in [0,1); retained values are divided by 1-probability |
| `state` | explicit INT64 [2] RNG graph state; thread nextState to advance the stream |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/RandomOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/RandomOps.html)


### `gru` {#gru}

Constructs the fixed reset/update/candidate GRU producer with explicit lengths and initial hidden state.

<ApiExample file="FrontendExamples.java" region="opGru" />

**RecurrentOps**

```java
TensorProducer gru(List<Tensor> inputs, RecurrentDirection direction)
```

| Parameter | Meaning |
| --- | --- |
| `inputs` | ordered input, lengths, initial hidden, initial cell only for LSTM, input weights, hidden weights, optional bias |
| `direction` | FORWARD or REVERSE traversal within each valid sequence prefix |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/RecurrentOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/RecurrentOps.html)


### `initialState` {#initialState}

Constructs the raw INT64 [2] key/counter graph value without sampling.

<ApiExample file="FrontendExamples.java" region="opInitialState" />

**RandomOps**

```java
Tensor initialState(long key, long counter)
```

| Parameter | Meaning |
| --- | --- |
| `key` | opaque exact 64-bit stream key bits |
| `counter` | opaque exact 64-bit initial stream-position bits |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/RandomOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/RandomOps.html)


### `lstm` {#lstm}

Constructs the fixed input/forget/candidate/output LSTM producer with explicit initial hidden/cell states.

<ApiExample file="FrontendExamples.java" region="opLstm" />

**RecurrentOps**

```java
TensorProducer lstm(List<Tensor> inputs, RecurrentDirection direction)
```

| Parameter | Meaning |
| --- | --- |
| `inputs` | ordered input, lengths, initial hidden, initial cell only for LSTM, input weights, hidden weights, optional bias |
| `direction` | FORWARD or REVERSE traversal within each valid sequence prefix |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/RecurrentOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/RecurrentOps.html)


### `normal` {#normal}

Describes standard-normal floating samples and an explicit continuation state.

<ApiExample file="FrontendExamples.java" region="opNormal" />

**RandomOps**

```java
RandomResult normal(Shape shape, DataType dataType, GraphRngState state)
```

| Parameter | Meaning |
| --- | --- |
| `shape` | non-null requested logical dimensions, independent of physical storage |
| `dataType` | floating representation of each standard-normal sample; non-floating dtypes are rejected |
| `state` | explicit INT64 [2] RNG graph state; thread nextState to advance the stream |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/RandomOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/RandomOps.html)


### `rnn` {#rnn}

Constructs the fixed tanh recurrent producer with explicit lengths, initial hidden state and weights.

<ApiExample file="FrontendExamples.java" region="opRnn" />

**RecurrentOps**

```java
TensorProducer rnn(List<Tensor> inputs, RecurrentDirection direction)
```

| Parameter | Meaning |
| --- | --- |
| `inputs` | ordered input, lengths, initial hidden, initial cell only for LSTM, input weights, hidden weights, optional bias |
| `direction` | FORWARD or REVERSE traversal within each valid sequence prefix |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/RecurrentOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/RecurrentOps.html)


### `uniform` {#uniform}

Describes unit-uniform floating samples and an explicit continuation state.

<ApiExample file="FrontendExamples.java" region="opUniform" />

**RandomOps**

```java
RandomResult uniform(Shape shape, DataType dataType, GraphRngState state)
```

| Parameter | Meaning |
| --- | --- |
| `shape` | non-null requested logical dimensions, independent of physical storage |
| `dataType` | floating representation of each unit-uniform sample; non-floating dtypes are rejected |
| `state` | explicit INT64 [2] RNG graph state; thread nextState to advance the stream |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/RandomOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/RandomOps.html)

## Related topics

- [Frontend index and all operation names](index.md)
- [Dtype, shapes, precision and casting](concepts.md)
- [Supporting public API members](support-api.md)
- [Backend constraints](../../backends/index.md)
