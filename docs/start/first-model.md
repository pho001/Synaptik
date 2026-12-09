<!-- docusaurus
title: Your first model
sidebar_position: 5
-->

# Your first model: layers, parameters and execution

Build a [model](../appendix/glossary.md#model) with two Linear layers and a ReLU. It takes three features per example and declares one output per example. A [layer](../appendix/glossary.md#layer) describes a reusable transformation and the state it needs; the model composes those expressions and names the state. Neither is a numerical runtime.

## Assemble a small network

**Symbolic example.** Use `Model` from `nn.model` and `DataType` from `tensor.dtype`. A batch of two examples with three features each gives a FLOAT32 output descriptor of shape `[2, 1]`. Building the model does not produce predictions or initialize parameters.

<ApiExample file="GettingStartedExamples.java" region="symbolicModel" />

```mermaid
flowchart LR
    X[Input: batch 2, features 3] --> L1[Linear: 3 input features, 4 output features]
    L1 --> R[ReLU activation]
    R --> L2[Linear: 4 input features, 1 output feature]
    L2 --> Y[Output: shape 2 by 1]
```

A Linear layer combines the input features with trainable weights and, when enabled, a bias. ReLU replaces negative activations with zero. Its role is not merely changing the shape: inserting a nonlinear activation prevents the two affine layers from collapsing mathematically into one affine transformation.

## Parameter declaration is not initialization

The builder declares which parameters the model needs. It does not assign a fresh random matrix every time you inspect a model or call its symbolic forward function. Actual initialization belongs to an explicit [initializer and state workflow](../guides/initialization.md).

For a Linear layer, the canonical weight convention is `[outFeatures, inFeatures]`. With a batch matrix $X$, weight $W$ and bias $b$, the layer computes

$$
Y=XW^{\mathsf T}+b.
$$

$W^{\mathsf T}$ is the transpose of the stored weight. The [Linear reference](../reference/nn/index.md) explains the parameter shapes, derivatives, precision conversion and actual implementation. Do not infer this convention from another library's parameter name: the declared shape is part of the API.

## The next steps are separate decisions

1. [Initialize named state](../guides/initialization.md). Choose [parameter and compute precision](../guides/precision.md) separately from the input descriptor.
2. Choose inference or training expressions. Layers such as BatchNorm and Dropout behave differently in each mode.
3. To predict, [compile an inference session](../guides/execution.md#inference-sessions) on an explicit runtime and bind real inputs.
4. To train, [supply a target signature, loss and optimizer](../guides/training-first-update.md). [Choose what to save](../guides/training-resume.md#choose-the-file-for-the-next-operation) if you need to pick up later.

## Related topics

- [All NN layers and Model APIs](../reference/nn/index.md)
- [Data preparation](../guides/data.md)
- [Studio](../extensions/studio.md)
- [Architecture and module boundaries](../architecture/index.md)
