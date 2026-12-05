<!-- docusaurus
title: Your first model
sidebar_position: 5
-->

# Your first model: layers, parameters and execution

A [model](../appendix/glossary.md#model) composes tensor expressions and gives parameter/state declarations stable names. It is not a second numerical runtime. A [layer](../appendix/glossary.md#layer) such as Linear describes a reusable mathematical transformation and the state needed by that transformation.

## Assemble a small network

The fragment uses `Model` from `nn.model` and `DataType` from `tensor.dtype`. The first two dimensions are explicit: two examples in the batch and three features per example.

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

1. Choose an initializer and prepare the initial named state.
2. Select inference or training expressions deliberately. Stateful layers such as BatchNorm and Dropout have mode-specific behavior.
3. For training, supply a target signature, loss and optimizer.
4. Compile an execution session on an explicit runtime and bind real input values.
5. Retain and save the correct level of state if the run must be resumed.

Each decision has its own guide: [initialization](../guides/initialization.md), [precision](../guides/precision.md), [execution](../guides/execution.md), [training](../guides/training.md) and [persistence](../guides/persistence.md). The practical examples include the required parameter and input values rather than relying on hidden variables from a different application.

## Related topics

- [All NN layers and Model APIs](../reference/nn/index.md)
- [Data preparation](../guides/data.md)
- [Studio](../extensions/studio.md)
- [Architecture and module boundaries](../architecture/index.md)
