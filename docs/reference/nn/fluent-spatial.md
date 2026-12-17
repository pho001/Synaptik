<!-- docusaurus
title: Fluent global pooling and spatial layout
-->

# Fluent global pooling and spatial layout

Use global pooling for one result per batch and channel, or [windowed pooling](layers.md#pooling) for one result per window. Both take channel-first inputs. Global pooling takes no geometry arguments and always removes the spatial axes, producing `[B,C]`.

| Suffix | Input layout | Global axes |
| --- | --- | --- |
| `1d` | `[B,C,W]` | `2` |
| `2d` | `[B,C,H,W]` | `2, 3` |
| `3d` | `[B,C,D,H,W]` | `2, 3, 4` |

Choose `globalAveragePool*` for the mean (floating input) or `globalMaxPool*` for the maximum (numeric input). See [global pooling](reduction-selection.md#global-spatial-pooling) for gradient rules and [recurrent layers](recurrent.md) for time-major sequences instead.

A saved authored window keeps its configured kernel, padding, dilation, ceil mode and logical input. To edit its stride, use `ModelRevision.withPoolingStride(useId, strides...)`; pass widths in spatial order (`W`, `H,W`, or `D,H,W`). The edited window keeps its use identity, and downstream result descriptors follow the revised layout.

## Global pooling calls

### globalAveragePool1d() {#fluentGlobalAveragePool1d}

<ApiExample file="FluentLayerExamples.java" region="fluentGlobalAveragePool1d" />

### globalMaxPool1d() {#fluentGlobalMaxPool1d}

<ApiExample file="FluentLayerExamples.java" region="fluentGlobalMaxPool1d" />

### globalAveragePool2d() {#fluentGlobalAveragePool2d}

<ApiExample file="FluentLayerExamples.java" region="fluentGlobalAveragePool2d" />

### globalMaxPool2d() {#fluentGlobalMaxPool2d}

<ApiExample file="FluentLayerExamples.java" region="fluentGlobalMaxPool2d" />

### globalAveragePool3d() {#fluentGlobalAveragePool3d}

<ApiExample file="FluentLayerExamples.java" region="fluentGlobalAveragePool3d" />

### globalMaxPool3d() {#fluentGlobalMaxPool3d}

<ApiExample file="FluentLayerExamples.java" region="fluentGlobalMaxPool3d" />
