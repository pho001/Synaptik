<!-- docusaurus
title: Training, updates, and continuation
sidebar_position: 6
-->

# Training, updates, and continuation

Start with one checked update if you are new to training. A [model](../appendix/glossary.md#model) defines forward expressions and named state; it has no mutable training mode. A `TrainingStep` freezes gradient and optimizer equations, a `TrainingSession` owns current device state, and a `TrainingRunner` adds data progress, validation and coherent save points.

## What do you want to do?

| Task | Start here |
| --- | --- |
| Check one update end to end | [Run your first optimizer update](training-first-update.md): one scalar weight, with expected loss, gradient and committed value. |
| Train and measure a model | [Train and validate a run](training-run.md): prepare sources, preflight signatures, monitor validation and save. |
| Choose how updates are computed | [Choose an optimization and precision policy](training-optimization.md): optimizers, schedules, SUM accumulation, autocast and loss scaling. |
| Pick up training later | [Save, resume, or start a new training phase](training-resume.md): choose the right file for exact resume, continuation or fine-tuning. |

## Links from the previous guide

### A complete small update

[Run your first optimizer update](training-first-update.md).

### State and optimizer acceptance are different transactions

[Distinguish reported loss, applied updates, and source acknowledgement](training-run.md#loss-optimizer-updates-and-source-acknowledgement).

### Optimizers and parameter groups

[Pick an optimizer and parameter set](training-optimization.md#pick-an-optimizer-and-parameter-set).

### Dynamic loss scaling

[Understand dynamic loss scaling](training-optimization.md#dynamic-loss-scaling).

### SUM accumulation, not implicit averaging

[Configure SUM accumulation](training-optimization.md#sum-accumulation-not-implicit-averaging).

### Native learning-rate schedules

[Choose and index a native schedule](training-optimization.md#native-learning-rate-schedules).

### Runners, validation, and exact continuation

[Train and validate](training-run.md) or [reopen an exact saved run](training-resume.md#reopen-the-exact-saved-run).

## Related topics

- [Models](../reference/nn/index.md), [gradients](../start/first-gradient.md), [execution and ownership](execution.md)
- [Training API](../reference/training/index.md), [runner API](../reference/execution/runners.md), [backend support](../backends/index.md)
- [Persistence](persistence.md), [data pipelines](data.md), [precision](precision.md), [Studio](../extensions/studio-training.md)
