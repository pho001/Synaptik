<!-- docusaurus
title: Studio training and resume
-->

# Studio training and resume

Open **Training / Plan** to start a new run from a [prepared model and data](studio-model-data.md), or open a `.synmodel` with run continuation to [restore its progress](#exact-resume-versus-continuation-versus-fine-tuning). After starting, use **Training** to watch the active worker, inspect saves and decide whether to adopt the result.

## Configure Training / Plan

Training Plan has **Plan**, **Outputs**, **Validation** and **Device** sections. Data source links return to the shared Data configuration. In forms:

- Tab/Shift-Tab or Page Up/Down changes section; Up/Down selects a heading, field or action.
- Space cycles choices/toggles; Enter/Space folds selected headings.
- F2 browses a selected path; Ctrl-U clears it; Left/Right/Home/End edit text.
- Enter commits a field locally. Select a labelled action to submit.
- F5 / **Check plan** performs cold preflight without native compilation.

The pinned **Review & start…**, **Review & resume…** or **Review fine-tuning plan…** action stays above scrolling and folded settings. Enter in **Target epochs** commits it and selects that action. Another Enter checks the plan and opens preflight in Progress. Native compilation requires confirmation there.

With an unsaved training model, Plan shows **Save model & review training...**. If the model still needs a training program, **Configure, save & review training...** opens the loss and optimizer settings from the plan. Studio asks for a destination when it needs to save a new `.synmodel` file and then opens Progress for preflight. The training and validation sources and target epochs stay in the plan.

**Target epochs is a total.** Resume requires at least the saved target, not merely the completed count. If a snapshot has completed six of eight target epochs, leaving the target unchanged runs the remaining two; target nine runs three more. A target of seven is rejected even though it exceeds the completed count. Leave `--epochs` absent to retain the saved target.

The artifact freezes the optimizer settings and native learning-rate schedule. Studio cannot replace SGD with Adam or add cosine warmup after loading a frozen training program. Configure these policies [before capture](../guides/training-optimization.md). Accumulation uses a positive microbatch window and **SUM**, not an implicit mean; values above one require captured accumulation support.

### Validation and checkpoint settings

Training may use an optional evaluation source/program. Monitoring can minimize or maximize a named metric with min-delta/patience and optional best-checkpoint path. Reduce-on-plateau likewise selects metric/mode/factor/patience/min-delta/minimum rate, requires validation, and requires an artifact with runtime learning-rate capability. These policies are not substitutes for a missing evaluation graph.

**Outputs** configures optional automatic destinations for a training snapshot, model file and inference export. Prediction output is required. Before the run, Studio asks if an existing standalone destination may be replaced. **Saves** shows what was actually saved. Best-checkpoint policy output is labelled separately and reserved for actual improvements. Inputs and conflicting output identities are validated before execution.

Editing a field while an unstarted preflight waits for confirmation invalidates that preflight. Review the updated plan before starting. A running or paused execution cannot be replaced from Plan. Draft edits then apply to the **next** execution. The current worker retains its admitted inputs and settings.


## Compiler, device and autotuning

Studio calls the provider selector **Compiler**, even though the CLI flag is named `--runtime`. Device kind is **Device type**, CLI `--backend`. This naming separates XLA/IREE compilation from CPU/GPU hardware.

| Studio field | CLI option | Meaning |
| --- | --- | --- |
| Compiler | `--runtime auto\|xla\|iree` | Auto compares installed providers; explicit ID restricts candidates |
| Device type | `--backend auto\|cpu\|gpu\|metal` | Auto considers CPU/GPU; GPU restricts to compatible GPU targets; `metal` is the legacy explicit technology |
| Device ordinal | `--device N` | Nonnegative provider ordinal, not a compiler identifier |
| Autotuning | `--autotune auto\|on\|off` | Profile reuse/default comparison/additional profile policy |
| Tuning budget (s) | `--tuning-budget 1..3600` | Time allowed for starting extra profile searches, default 30 seconds |
| Rebenchmark / retune | `--retune` | Explicitly refresh selection rather than reusing a profile |

**Defaults:** Both Studio and the CLI select the compiler and device automatically for new training and prediction (`--runtime auto --backend auto --device 0`). Resume restores its saved execution profile unless explicitly overridden. For headless Resume, see [how CLI override groups work](studio-cli.md#resume-execution-overrides). Pin both compiler and device type, for example `--runtime xla --backend cpu`, to use a fixed target without selection benchmarks under default tuning. Catalog discovery is cold; benchmarking and compilation start only when execution is confirmed (immediately in headless mode) or on an explicit **Rebenchmark / retune...** action.

- **Auto** reuses a valid profile. When selection is needed, it compares compiler defaults for allowed targets.
- **On** additionally tries supported provider-declared optimization profiles. A target with no extra supported profiles cannot promise an arbitrary tuning search and may reject On.
- **Off** disables extra optimization-profile searches. It does **not** mean “never benchmark”: Auto compiler/device still requires choosing among default candidates. A completely concrete explicit target can keep the direct compilation path without measurement.

An explicit GPU request fails when no compatible GPU candidate completes; it does not silently become CPU. An explicit provider request does not become another provider. Auto selection may choose among its allowed candidates and reports unsuccessful candidates in the comparison. No field silently rewrites the graph's dtype or precision policy.

### What is measured and saved

Selection compiles disposable sessions from detached current state and independently sampled representative batches, including validation signatures where required. Warmups precede a median of measured samples. The user's model/optimizer state and run cursors are unchanged. The selected profile reports compiler, actual device/technology, options, measured batch time and preparation/warmup duration. A concrete unmeasured target is labelled as such, not assigned a fabricated timing.

The budget controls **extra profile searches**, not a hard total deadline. Baseline candidates, compatibility probes and an active compilation can exceed it. Escape requests cancellation and waits for active compiler cleanup; it does not instantly kill every phase. A cancelled optimization does not start training or replace the prior selected profile.

Use **View selected profile / comparison...** to read cached selection/candidate results without compilation or training. **Rebenchmark / retune...** measures now and saves a profile, but does not start training. Both actions live in Device. Active execution must finish/stop before retuning, so unrelated numerical work does not distort the comparison.

Profiles contain configuration/timing metadata, **not native executables**. A standalone artifact uses a sibling `.synaptik/optimization-profiles/` cache; an experiment uses `optimization-profiles/` inside its root. Saved run configuration carries its selection. Reuse is fingerprinted by logical program, requested target/options, tuning policy/budget, training/accumulation mode, source/signatures, installed provider versions/profiles and host identity. A profile from another machine/configuration can therefore be rejected.

When Resume verifies an older profile against its original fingerprint, it carries forward the same target with the current fingerprint. If verification fails, **Rebenchmark / retune...** creates a new profile for the loaded snapshot.

### Resume and changing execution settings

**Keep the saved target** unless you intend to change how the run executes. Resume normally restores the saved profile without a new search and locks compiler, device and tuning fields. If the profile is unavailable or incompatible, Studio reports it instead of retargeting the run.

**Change the target explicitly.** Select **Change execution settings...** to unlock the fields. CLI runtime or tuning overrides and `--retune` likewise authorize a new selection. Check the transition report for whether a comparison against the previous backend was possible.

When the selected concrete execution target/options change, Studio checks exact restored state on a private session and probes private training updates/losses/final state against the previous backend with dtype-specific tolerances. Target failures/mismatches abort. If the previous runtime cannot be opened/compiled, that unavailability is explicitly reported. Original checkpoint, optimizer slots and data cursors remain unchanged. This bounded compatibility probe does not guarantee bitwise-identical future training across compilers.

### Provider-specific limits

**XLA Metal:** `--allocator platform|bfc` selects an allocator. BFC accepts finite `--memory-fraction` in `(0,1]` and `--preallocate` (false by default). Fraction is allocator policy, **not** a universal host/GPU RAM cap. Studio does not send these options to IREE, which declares its own compiler profiles. Check actual device details and provider diagnostics; a catalog entry does not establish operation or dtype support.

Metal remains experimental and host/package-specific; there is no CPU fallback. IREE does not expose executable inspection or a physical FLOAT8 buffer ABI. Imported ONNX low-precision types instead use portable integer carriers and numeric conversions shared by both CPU providers. A mapped dtype is not a guarantee that all operations execute on all targets; do not assume GPU/F64 availability. See [XLA](../backends/xla.md) and [IREE](../backends/iree.md) for precise provider qualification.


## Start, monitor and control a run

After successful cold preflight, Progress shows **Enter starts native compilation**. Confirm only after reviewing the admitted model, sources, total target, protected inputs and destinations. Native optimization/compilation then runs on the owner, followed by training. No field edit or inspector selection starts it implicitly.

Training offers **Progress**, **Metrics**, **Trace**, **Checkpoints**, **Execution plan** and **Result**. Use Tab/Shift-Tab or the displayed number keys to switch views. Progress shows available actions, including **Open training plan** and **Save checkpoint & stop…**. **Execution plan** shows the worker's admitted configuration. **Result** shows the source model or checkpoint, completed epochs and actions for the result.

| Control | Meaning |
| --- | --- |
| `p` | Request pause at a coherent owner boundary |
| `r` | Continue this paused in-memory run |
| `s` | Request cooperative stop |
| `w` | Request full run checkpoint export |
| `m` / `i` | Request model/state or inference-only export |
| `t` | Inspect the stored model / explicitly read live committed state |
| `b` / `B` | Independently preview training / validation source |
| `e` in managed Progress | Open the next plan/continuation configuration |
| `F4` | Discover state-dependent actions, including operations unavailable as current shortcuts |

Pause/stop are requests, not cancellation of an in-flight native kernel. Wait for the displayed phase/receipt. A full command queue, terminal runner, invalid destination or reserved best-checkpoint target can reject a request. Opening help, Details, model inspection or an action menu does **not** pause training. In managed Studio navigation, returning to another section keeps the existing worker; quitting the application requests stop and waits for cleanup.

**Saves** distinguishes configured destinations from actual `PENDING`, `SAVED` and `FAILED` receipts. Manual requests do not change automatic end targets. If an end export succeeds and a later export fails, the earlier success remains a real saved file. Do not treat a pending model export as an exact-resume checkpoint. After completion, `w` copies the latest confirmed full snapshot from that execution; it is not a new native run. If no snapshot was saved, the page says so rather than relabelling the original restore input as a new result.

## Results: save, adopt, defer or discard

On successful completion or early stop, Studio retains a detached final checkpoint after native cleanup. Open **Review training result / choose active snapshot** from Overview or Training. **Use result in experiment** saves the snapshot if needed and updates the active model and the experiment's active pointer. **Save result** persists it for later use and **Export copy…** publishes a separate file. You can also decide later or discard the unapplied result. Saving, exporting, deferring or discarding leaves the previously active model in place.

Discarding an unapplied result does not delete already saved files or telemetry. Saving during training does not adopt that snapshot. Accepting the result does not erase the run's charts/report. You can revisit results from Training/Overview during this application session without reopening a native owner. There is no new persistent experiment telemetry database: session reports are in memory.

## Exact resume versus continuation versus fine-tuning

Use **Resume** to restore a saved run. Use `r` only to continue a paused worker that is still in memory. Use fine-tuning to start a new phase with new data and choose whether to reset or preserve auxiliary state.

| Action | State/data behavior |
| --- | --- |
| Continue paused run (`r`) | Same in-memory owner, same state, no restore |
| Resume full checkpoint | Restore model, auxiliary state, sampler/progress/controllers; reopen compatible sources |
| Increase target epochs | Continue toward a larger total, not reset completed counts |
| Start/resume from loaded checkpoint | Configure from that original loaded full checkpoint; do not substitute an unrelated later export |
| Fine-tune with new data | New phase and fresh epoch/data counters; explicit auxiliary-state choice |
| Load model artifact | Has no authoritative run/source cursor; not exact Resume |

1. **Open the resumable `.synmodel`.** Check that it is the snapshot you intend to restore and that the required sources are available. An older checkpoint without saved source paths needs explicit source configuration.
2. **Set the total target.** Keep the saved target or raise it; check against the saved target, not the completed count. Keep the saved execution profile unless you explicitly intend to [change execution settings](#resume-and-changing-execution-settings).
3. **Choose Review & resume….** Check the restored progress, sources, target and destinations in cold preflight. Confirm native compilation from Progress only when the reviewed plan is correct.

For headless Resume, the checkpoint supplies the default launch settings when it has a saved recipe:

```sh
synaptik resume --run snapshot.synmodel --epochs 9 --headless
synaptik resume --run snapshot.synmodel --epochs 9 --runtime iree --backend cpu --device 0 \
  --autotune auto --tuning-budget 30 --retune --headless
```

The second command explicitly sets the target and tuning groups and authorizes a fresh selection and its private compatibility probe. Runtime/output overrides replace saved launch defaults, not frozen optimizer graph semantics. Resume never invents new dataset membership or resets the saved RNG to a new seed.


### Fine-tune with new data

For a loaded full snapshot, **Fine-tune with new data...** starts a separate plan. Studio asks before discarding edits to the current Resume plan. Choose whether to reset or preserve optimizer, scaler, schedule and accumulation state. Reset retains exact model parameters, persistent buffers and RNG bits while initializing captured auxiliary slots. Preserve rejects a partial gradient-accumulation window. Text vocabulary mappings must agree. See [portable experiment directories](studio-model-data.md#portable-experiment-directories) for data and snapshot layout.

## Related topics

- [Studio user guide](studio.md)
- [Studio command-line reference](studio-cli.md)
- [Training guide](../guides/training.md)
- [Persistence guide](../guides/persistence.md)
