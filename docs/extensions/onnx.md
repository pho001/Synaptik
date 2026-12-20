<!-- docusaurus
title: ONNX import and export
-->

# ONNX import and export

Use ONNX to bring supported graphs into Synaptik or exchange them with other tools. Inference, import and export are separate checks:

| Goal | What Synaptik does | What to check |
| --- | --- | --- |
| **Run inference** | Executes a native graph on your selected backend, without ONNX Runtime or Python | The provider must support the graph's operations and types; Studio batch prediction requires dense public ports |
| **Import an ONNX model** | Converts supported graphs and initializer state into a native artifact | Import does not prove execution support or turn an inference graph into a Studio training plan |
| **Export to ONNX** | Writes standard ONNX by default and preserves portable phases | The target runtime must support the result; Synaptik-domain operators and inference-only export are separate opt-ins |

Check the [compatibility reference](onnx-compatibility.md) for accepted imports, standard export and observed backend support. For `TrainingInfo` and `Gradient`, see [advanced ONNX graphs](onnx-advanced.md).

## Import, predict and export in Studio

1. **Import to `.synmodel`.** In **Overview**, choose **Import ONNX...** (also in F4), or select an `.onnx` file through **Open…**. In the import dialog, F2 browses `.onnx` files and directories. Confirm replacement to reuse an existing model path. Esc returns to the previous view.
2. **Inspect the definition.** Choose **Edit model...** to edit verified blocks. In the block inspector, the parameter action applies to every use of a shared weight. A disabled Dropout stays inactive until you explicitly replace it with a training Dropout and choose a probability and seed.
3. **Check the ports, then predict.** Open **Model → I/O** to check port names, types and order. If Studio cannot lay out the diagram, it opens **Captured IR** instead. Go to **Predict**, choose compatible `.synbatches` input and an output path, and run prediction. Supply only the required positional inputs, in order; Studio uses saved initializer defaults without named overrides. Use [Java](#execute-in-java) for composite ports or per-call overrides. See [Studio prediction](studio-prediction.md) for publication and output checks.
4. **Choose export scope and verify the files.** Use **F4 → Save or export active file... → Export ONNX**. The default writes standard ONNX and preserves portable phases. You can independently opt into the Synaptik domain or inference-only export. Check the reported omissions after an inference-only write and keep any generated `.bin` beside its `.onnx` graph.

Studio exports the graph and state saved in the selected `.synmodel`. You can confirm replacement of the original `.onnx`. Save a live prediction session from Java if you need its exact RNG cursor. To use the imported signature as the start of a native architecture, **Edit as New Model...** on a capture with saved state offers **Start a fresh NN definition from these inputs** and asks before opening the empty definition.

## Execute in Java

Follow [Install the Java SDK](../start/install-sdk.md), then add `io.github.pho001.synaptik:synaptik-onnx` at the same version as `synaptik-execution` and your native backend. Inside the Synaptik checkout, the adapter is `project(":extensions:onnx")`.

Save this example as `OnnxPrediction.java`. It assumes `model.onnx` has one required `FLOAT32 [2, 3]` input and dense numeric output ports. Substitute the host values and installed provider for your model and environment.

```java
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.Onnx;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.shape.Shape;

public class OnnxPrediction {
    public static void main(String[] args) throws IOException {
        var saved = Path.of("model.synmodel");
        Artifacts.save(saved, Onnx.read(Path.of("model.onnx")));
        // The native file now contains the weights, including any external ONNX data.
        var model = Artifacts.load(saved);
        var inputs = List.of(HostValue.floats(Shape.of(2, 3), 1f, 2f, 3f, 4f, 5f, 6f));

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(model).compileInference()) {
            var outputs = session.run(inputs); // Detached host values in output port order.
            System.out.println(outputs.getFirst().descriptor());
            session.save(Path.of("prediction-state.synmodel"));
            Onnx.write(Path.of("model-export.onnx"), session.artifact());
        }
    }
}
```

Pass required arguments in `session.inputTypes()` order. The result order matches `session.outputTypes()`. `session.run(requiredInputs, overrides)` takes a `Map<String, HostValue>` for dense tensor defaults; `session.runValues(requiredInputs, overrides)` takes a `Map<String, ? extends Value>` and supports structured defaults, including text, complex and sparse values. Every replacement must have the default's exact logical type and concrete shape. Overrides affect only that call.

For structured values, use `session.runValues(requiredInputs)` or the overload with overrides. Construct collections with `SequenceValue.of(elementType, values)`, `OptionalValue.empty(elementType)` or `OptionalValue.of(elementType, value)`. An absent optional is not an optional containing an empty sequence. `MapValue`, `StringTensorValue`, `ComplexTensorValue` and `SparseTensorValue` also work through `runValues`. The device-buffer `infer(...)` API does not run structured graphs.

## Edit a saved import in Java

The ONNX module is optional. Once you have saved the import with `Artifacts.save(Path.of("a.synmodel"), Onnx.read(Path.of("scores.onnx")))`, a process with the native SDK can open and edit the file. In `scores.onnx` the only top-level block named `activation` is a single-input ReLU.

Here `input` and `output` are paths to `a.synmodel` and `b.synmodel`.

<ApiExample file="DataPersistenceExamples.java" region="editActivation" />

The inserted block uses the model’s precision policy and the exact input type of `activation`. Other consumers of that input keep their connections. To export from a process with `synaptik-onnx`, use `Onnx.write(Path.of("edited.onnx"), Artifacts.load(output))`.

Check `original.program().source()` before offering layer edits. A supported computation may have no verified layer boundaries, for example when it uses structured values or stored training algorithms. You can still inspect, execute and copy that document subject to the backend's capabilities.

## Save state or export ONNX

Model and graph properties travel through ONNX. Application settings such as canvas positions and input bindings stay in the native `.synmodel` under `ModelMetadata.applicationProperties()`. An imported property with the same key remains independent and is exported with its original value.

- **Exact inference continuation:** `InferenceSession.save(Path)` writes a native `.synmodel`. `InferenceSession.artifact()` returns a detached artifact with the current saved state, including the private RNG cursor after successful calls; you can also persist it with `Artifacts.save(Path, ModelArtifact)`. Copying the original imported artifact later is not the same as saving the session.
- **Graph interchange:** `Onnx.write(Path, ModelArtifact)` can replace an existing ONNX graph. It includes portable graph-defined phases by default and refuses before publication if the graph needs the Synaptik domain or would lose training/evaluation phases. Export does not transfer a private RNG cursor or promise bit-for-bit samples from other runtimes.
- **Storage policy:** `Onnx.write(path, artifact, storage)` accepts `Onnx.WeightStorage.AUTO`, `EMBEDDED` or `EXTERNAL`. `Onnx.writeNew(path, artifact, storage)` fails rather than replacing an existing graph. External weights live in a sibling file; a saved native `.synmodel` is self-contained.
- **Explicit scope or dialect:** `Onnx.write(path, artifact, storage, options)` and `Onnx.writeNew(path, artifact, storage, options)` return `Onnx.ExportResult`. Set `options` with `new Onnx.ExportOptions(allowSynaptikDomain, inferenceOnly)`; both flags default to `false`. Check `omittedPhases()` after an inference-only write.
- **Experiment resume:** Keep the `.synmodel` with its continuation section for sampler/source cursors, metrics and launch settings. Neither ONNX nor an inference-only export replaces a resumable model.

To author a model without ONNX, use native `StructuredOps`, `Fourier`/`Signal`, `Resize`/`Image`, and `FittedModels`. The same export profiles apply to native and imported artifacts. See [compatibility and file limits](onnx-compatibility.md) before relying on an export for another runtime.
