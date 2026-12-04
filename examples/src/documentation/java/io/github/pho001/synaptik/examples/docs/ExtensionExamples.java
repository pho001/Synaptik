package io.github.pho001.synaptik.examples.docs;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.RuntimeOptimization;
import io.github.pho001.synaptik.execution.StateSlice;
import io.github.pho001.synaptik.execution.StoredDocumentKind;
import io.github.pho001.synaptik.execution.run.BatchSourceState;
import io.github.pho001.synaptik.execution.run.RunOptions;
import io.github.pho001.synaptik.execution.run.RunProgress;
import io.github.pho001.synaptik.execution.run.RunValidation;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.RuntimeDescriptor;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalDouble;

/**
 * Public-API-only fragments for a separate application: cold capability discovery,
 * preflight, bounded inspection and real artifact persistence. No native device is opened.
 * Examples deliberately do not depend on Studio implementation classes.
 *
 * <p>Cold compiler metadata example:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.ExtensionExamples" region="compilerCatalog"}
 * <p>Typed detached state inspection example:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.ExtensionExamples" region="boundedInspection"}
 */
public final class ExtensionExamples {
    private ExtensionExamples() {}

    /**
     * Reads installed providers' declared capabilities without allocating a device.
     * A declared target still needs admission when its runtime is opened.
     *
     * @return immutable provider descriptors, ordered by provider identifier
     * @see Runtimes#catalog()
     */
    public static List<RuntimeDescriptor> compilerCatalog() {
        // @start region="compilerCatalog"
        var compilers = Runtimes.catalog(); // Metadata only; no native runtime or tensors.
        for (var compiler : compilers) {
            for (var target : compiler.targets()) {
                // First profile is the default; further profiles enable measured tuning.
                boolean tunable = target.supportsAutotuning();
                if (tunable && target.profiles().size() < 2) throw new AssertionError("Missing tuning profiles");
            }
        }
        return compilers;
        // @end region="compilerCatalog"
    }

    /**
     * Constructs an explicit CPU request; this is not device discovery or compilation.
     *
     * @return XLA CPU device ordinal zero, with no provider-specific options
     * @see RuntimeOptimization.Settings#defaults()
     */
    public static RuntimeConfiguration executionSettings() {
        // @start region="executionSettings"
        var requested = RuntimeConfiguration.cpu("xla").device(0);
        var tuning = new RuntimeOptimization.Settings(RuntimeOptimization.Autotuning.OFF, 30, false);
        // The budget is seconds for extra searches, not a native-compilation deadline.
        if (tuning.budgetSeconds() != 30) throw new AssertionError("Unexpected budget");
        return requested; // Detached configuration; Runtimes.open(requested) is a separate decision.
        // @end region="executionSettings"
    }

    /**
     * Checks a coherent resume cursor and counters without consuming any source.
     *
     * @return admitted progress after seven committed batches over five-batch epochs
     * @see RunValidation#validateProgress(RunOptions, BatchSourceState, RunProgress, long, long)
     */
    public static RunProgress metadataPreflight() {
        // @start region="metadataPreflight"
        var plan = RunOptions.epochs(3); // Total target, not three additional epochs.
        var cursor = new BatchSourceState("application-source-v1", "dataset-content-id", 1, 2, new byte[0]);
        var progress = new RunProgress(7, 28, 0, OptionalDouble.of(0.25), 0.5, 2);
        // Five batches / twenty examples per epoch: 1 * 5 + 2 = 7 committed batches.
        // This validates metadata; real sources also validate their own identity/payload.
        RunValidation.validateProgress(plan, cursor, progress, 5, 20);
        return progress;
        // @end region="metadataPreflight"
    }

    /**
     * Copies two F32 lanes from a detached saved state, preserving the original descriptor.
     *
     * @return lanes [20, 30], shape [2], from offsets one and two of a [4] state tensor
     * @see StateSlice#from(StateSnapshot, String, long, int)
     */
    public static StateSlice boundedInspection() {
        // @start region="boundedInspection"
        var descriptor = new TensorDescriptor(DataType.FLOAT32, Shape.of(4));
        var schema = new StateSchema(List.of(new StateEntry("encoder/weight", StateRole.PARAMETER, descriptor)));
        var saved = StateSnapshot.copyOf(schema, Map.of("encoder/weight",
                MemorySegment.ofArray(new float[] {10, 20, 30, 40})));
        var slice = StateSlice.from(saved, "encoder/weight", 1, 2);
        // Original: F32 [4] = [10,20,30,40]. Detached slice: F32 [2] = [20,30].
        // A saved snapshot has no live session version: slice.stateVersion() is empty.
        return slice;
        // @end region="boundedInspection"
    }

    /**
     * Captures a constant inference artifact using public graph and state contracts.
     *
     * @return a Tensor-free program with one F32 [2] output [3, 3] and no state
     * @see ModelArtifact
     */
    public static ModelArtifact detachedArtifact() {
        // @start region="detachedArtifact"
        Tensor output = Tensor.full(Shape.of(2), ScalarValue.float32(3)); // Symbolic F32 [2] = [3,3].
        var captured = GraphCapture.capture(CaptureRequest.forward(List.of(output)));
        var schema = new StateSchema(List.of());
        var inference = new StatefulGraph(captured, schema, List.of(), 1);
        var program = new ModelProgram(inference, Optional.empty(), Map.of());
        var artifact = new ModelArtifact(program, StateSnapshot.of(schema, Map.of()));
        // Capturing describes values; it does not evaluate them or open a native runtime.
        return artifact;
        // @end region="detachedArtifact"
    }

    /**
     * Saves, classifies and fully reloads an actual artifact without a native provider.
     *
     * @return reloaded detached inference artifact, with its validated output descriptor
     * @throws IOException if atomic persistence or validated loading fails
     * @see StoredDocumentKind#detect(Path)
     */
    public static ModelArtifact coldRoundTrip() throws IOException {
        // @start region="coldRoundTrip"
        Tensor output = Tensor.full(Shape.of(2), ScalarValue.float32(3)); // Symbolic F32 [2] = [3,3].
        var captured = GraphCapture.capture(CaptureRequest.forward(List.of(output)));
        var schema = new StateSchema(List.of());
        var inference = new StatefulGraph(captured, schema, List.of(), 1);
        var program = new ModelProgram(inference, Optional.empty(), Map.of());
        var prepared = new ModelArtifact(program, StateSnapshot.of(schema, Map.of()));
        // Before: detached inference program and empty state; no native runtime or file.
        Path directory = Files.createTempDirectory("synaptik-extension-docs-");
        Path destination = directory.resolve("model.synmodel");
        try {
            Artifacts.save(destination, prepared);
            if (StoredDocumentKind.detect(destination) != StoredDocumentKind.MODEL) {
                throw new AssertionError("Expected model header");
            }
            // Detection only probes a header; load validates payload/schema/checksums/EOF.
            ModelArtifact loaded = Artifacts.load(destination);
            // After: independent detached program/state; execution still requires compilation.
            return loaded;
        } finally {
            Files.deleteIfExists(destination);
            Files.deleteIfExists(directory);
        }
        // @end region="coldRoundTrip"
    }

    /**
     * Exercises a real extension-consumer scenario entirely through supported public APIs.
     * Checks declared metadata, coherent/rejected progress, exact inspection values and
     * persistence; leaves no example artifact behind.
     *
     * @throws IOException if temporary storage or artifact persistence fails
     */
    public static void verify() throws IOException {
        if (!compilerCatalog().stream().map(RuntimeDescriptor::id).toList().equals(Runtimes.providers())) {
            throw new AssertionError("Provider catalog disagrees with installed identifiers");
        }
        if (!executionSettings().equals(RuntimeConfiguration.cpu("xla"))) throw new AssertionError("Changed target");
        if (metadataPreflight().completedExamples() != 28) throw new AssertionError("Changed progress");
        boolean rejected = false;
        try {
            RunValidation.validateProgress(RunOptions.epochs(3),
                    new BatchSourceState("application-source-v1", "dataset-content-id", 1, 2, new byte[0]),
                    new RunProgress(6, 28, 0, OptionalDouble.empty(), 0, 0), 5, 20);
        } catch (IllegalArgumentException expected) { rejected = true; }
        if (!rejected) throw new AssertionError("Incoherent saved progress accepted");
        var slice = boundedInspection();
        if (!slice.values().descriptor().shape().equals(Shape.of(2))
                || !java.util.Arrays.equals(slice.values().toFloatArray(), new float[] {20, 30})
                || slice.stateVersion().isPresent()) throw new AssertionError("Incorrect detached inspection");
        var loaded = coldRoundTrip();
        var inference = loaded.program().inference();
        var graph = inference.graph().graph();
        var output = graph.value(inference.graph().forwardOutputs().getFirst()).descriptor();
        if (inference.forwardOutputCount() != 1 || !graph.inputs().isEmpty()
                || !output.equals(new TensorDescriptor(DataType.FLOAT32, Shape.of(2)))
                || !loaded.state().schema().entries().isEmpty()
                || !Artifacts.programFingerprint(loaded.program()).equals(
                        Artifacts.programFingerprint(detachedArtifact().program()))) {
            throw new AssertionError("Artifact changed across cold persistence");
        }
    }
}
