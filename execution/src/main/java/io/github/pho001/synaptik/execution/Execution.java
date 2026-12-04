package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.ArtifactLimits;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.training.TrainingStep;
import io.github.pho001.synaptik.runtime.DeviceBuffer;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.Program;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Stateless borrowing facade over a caller-owned runtime. One-shot host calls close all temporary
 * code and device values. For repeated device execution, compile a function and own its lease.
 * There is no Tensor storage, implicit data discovery or additional executable cache.
 *
 * <p>Choose one-shot {@code compute}/{@code backward} for cold host-to-host work, or compile a function/session for deliberate reuse. Explicit tensor-leaf identities define the input ABI; no implicit casts, broadcasts, global data discovery or extra executable cache are added. Pass the same trace context to runtime creation when native stages should join capture/lowering events.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="oneShotComputeAndBackward"}
 *
 * @see io.github.pho001.synaptik.execution.TrainingSession
 */
public final class Execution {
    private final DeviceRuntime runtime;
    private final TraceContext trace;

    private Execution(DeviceRuntime runtime, TraceContext trace) {
        this.runtime = Objects.requireNonNull(runtime, "runtime");
        this.trace = Objects.requireNonNull(trace, "trace");
        runtime.checkAccess();
    }

    /**
     * Creates a stateless borrowing facade; capture/lowering tracing is disabled unless explicitly supplied.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @param runtime caller-owned device runtime borrowed by this facade/session/runner; closing the child does not close it
     * @return a stateless facade borrowing the supplied runtime
     */
    public static Execution on(DeviceRuntime runtime) { return on(runtime, TraceContext.disabled()); }

    /**
     * The trace covers capture/lowering; native stages use the runtime's own trace context.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @param runtime caller-owned device runtime borrowed by this facade/session/runner; closing the child does not close it
     * @param trace synchronous capture/lowering context; supply the same context at runtime creation for native stages
     * @return a stateless facade borrowing the supplied runtime
     */
    public static Execution on(DeviceRuntime runtime, TraceContext trace) { return new Execution(runtime, trace); }

    /**
     * Returns the borrowed runtime; closing the facade/session/runner does not transfer or release runtime ownership.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @return the caller-owned borrowed runtime
     */
    public DeviceRuntime runtime() { return runtime; }
    /**
     * Returns the capture/lowering context; native stages use the context installed on the runtime.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @return the context used for capture/lowering, independent of the runtime-native context
     */
    public TraceContext trace() { return trace; }

    /**
     * Starts capture configuration for ordered forward publications without executing them.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @param outputs ordered symbolic forward expressions to publish, preserving their requested order
     * @return a cold builder retaining the ordered forward expressions
     */
    public FunctionBuilder function(Tensor... outputs) { return function(List.of(outputs)); }

    /**
     * Starts capture configuration for ordered forward publications without executing them.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @param outputs ordered symbolic forward expressions to publish, preserving their requested order
     * @return a cold builder retaining the ordered forward expressions
     */
    public FunctionBuilder function(List<Tensor> outputs) {
        runtime.checkAccess();
        return new FunctionBuilder(this, outputs);
    }

    /**
     * Starts model or prebuilt-step training configuration; the runtime remains caller-owned and no batch is executed.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @param model immutable symbolic model with ordered descriptors, canonical named state and mode-specific forward definitions
     * @return a cold builder borrowing this execution runtime and retaining the model or prebuilt frozen step
     */
    public TrainingBuilder training(Model model) {
        runtime.checkAccess();
        return new TrainingBuilder(this, Objects.requireNonNull(model, "model"));
    }

    /**
     * Starts model or prebuilt-step training configuration; the runtime remains caller-owned and no batch is executed.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @param step already captured training step whose optimizer, objective, selected paths and control support remain frozen
     * @return a cold builder borrowing this execution runtime and retaining the model or prebuilt frozen step
     */
    public TrainingBuilder training(TrainingStep step) {
        runtime.checkAccess();
        return new TrainingBuilder(this, Objects.requireNonNull(step, "step"));
    }

    /**
     * Starts read-only model configuration, or supplies a frozen read-only graph for a prebuilt training step.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @param model immutable symbolic model with ordered descriptors, canonical named state and mode-specific forward definitions
     * @return a cold inference builder, or this training builder with its read-only graph recorded
     */
    public InferenceBuilder inference(Model model) {
        runtime.checkAccess();
        return new InferenceBuilder(this, Objects.requireNonNull(model, "model"));
    }

    /**
     * Loads a detached frozen model program and values for explicit inference/training compilation; path overloads enforce artifact limits.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @param artifact detached frozen program plus named values to load without recapturing a symbolic model
     * @return a cold builder retaining the loaded frozen program and detached state
     */
    public ArtifactBuilder load(ModelArtifact artifact) {
        runtime.checkAccess();
        return new ArtifactBuilder(this, Objects.requireNonNull(artifact, "artifact"));
    }

    /**
     * Opens a graph-defined training session at the artifact's exact current state.
     * Loading never runs initialization; use {@link StatefulTrainingSession#initialize()} to reset explicitly.
     * @param artifact a detached artifact with an interchange training definition
     * @return an owned session borrowing this facade's runtime
     * @throws IllegalStateException if the runtime is unavailable or the artifact has no interchange training
     */
    public StatefulTrainingSession statefulTraining(ModelArtifact artifact) {
        synchronized (runtime) {
            runtime.checkAccess();
            return new StatefulTrainingSession(this, Objects.requireNonNull(artifact, "artifact"));
        }
    }

    /**
     * Loads a detached frozen model program and values for explicit inference/training compilation; path overloads enforce artifact limits.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @return a cold builder retaining the loaded frozen program and detached state
     * @throws java.io.IOException if bounded model-artifact parsing or integrity validation fails
     */
    public ArtifactBuilder load(Path path) throws IOException {
        return load(path, ArtifactLimits.defaults());
    }

    /**
     * Loads a detached frozen model program and values for explicit inference/training compilation; path overloads enforce artifact limits.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @param limits explicit admission ceilings for the corresponding document and nested values
     * @return a cold builder retaining the loaded frozen program and detached state
     * @throws java.io.IOException if bounded model-artifact parsing or integrity validation fails
     */
    public ArtifactBuilder load(Path path, ArtifactLimits limits) throws IOException {
        runtime.checkAccess();
        return load(Artifacts.load(path, limits));
    }

    /**
     * Captures, compiles and executes explicit host bindings, closes temporary leases, and returns detached forward values.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="oneShotComputeAndBackward"}
     * @param output symbolic forward expression to publish as a detached result
     * @param bindings explicit map from tensor input-leaf identities to exact-descriptor detached host values
     * @return detached forward value(s) in the requested publication order
     */
    public HostValue compute(Tensor output, Map<Tensor, HostValue> bindings) {
        return compute(List.of(output), bindings).getFirst();
    }

    /**
     * Executes explicit leaf bindings and returns detached values in publication order.
     * Extra leaf bindings are explicit unused ABI inputs; missing required leaves are rejected.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="oneShotComputeAndBackward"}
     * @param outputs ordered symbolic forward expressions to publish, preserving their requested order
     * @param bindings explicit map from tensor input-leaf identities to exact-descriptor detached host values
     * @return detached forward value(s) in the requested publication order
     */
    public List<HostValue> compute(List<Tensor> outputs, Map<Tensor, HostValue> bindings) {
        synchronized (runtime) {
            runtime.checkAccess();
            return evaluate(CaptureRequest.forward(outputs), bindings, 0).forward();
        }
    }

    /**
     * Evaluates the scalar objective and ordered target gradients with explicit host bindings; no gradient storage is attached to tensors.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="oneShotComputeAndBackward"}
     * @param loss floating rank-zero objective to evaluate and differentiate at the supplied explicit bindings
     * @param targets ordered tensor identities with respect to which the chosen scalar objective is differentiated
     * @param bindings explicit map from tensor input-leaf identities to exact-descriptor detached host values
     * @return detached objective and ordered target gradients
     */
    public BackwardResult backward(Tensor loss, List<Tensor> targets, Map<Tensor, HostValue> bindings) {
        targets = List.copyOf(targets);
        synchronized (runtime) {
            runtime.checkAccess();
            HostResults result = evaluate(CaptureRequest.withGradients(loss, targets), bindings, targets.size());
            return new BackwardResult(result.forward().getFirst(), result.gradients());
        }
    }

    private record HostResults(List<HostValue> forward, List<HostValue> gradients) {}

    private HostResults evaluate(CaptureRequest request, Map<Tensor, HostValue> bindings, int targetCount) {
        Objects.requireNonNull(bindings, "bindings");
        var leaves = new ArrayList<Tensor>(bindings.size());
        var values = new ArrayList<HostValue>(bindings.size());
        for (var binding : bindings.entrySet()) {
            leaves.add(Objects.requireNonNull(binding.getKey(), "binding input"));
            values.add(Objects.requireNonNull(binding.getValue(), "binding value"));
        }
        var captured = GraphCapture.capture(request.withInputs(leaves), trace);
        Program module = runtime.lower(captured, trace);
        for (int i = 0; i < values.size(); i++) {
            if (!module.inputs().get(i).equals(values.get(i).descriptor())) {
                throw new IllegalArgumentException("Host binding descriptor differs from specialized input " + i);
            }
        }
        try (var function = runtime.compile(module)) {
            var inputs = new ArrayList<DeviceBuffer>(values.size());
            Throwable primary = null;
            try {
                for (int i = 0; i < values.size(); i++) {
                    inputs.add(runtime.upload(module.inputs().get(i), values.get(i).data()));
                }
                try (var result = function.execute(inputs)) {
                    var physical = new ArrayList<HostValue>(result.outputs().size());
                    for (DeviceBuffer output : result.outputs()) {
                        physical.add(HostValue.adopt(output.descriptor(), output.toHost()));
                    }
                    var forward = new ArrayList<HostValue>(module.forwardResults().size());
                    for (int slot : module.forwardResults()) forward.add(physical.get(slot));
                    HostValue[] gradients = new HostValue[targetCount];
                    for (var publication : module.gradients()) {
                        gradients[publication.targetIndex()] = physical.get(publication.resultIndex());
                    }
                    return new HostResults(List.copyOf(forward), List.copyOf(Arrays.asList(gradients)));
                }
            } catch (RuntimeException | Error failure) {
                primary = failure;
                throw failure;
            } finally {
                closeInputs(inputs, primary);
            }
        }
    }

    static void closeInputs(List<DeviceBuffer> inputs, Throwable primary) {
        Throwable failure = primary;
        for (int i = inputs.size() - 1; i >= 0; i--) {
            try {
                inputs.get(i).close();
            } catch (RuntimeException | Error closeFailure) {
                if (failure == null) failure = closeFailure;
                else if (failure != closeFailure) failure.addSuppressed(closeFailure);
            }
        }
        if (primary == null) {
            if (failure instanceof RuntimeException exception) throw exception;
            if (failure instanceof Error error) throw error;
        }
    }

    static void closeOnFailure(AutoCloseable resource, Throwable failure) {
        if (resource == null) return;
        try {
            resource.close();
        } catch (Throwable cleanup) {
            if (cleanup != failure) failure.addSuppressed(cleanup);
        }
    }
}
