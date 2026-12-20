package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.specialization.GraphSpecializer;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.runtime.CompiledFunction;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.stablehlo.StableHloLowering;

import java.util.List;
import java.util.Objects;

/**
 * Cold caller-coordinated configuration. Explicit inputs fix ABI order, including unused leaves.
 * Compilation returns an ordinary Tensor-free runtime code lease, not this frontend builder.
 *
 * <p>Output and explicit input ordering form the ABI. Implicit gradient selection requires a sole scalar output; the explicit loss overload can differentiate a separate scalar while retaining forward publications. Compilation returns an owned lease and borrows the runtime; the builder itself is not an executable cache.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
 *
 * @see io.github.pho001.synaptik.execution.Execution
 */
public final class FunctionBuilder {
    private final Execution execution;
    private CaptureRequest request;
    private ShapeBindings shapes = ShapeBindings.empty();

    FunctionBuilder(Execution execution, List<Tensor> outputs) {
        this.execution = execution;
        request = CaptureRequest.forward(outputs);
    }

    /**
     * Declares explicit ordered ABI leaves, including intentionally unused inputs; missing required leaves still reject.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @param inputs ordered explicit distinct input-leaf tensor identities, including deliberately unused ABI inputs
     * @return this builder with the explicit ordered ABI recorded
     */
    public FunctionBuilder inputs(Tensor... inputs) { return inputs(List.of(inputs)); }

    /**
     * Declares explicit ordered ABI leaves, including intentionally unused inputs; missing required leaves still reject.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @param inputs ordered explicit distinct input-leaf tensor identities, including deliberately unused ABI inputs
     * @return this builder with the explicit ordered ABI recorded
     */
    public FunctionBuilder inputs(List<Tensor> inputs) {
        execution.runtime().checkAccess();
        request = request.withInputs(inputs);
        return this;
    }

    /**
     * Selects gradients of the sole scalar forward output, in target order.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @param targets ordered tensor identities with respect to which the chosen scalar objective is differentiated
     * @return this builder with ordered differentiation targets recorded
     */
    public FunctionBuilder gradients(Tensor... targets) {
        execution.runtime().checkAccess();
        if (request.outputs().size() != 1) {
            throw new IllegalArgumentException("Implicit gradient objective requires exactly one scalar output");
        }
        return gradients(request.outputs().getFirst(), List.of(targets));
    }

    /**
     * Selects one scalar objective without changing the requested forward publications.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @param loss floating rank-zero objective evaluated on the pre-update state
     * @param targets ordered tensor identities with respect to which the chosen scalar objective is differentiated
     * @return this builder with ordered differentiation targets recorded
     */
    public FunctionBuilder gradients(Tensor loss, List<Tensor> targets) {
        execution.runtime().checkAccess();
        var selected = CaptureRequest.withGradients(request.outputs(), loss, targets);
        request = new CaptureRequest(selected.outputs(), selected.gradients(), request.declaredInputs());
        return this;
    }

    /**
     * Fixes named dimensions for lowering and subsequent concrete-signature admission.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @param shapes fixed named-dimension bindings used during concrete lowering and specialization admission
     * @return this builder with fixed named dimensions recorded
     */
    public FunctionBuilder shapes(ShapeBindings shapes) {
        execution.runtime().checkAccess();
        this.shapes = Objects.requireNonNull(shapes, "shapes");
        return this;
    }

    /**
     * Captures once and creates a bounded cache of concrete compiled signatures; the default bound is eight.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @return an owned bounded specialization-cache lease
     */
    public PolymorphicFunction compilePolymorphic() { return compilePolymorphic(Execution.DEFAULT_SPECIALIZATION_LIMIT); }

    /**
     * Captures once and creates a bounded cache of concrete compiled signatures; the default bound is eight.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @param maxSpecializations positive upper bound on retained concrete compiled signatures; eviction releases code leases, not logical training state
     * @return an owned bounded specialization-cache lease
     */
    public PolymorphicFunction compilePolymorphic(int maxSpecializations) {
        if (maxSpecializations <= 0) throw new IllegalArgumentException("Specialization bound must be positive");
        return execution.runtime().withOperation(() -> {
            var captured = GraphCapture.capture(request, execution.trace());
            return new PolymorphicFunction(execution.runtime(), captured, shapes, execution.trace(), maxSpecializations);
        });
    }

    /**
     * Captures and compiles the configured computation, returning ownership of its code/state lease to the caller.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @return the owned compiled function/session, borrowing its runtime
     */
    public CompiledFunction compile() {
        var runtime = execution.runtime();
        return runtime.withOperation(() -> {
            var trace = execution.trace();
            var captured = GraphCapture.capture(request, trace);
            if (GraphSpecializer.requiresRuntime(captured))
                throw new IllegalArgumentException("Functions with runtime shapes or regions require compilePolymorphic()");
            return runtime.compile(StableHloLowering.lower(captured, shapes, runtime.device().target(), trace));
        });
    }
}
