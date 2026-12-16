package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.runtime.StatefulProgram;
import io.github.pho001.synaptik.runtime.spi.ProgramCompiler;
import io.github.pho001.synaptik.trace.TraceContext;

/**
 * Stateless shared semantic-lowering strategy for XLA and IREE. Does not open a runtime or invoke a
 * native compiler, and does not differentiate again: capture already selected symbolic gradients.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="compilerWithBindings"}
 */
public final class StableHloCompiler implements ProgramCompiler {
    private final boolean nativeFft;

    /** Uses portable real operations for Fourier transforms. */
    public StableHloCompiler() { this(false); }

    private StableHloCompiler(boolean nativeFft) { this.nativeFft = nativeFft; }

    /** Uses StableHLO FFT for a backend that supports complex FLOAT64 transforms at arbitrary static lengths. */
    public static StableHloCompiler withNativeFft() { return new StableHloCompiler(true); }

    /**
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="compilerWithBindings"}
     * @param graph captured logical graph and requested publications
     * @param bindings concrete substitutions resolving all required symbolic dimensions
     * @param trace observer for specialization/lowering only
     * @return detached static StableHLO text and checked physical ABI
     */
    @Override
    public StableHloModule lower(CapturedGraph graph, ShapeBindings bindings, TraceContext trace) {
        return StableHloLowering.lower(graph, bindings, trace, nativeFft);
    }

    /**
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="statefulLoweringWithBindings"}
     * @param graph captured pure transition and named-state bindings
     * @param bindings concrete substitutions for specialization
     * @param trace observer for specialization/lowering only
     * @return detached StableHLO program with physical schema-ordered state bindings
     */
    @Override
    public StatefulProgram lower(StatefulGraph graph, ShapeBindings bindings, TraceContext trace) {
        return StatefulLowering.lower(graph, bindings, trace, nativeFft);
    }
}
