package io.github.pho001.synaptik.runtime.spi;

import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.runtime.Program;
import io.github.pho001.synaptik.runtime.StatefulProgram;
import io.github.pho001.synaptik.trace.TraceContext;

/**
 * Backend-owned lowering of logical programs; the runtime does not prescribe an IR dialect.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="compilerWithBindings"}
 */
public interface ProgramCompiler {
    /**
     * {@return immutable static program accepted by the paired native client}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="compilerWithBindings"}
     * @param graph Tensor-free captured graph with forward and gradient publication selections
     * @param bindings concrete dimension substitutions; use ShapeBindings.empty() for static graphs
     * @param trace observer for specialization and semantic lowering, not native compilation
     */
    Program lower(CapturedGraph graph, ShapeBindings bindings, TraceContext trace);
    /**
     * {@return immutable program plus schema-ordered physical state bindings}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="statefulLoweringWithBindings"}
     * @param graph captured pure transition and named-state bindings, not live device state
     * @param bindings concrete dimension substitutions preserving the logical graph's constraints
     * @param trace specialization/lowering observer
     */
    StatefulProgram lower(StatefulGraph graph, ShapeBindings bindings, TraceContext trace);
}
