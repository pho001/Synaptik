package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.runtime.StatefulProgram;

import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.trace.TraceContext;

import java.util.ArrayList;
import java.util.Objects;
import java.util.OptionalInt;

/**
 * Maps named state publications through ordinary specialization/lowering, without a second AD pass.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="statefulLoweringWithBindings"}
 */
public final class StatefulLowering {
    private StatefulLowering() {}

    /**
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="loweringWithTrace"}
     * @param graph captured transition with concrete dimensions and named-state declarations
     * @return detached checked StableHLO program and state bindings; tracing disabled
     */
    public static StatefulProgram lower(StatefulGraph graph) {
        return lower(graph, ShapeBindings.empty(), TraceContext.disabled());
    }

    /**
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="loweringWithTrace"}
     * @param graph captured transition whose dimensions need no external bindings
     * @param trace specialization/lowering observer; no native compilation occurs
     * @return checked program plus physical state bindings
     */
    public static StatefulProgram lower(StatefulGraph graph, TraceContext trace) {
        return lower(graph, ShapeBindings.empty(), trace);
    }

    /**
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="statefulLoweringWithBindings"}
     * @param graph logical pure transition with named-state declarations
     * @param bindings concrete shape substitutions for specialization
     * @return detached checked program with schema-ordered bindings; tracing disabled
     */
    public static StatefulProgram lower(StatefulGraph graph, ShapeBindings bindings) {
        return lower(graph, bindings, TraceContext.disabled());
    }

    /**
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="statefulLoweringWithBindings"}
     * @param graph captured logical transition; updates are publications, not in-place writes
     * @param bindings concrete substitutions resolving every required dimension symbol
     * @param trace specialization/lowering observer
     * @return detached StableHLO program plus physical state bindings; absent updates retain prior values
     */
    public static StatefulProgram lower(StatefulGraph graph, ShapeBindings bindings, TraceContext trace) {
        return lower(graph, bindings, trace, false);
    }

    static StatefulProgram lower(StatefulGraph graph, ShapeBindings bindings, TraceContext trace, boolean nativeFft) {
        Objects.requireNonNull(graph, "graph");
        StableHloModule module = StableHloLowering.lower(graph.graph(), bindings, trace, nativeFft);
        var stateBindings = new ArrayList<StatefulProgram.Binding>(graph.bindings().size());
        for (var binding : graph.bindings()) {
            OptionalInt result = binding.updateIndex().isPresent()
                    ? OptionalInt.of(module.forwardResults().get(binding.updateIndex().getAsInt()))
                    : OptionalInt.empty();
            stateBindings.add(new StatefulProgram.Binding(binding.inputIndex(), result));
        }
        return new StatefulProgram(module, graph.schema(), stateBindings, graph.forwardOutputCount());
    }
}
