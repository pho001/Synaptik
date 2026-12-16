package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.state.StateSchema;

import java.util.HashSet;
import java.util.List;
import java.util.Objects;
import java.util.OptionalInt;

/**
 * Immutable state bindings for one specialized module. State slots follow canonical schema order;
 * input indices and update results refer to the physical ABI, never to frontend Tensor identities.
 * Only the original forward-publication prefix is a user output; appended state updates stay private.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="stateTransition"}
 * @param module specialized StableHLO and physical checked ABI
 * @param schema canonical named-state declarations whose descriptors match bound inputs and updates
 * @param bindings one physical input/update mapping per schema entry in canonical order
 * @param forwardOutputCount number of original user forward publications before private state updates
 */
public record StatefulProgram(StableHloModule module, StateSchema schema,
                              List<Binding> bindings, int forwardOutputCount) {
    /**
     * An absent update carries the previous value without a numerical copy.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="physicalMetadata"}
     * @param inputIndex physical argument slot for this state's previous value
     * @param resultIndex physical non-status output slot for its replacement, or empty to retain it
     */
    public record Binding(int inputIndex, OptionalInt resultIndex) {
        /**
         * Binds a physical state argument to an optional replacement result.
         * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="physicalMetadata"}
         * @param inputIndex nonnegative physical argument position, validated against the module by StatefulProgram
         * @param resultIndex nonnegative physical replacement position, or empty for carry-through
         * @throws IllegalArgumentException if a supplied physical index is negative
         */
        public Binding {
            Objects.requireNonNull(resultIndex, "resultIndex");
            if (inputIndex < 0 || (resultIndex.isPresent() && resultIndex.getAsInt() < 0)) {
                throw new IllegalArgumentException("Negative state ABI index");
            }
        }
    }

    /**
     * Validates complete schema coverage, unique state input positions and exact input/update types.
     * @param module static checked StableHLO whose output slots the bindings reference
     * @param schema immutable canonical state declarations
     * @param bindings one mapping per schema entry, copied in the same canonical order
     * @param forwardOutputCount user-visible prefix length before appended state update publications
     * @throws IllegalArgumentException if coverage, slot positions or descriptors disagree
     */
    public StatefulProgram {
        Objects.requireNonNull(module, "module");
        Objects.requireNonNull(schema, "schema");
        bindings = List.copyOf(bindings);
        if (bindings.size() != schema.entries().size()) throw new IllegalArgumentException("State binding count differs from schema");
        if (forwardOutputCount < 0 || forwardOutputCount > module.forwardResults().size()) {
            throw new IllegalArgumentException("Invalid user forward-output count");
        }
        int resultCount = module.outputs().size() - (module.errorResult().isPresent() ? 1 : 0);
        var inputs = new HashSet<Integer>();
        for (int i = 0; i < bindings.size(); i++) {
            Binding binding = bindings.get(i);
            var entry = schema.entries().get(i);
            if (binding.inputIndex() >= module.inputs().size() || !inputs.add(binding.inputIndex())
                    || !module.inputs().get(binding.inputIndex()).equals(entry.descriptor())) {
                throw new IllegalArgumentException("Invalid state input binding: " + entry.name());
            }
            if (binding.resultIndex().isPresent()) {
                int result = binding.resultIndex().getAsInt();
                if (result >= resultCount || !module.outputs().get(result).equals(entry.descriptor())) {
                    throw new IllegalArgumentException("Invalid state update binding: " + entry.name());
                }
            }
        }
    }
}
