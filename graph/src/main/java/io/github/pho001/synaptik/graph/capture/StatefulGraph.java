package io.github.pho001.synaptik.graph.capture;

import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.List;
import java.util.Objects;

/**
 * Tensor-free captured graph with state bindings in canonical schema order. Only
 * the original forwardOutputCount prefix is user-published; subsequent forward
 * publications describe appended state updates. Several positions can refer to the same
 * physical value. Bindings describe boundaries and do not execute mutation or request gradients.
 * Non-RNG updates may have unresolved dimensions; specialization checks the exact
 * concrete result descriptor against the fixed state schema before execution.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="stateCapture"}
 *
 * @param graph captured publications, including any appended state updates
 * @param schema canonical named state descriptors
 * @param bindings one input/update mapping per schema entry in schema order
 * @param forwardOutputCount length of the original user-forward-publication prefix
 */
public record StatefulGraph(CapturedGraph graph, StateSchema schema,
                            List<StateBinding> bindings, int forwardOutputCount) {
    /**
     * Copies bindings and checks distinct input ports, schema descriptors and update roles.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="stateCapture"}
     *
     * @param graph non-null captured graph
     * @param schema non-null state schema
     * @param bindings complete schema-ordered mappings
     * @param forwardOutputCount size of original user output prefix
     * @throws IllegalArgumentException if counts, ports, descriptors or prefix bounds disagree
     * @throws NullPointerException if required metadata or binding elements are null
     */
    public StatefulGraph {
        Objects.requireNonNull(graph, "graph");
        Objects.requireNonNull(schema, "schema");
        bindings = List.copyOf(bindings);
        if (bindings.size() != schema.entries().size()) {
            throw new IllegalArgumentException("state bindings must exactly cover the schema");
        }
        if (forwardOutputCount < 0 || forwardOutputCount > graph.forwardOutputs().size()) {
            throw new IllegalArgumentException("user forward prefix is outside the forward publications");
        }
        var logical = graph.graph();
        boolean[] bound = new boolean[logical.inputs().size()];
        for (int i = 0; i < bindings.size(); i++) {
            StateBinding binding = bindings.get(i);
            var entry = schema.entries().get(i);
            int inputIndex = binding.inputIndex();
            if (inputIndex >= logical.inputs().size()) {
                throw new IllegalArgumentException("state input is outside the graph inputs: " + entry.name());
            }
            if (bound[inputIndex]) {
                throw new IllegalArgumentException("state entries must have distinct graph inputs");
            }
            bound[inputIndex] = true;
            if (!entry.descriptor().equals(logical.value(logical.inputs().get(inputIndex)).descriptor())) {
                throw new IllegalArgumentException("state input descriptor differs from schema: " + entry.name());
            }
            if (binding.updateIndex().isPresent()) {
                int updateIndex = binding.updateIndex().getAsInt();
                if (updateIndex >= graph.forwardOutputs().size()) {
                    throw new IllegalArgumentException("state update is outside the forward publications: " + entry.name());
                }
                var result = logical.value(graph.forwardOutputs().get(updateIndex)).descriptor();
                if (entry.role() == StateRole.RNG ? !entry.descriptor().equals(result) : !acceptsUpdate(entry.descriptor(), result)) {
                    throw new IllegalArgumentException("state update descriptor differs from schema: " + entry.name());
                }
            }
        }
    }

    private static boolean acceptsUpdate(TensorDescriptor destination, TensorDescriptor result) {
        if (!destination.hasSameElementType(result)) return false;
        var shape = result.shape();
        if (!shape.isRanked()) return true;
        var expected = destination.shape();
        if (shape.rank() != expected.rank()) return false;
        for (int axis = 0; axis < shape.rank(); axis++) {
            if (shape.dimension(axis) instanceof StaticDimension extent && !extent.equals(expected.dimension(axis))) return false;
        }
        return true;
    }
}
