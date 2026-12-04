package io.github.pho001.synaptik.graph.ir;

import java.util.HashSet;
import java.util.List;
import java.util.Objects;

/**
 * One computation occurrence with ordered input and canonical output ports.
 * Repeated input IDs express reuse; distinct output IDs define separate values.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="logicalGraph"}
 *
 * @param id dense position in the owning graph's node list
 * @param operation primitive semantics or independently scoped control-flow regions
 * @param inputs ordered operand IDs in the enclosing graph
 * @param outputs nonempty distinct result IDs in the enclosing graph
 */
public record GraphNode(NodeId id, GraphOperation operation, List<ValueId> inputs, List<ValueId> outputs) {
    /**
     * Copies port lists and validates operation arity; graph-wide closure is checked by {@link Graph}.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="logicalGraph"}
     *
     * @param id non-null node index
     * @param operation non-null operation description
     * @param inputs ordered operands, copied defensively
     * @param outputs nonempty distinct result definitions, copied defensively
     * @throws IllegalArgumentException if output definitions or structural arity are invalid
     * @throws NullPointerException if a required argument or list element is null
     */
    public GraphNode {
        Objects.requireNonNull(id, "id");
        Objects.requireNonNull(operation, "operation");
        inputs = List.copyOf(inputs);
        outputs = List.copyOf(outputs);
        if (outputs.isEmpty() || outputs.size() > 1 && new HashSet<>(outputs).size() != outputs.size())
            throw new IllegalArgumentException("node outputs must be nonempty and distinct");
        operation.validateArity(inputs.size(), outputs.size());
    }
}
