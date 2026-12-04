package io.github.pho001.synaptik.graph.ir;

import java.util.BitSet;
import java.util.List;

/** Data dependencies of selected values in one lexical graph. Not an effect or omission proof. */
public final class GraphDependencies {
    private final BitSet values;
    private final BitSet nodes;

    private GraphDependencies(BitSet values, BitSet nodes) {
        this.values = values;
        this.nodes = nodes;
    }

    /**
     * Traces roots to their producers and operands in one reverse topological pass.
     * A retained node needs all of its operands; this does not rewrite multi-result nodes or enter child regions.
     *
     * @param graph the lexical graph supplying the ID namespace
     * @param roots required values in that namespace, with aliases allowed
     * @return dependency queries for that graph
     */
    public static GraphDependencies from(Graph graph, List<ValueId> roots) {
        var values = new BitSet(graph.values().size());
        var nodes = new BitSet(graph.nodes().size());
        for (var id : roots) values.set(graph.value(id).id().value());
        for (var node : graph.nodes().reversed()) {
            for (var output : node.outputs()) {
                if (!values.get(output.value())) continue;
                nodes.set(node.id().value());
                for (var input : node.inputs()) values.set(input.value());
                break;
            }
        }
        return new GraphDependencies(values, nodes);
    }

    /** {@return whether the local value is a root or a needed operand} */
    public boolean uses(ValueId id) { return values.get(id.value()); }

    /** {@return whether the local node produces a needed value} */
    public boolean includes(NodeId id) { return nodes.get(id.value()); }
}
