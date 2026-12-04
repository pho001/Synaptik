package io.github.pho001.synaptik.graph.capture;

import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.tensor.TensorDescriptor;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Objects;

/**
 * Tensor-free graph and ordered publication roles; no storage, executable or optimizer
 * state is retained. Physical graph outputs are the ordered distinct union of forward
 * outputs followed by gradient values, so logical gradient roles can alias publications.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="logicalGraph"}
 *
 * @param graph closed computational graph
 * @param forwardOutputs distinct ordered graph-local forward publications
 * @param gradients derivative roles in contiguous request/target order
 */
public record CapturedGraph(Graph graph, List<ValueId> forwardOutputs,
                            List<GradientPublication> gradients) {
    /**
     * Copies publication lists and validates role order, descriptors and physical boundary.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="logicalGraph"}
     *
     * @param graph non-null closed graph
     * @param forwardOutputs distinct local forward values
     * @param gradients contiguous derivative request/target slots
     * @throws IllegalArgumentException if roles, descriptors, indices or graph outputs disagree
     * @throws NullPointerException if required metadata or list elements are null
     */
    public CapturedGraph {
        Objects.requireNonNull(graph, "graph");
        forwardOutputs = List.copyOf(forwardOutputs);
        gradients = List.copyOf(gradients);
        var boundary = new ArrayList<ValueId>(forwardOutputs.size() + gradients.size());
        var seen = new HashSet<ValueId>();
        for (ValueId value : forwardOutputs) {
            descriptor(graph, value);
            if (!seen.add(value)) throw new IllegalArgumentException("duplicate forward publication value");
            boundary.add(value);
        }
        int request = 0;
        int target = 0;
        for (GradientPublication publication : gradients) {
            if (publication.requestIndex() == request + 1 && target != 0) {
                request++;
                target = 0;
            }
            if (publication.requestIndex() != request || publication.targetIndex() != target++) {
                throw new IllegalArgumentException("gradient publication slots must follow request/target order");
            }
            if (!descriptor(graph, publication.value()).equals(publication.targetDescriptor())) {
                throw new IllegalArgumentException("gradient publication descriptor differs from target");
            }
            if (publication.primal().isPresent()
                    && !descriptor(graph, publication.primal().orElseThrow()).equals(publication.targetDescriptor())) {
                throw new IllegalArgumentException("primal publication descriptor differs from target");
            }
            if (seen.add(publication.value())) boundary.add(publication.value());
        }
        if (!graph.outputs().equals(boundary)) {
            throw new IllegalArgumentException("graph output boundary differs from publication roles");
        }
    }

    private static TensorDescriptor descriptor(Graph graph, ValueId value) {
        if (value.value() >= graph.values().size()) {
            throw new IllegalArgumentException("publication value is outside its graph");
        }
        return graph.value(value).descriptor();
    }
}
