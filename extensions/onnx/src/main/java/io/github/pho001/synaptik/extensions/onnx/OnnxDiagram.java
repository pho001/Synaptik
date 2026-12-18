package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * A display snapshot of an ONNX graph, group, operation, or initializer.
 * Display port indices refer to {@code inputs} and {@code outputs}; omitted operands and hidden initializers
 * do not occupy display ports. Edits are applied to the {@link OnnxDocument}, not to this snapshot.
 *
 * @param name display name, unique within the graph
 * @param kind graph, group, initializer, or ONNX operator label
 * @param inputs displayed input descriptors in port order
 * @param outputs displayed output descriptors in port order
 * @param children ordered blocks inside the graph or group
 * @param attributes wire references, source names, and original ONNX node and operand indices
 */
public record OnnxDiagram(String name, String kind, List<TensorDescriptor> inputs, List<TensorDescriptor> outputs,
                          List<OnnxDiagram> children, Map<String, String> attributes) {
    /** Snapshots the ports, children, and attributes. */
    public OnnxDiagram {
        Objects.requireNonNull(name);
        Objects.requireNonNull(kind);
        inputs = List.copyOf(inputs);
        outputs = List.copyOf(outputs);
        children = List.copyOf(children);
        attributes = Map.copyOf(attributes);
    }
}
