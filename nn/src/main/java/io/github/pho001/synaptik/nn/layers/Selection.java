package io.github.pho001.synaptik.nn.layers;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.NodeId;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.internal.UnaryStep;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.UUID;

/**
 * TopK selection with both values and indices as model outputs.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="topK"}
 */
public final class Selection {
    private Selection() {}

    /**
     * Selects largest values in sorted order, preserving BOTH values and original INT64 indices.
     * Both output shapes replace the selected extent with k. Only the floating values output carries gradients.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="topK"}
     * @param name layer inspection name
     * @param input complete numeric data descriptor
     * @param k selected count, from zero through the selected extent
     * @param axis selected axis, negative from the end
     * @param policy model precision/autocast policy
     * @return two-output model, ordered [values, indices], not a unary values-only adapter
     */
    public static Model topK(String name, TensorDescriptor input, long k, int axis, PrecisionPolicy policy) {
        StateEntry.validateName(name);
        var data = Tensor.input(input);
        var scope = switch (policy) {
            case MIXED_FLOAT16, MIXED_BFLOAT16 -> Autocast.to(policy.computeType());
            default -> Autocast.disabled();
        };
        var outputs = scope.call(() -> {
            var top = data.topK(k, axis);
            return List.of(top.values(), top.indices());
        });
        var captured = GraphCapture.capture(CaptureRequest.forward(outputs).withInputs(List.of(data)));
        var inputTypes = List.of(input);
        var outputTypes = outputs.stream().map(Tensor::descriptor).toList();
        var graph = captured.graph();
        var values = new ArrayList<>(graph.values());
        var nodes = new ArrayList<>(graph.nodes());
        // Each result describes the same data inlet, even when its native recipe reads order keys or indices.
        var valuesInlet = inlet(graph.inputs().getFirst(), input, values, nodes);
        var indicesInlet = inlet(graph.inputs().getFirst(), input, values, nodes);
        var children = List.of(
                port(name, "values", 0, axis, inputTypes, outputTypes.getFirst(), valuesInlet, captured.forwardOutputs().getFirst()),
                port(name, "indices", 1, axis, inputTypes, outputTypes.getLast(), indicesInlet, captured.forwardOutputs().getLast()));
        captured = new CapturedGraph(new Graph(values, nodes, graph.inputs(), graph.outputs()), captured.forwardOutputs(), List.of());
        var structure = new ModelStructure(new LayerInfo(name, "topK", inputTypes, outputTypes, List.of()), children,
                UnaryStep.topKAttributes(k, axis), Optional.of(UUID.randomUUID()), List.of(), Optional.empty());
        var schema = new StateSchema(List.of());
        var source = new Model.Source(new StatefulGraph(captured, schema, List.of(), 2), structure, policy,
                List.of(new Model.DataInput("input", 0, Model.InputPolicy.EXACT)), List.of("values", "indices"),
                OptionalInt.empty(), Map.of());
        return Model.fromSource(source, StateSnapshot.of(schema, Map.of()));
    }

    private static ValueId inlet(ValueId operand, TensorDescriptor input, List<GraphValue> values, List<GraphNode> nodes) {
        var inlet = new ValueId(values.size());
        values.add(new GraphValue(inlet, input));
        nodes.add(new GraphNode(new NodeId(nodes.size()), new GraphOperation.Alias(), List.of(operand), List.of(inlet)));
        return inlet;
    }

    private static ModelStructure port(String name, String role, int index, int axis, List<TensorDescriptor> inputs,
                                       TensorDescriptor result, ValueId inlet, ValueId value) {
        var layer = new LayerInfo(name + "/" + role, "TopKOutput", inputs, List.of(result), List.of());
        var data = new ModelStructure(new LayerInfo(layer.name() + "/input/0", "ScopeInput", inputs, inputs, List.of()),
                List.of(), Map.of(), Optional.of(UUID.randomUUID()), List.of(),
                Optional.of(new ModelStructure.Anchor(List.of(), inlet)));
        return new ModelStructure(layer, List.of(data), Map.of("outputRole", role, "outputIndex", Integer.toString(index),
                "axis", Integer.toString(axis)),
                Optional.of(UUID.randomUUID()), List.of(), Optional.of(new ModelStructure.Anchor(List.of(), value)));
    }
}
