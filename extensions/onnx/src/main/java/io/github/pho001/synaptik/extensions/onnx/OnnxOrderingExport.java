package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.ArgExtremaTiePolicy;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.ReductionOperation;
import io.github.pho001.synaptik.tensor.ops.ReductionOps;
import java.util.List;
import java.util.Set;

import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.axis;
import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.integer;
import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.integers;
import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.unique;

final class OnnxOrderingExport {
    private OnnxOrderingExport() {}

    static NodeProto.Builder convert(Operation operation, GraphNode node, Graph graph, Set<String> taken,
                                     GraphProto.Builder output, NodeProto.Builder proto, int opset) {
        return switch (operation) {
            case ReductionOperation.ArgMin(var axis, var keep, var tie) ->
                    ordering(node, graph, taken, output, proto, opset).extremum(false, axis, keep, tie);
            case ReductionOperation.ArgMax(var axis, var keep, var tie) ->
                    ordering(node, graph, taken, output, proto, opset).extremum(true, axis, keep, tie);
            case ReductionOperation.TopK(var axis, var k, var largest, var sorted) ->
                    ordering(node, graph, taken, output, proto, opset).fixedTopK(axis, k, largest, sorted);
            case Operation.TopKFromK(var ignored, var axis, var largest, var sorted) ->
                    ordering(node, graph, taken, output, proto, opset).topK(axis, proto.getInput(1), largest, sorted);
            case ReductionOperation.Sort(var axis, var descending) ->
                    ordering(node, graph, taken, output, proto, opset).sort(axis, descending, false);
            case ReductionOperation.Argsort(var axis, var descending) ->
                    ordering(node, graph, taken, output, proto, opset).sort(axis, descending, true);
            default -> null;
        };
    }

    private static Ordering ordering(GraphNode node, Graph graph, Set<String> taken, GraphProto.Builder output,
                                     NodeProto.Builder proto, int opset) {
        return new Ordering(node, graph.value(node.inputs().getFirst()).descriptor(), taken, output, proto, opset);
    }

    private record Ordering(GraphNode node, TensorDescriptor input, Set<String> taken,
                            GraphProto.Builder output, NodeProto.Builder proto, int opset) {
        NodeProto.Builder extremum(boolean largest, int axisIndex, boolean keep, ArgExtremaTiePolicy tie) {
            return proto.setOpType(largest ? "ArgMax" : "ArgMin").setInput(0, keys(largest))
                    .addAttribute(axis(input.shape().normalizeAxis(axisIndex)))
                    .addAttribute(integer("keepdims", keep ? 1 : 0))
                    .addAttribute(integer("select_last_index", tie == ArgExtremaTiePolicy.LAST_INDEX ? 1 : 0));
        }

        NodeProto.Builder fixedTopK(int axisIndex, long k, boolean largest, boolean sorted) {
            return k == 0 ? empty(input.shape().normalizeAxis(axisIndex)) : topK(axisIndex, vector(k), largest, sorted);
        }

        NodeProto.Builder topK(int axisIndex, String k, boolean largest, boolean sorted) {
            int selected = input.shape().normalizeAxis(axisIndex);
            String key = keys(true);
            String values = proto.getOutput(0), indices = proto.getOutput(1);
            if (sorted && input.dataType().isIntegral()) return selection(key, k, selected, largest, values, indices);
            String selectedIndices = sorted ? indices : temp("selected_indices");
            emit(selection(key, k, selected, largest, temp("selected_keys"), selectedIndices));
            if (!sorted) {
                // Sorted selection fixes boundary ties; sorting those unique indices gives source order.
                emit(selection(selectedIndices, k, selected, false, indices, temp("positions")));
            }
            return gather(data(), indices, selected, values);
        }

        NodeProto.Builder sort(int axisIndex, boolean descending, boolean indicesOnly) {
            var formal = Tensor.input(input);
            var sorted = ReductionOps.sortComposition(formal, axisIndex, descending);
            var results = indicesOnly ? List.of(sorted.indices()) : List.of(sorted.values(), sorted.indices());
            var names = OnnxExport.compositionValues(results, List.of(formal), List.of(data()), taken, output, opset);
            String indices = proto.getOutput(indicesOnly ? 0 : 1);
            if (!indicesOnly)
                output.addNode(NodeProto.newBuilder().setOpType("Identity").addInput(names.getFirst()).addOutput(proto.getOutput(0)));
            return proto.clearInput().clearOutput().setOpType("Identity").addInput(names.getLast())
                    .addOutput(indices);
        }

        private NodeProto.Builder empty(int selected) {
            String values = proto.getOutput(0);
            emit(slice(data(), selected, vector(0), values));
            return cast(values, DataType.INT64, proto.getOutput(1));
        }

        private String keys(boolean nanHigh) {
            if (input.dataType().isIntegral()) return data();
            var formal = Tensor.input(input);
            return OnnxExport.compositionValue(ReductionOps.orderedKey(formal, false, nanHigh),
                    List.of(formal), List.of(data()), taken, output, opset);
        }

        private NodeProto.Builder slice(String data, int selected, String length, String result) {
            return NodeProto.newBuilder().setOpType("Slice").addInput(data).addInput(vector(0)).addInput(length)
                    .addInput(vector(selected)).addOutput(result);
        }

        private String data() { return proto.getInput(0); }
        private String vector(long... values) { return integers(output, taken, node, values); }
        private String temp(String name) { return unique(taken, label(name)); }
        private String label(String name) { return "order_" + name + "_" + node.id().value(); }
        private String emit(NodeProto.Builder emitted) {
            output.addNode(emitted);
            return emitted.getOutput(0);
        }
    }

    private static NodeProto.Builder selection(String data, String k, int selected, boolean largest,
                                                String values, String indices) {
        return NodeProto.newBuilder().setOpType("TopK").addInput(data).addInput(k).addAttribute(axis(selected))
                .addAttribute(integer("largest", largest ? 1 : 0)).addAttribute(integer("sorted", 1))
                .addOutput(values).addOutput(indices);
    }

    private static NodeProto.Builder gather(String data, String indices, int selected, String result) {
        return NodeProto.newBuilder().setOpType("GatherElements").addInput(data).addInput(indices)
                .addAttribute(axis(selected)).addOutput(result);
    }

    private static NodeProto.Builder cast(String source, DataType target, String result) {
        return NodeProto.newBuilder().setOpType("Cast").addInput(source).addOutput(result)
                .addAttribute(integer("to", OnnxTensor.of(target).number));
    }

}
