package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.NeuralOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.ops.AttentionOps;
import io.github.pho001.synaptik.tensor.ops.LossOps;
import io.github.pho001.synaptik.tensor.ops.NormalizationOps;
import java.util.List;
import java.util.Set;

/** Standard serialization of native dense attention, normalized values and named losses. */
final class OnnxNativeNeuralExport {
    private OnnxNativeNeuralExport() {}

    static int minimumOpset(Operation operation, GraphNode node, Graph graph) {
        return switch (operation) {
            case NeuralOperation.MeanSquaredError _, NeuralOperation.DenseCategoricalCrossEntropyWithLogits _,
                 NeuralOperation.IndexCategoricalCrossEntropyWithLogits _, NeuralOperation.ScaledDotProductAttention _ -> 17;
            case NeuralOperation.LayerNorm _, NeuralOperation.AffineLayerNorm _, NeuralOperation.RmsNorm _,
                 NeuralOperation.AffineRmsNorm _, NeuralOperation.BatchNormInference _, NeuralOperation.BatchNormTraining _ -> 17;
            default -> 0;
        };
    }

    static NodeProto.Builder convert(Operation operation, GraphNode node, Graph graph, Set<String> taken,
                                     GraphProto.Builder out, NodeProto.Builder proto, int opset) {
        if (minimumOpset(operation, node, graph) == 0) return null;
        if (operation instanceof NeuralOperation.BatchNormInference norm && directBatch(norm, node, graph)) {
            return proto.setOpType("BatchNormalization").addAttribute(AttributeProto.newBuilder()
                    .setName("epsilon").setType(AttributeProto.AttributeType.FLOAT).setF((float) epsilon(norm.epsilon())));
        }
        var formals = node.inputs().stream().map(id -> Tensor.input(graph.value(id).descriptor())).toList();
        List<Tensor> values;
        if (operation instanceof NeuralOperation.ScaledDotProductAttention attention) {
            var result = AttentionOps.composition(formals, attention.parameters());
            values = attention.includeWeights() ? List.of(result.output(), result.weights()) : List.of(result.output());
        } else if (operation instanceof NeuralOperation.MeanSquaredError
                || operation instanceof NeuralOperation.DenseCategoricalCrossEntropyWithLogits
                || operation instanceof NeuralOperation.IndexCategoricalCrossEntropyWithLogits) {
            values = List.of(LossOps.composition((NeuralOperation) operation, formals.getFirst(), formals.getLast()));
        } else values = NormalizationOps.composition((NeuralOperation) operation, formals);
        var wire = OnnxExport.compositionValues(values, formals, proto.getInputList(), taken, out, opset);
        for (int i = 1; i < wire.size(); i++) {
            out.addNode(OnnxExport.alias(wire.get(i), proto.getOutput(i), graph.value(node.outputs().get(i)).descriptor()));
        }
        var output = proto.getOutput(0);
        return proto.clearInput().clearOutput().setOpType("Identity").addInput(wire.getFirst()).addOutput(output);
    }

    private static boolean directBatch(NeuralOperation.BatchNormInference norm, GraphNode node, Graph graph) {
        var input = graph.value(node.inputs().getFirst()).descriptor();
        var type = input.dataType();
        if (input.shape().normalizeAxis(norm.channelAxis()) != 1 || type != DataType.FLOAT32 && type != DataType.FLOAT64) return false;
        double value = epsilon(norm.epsilon());
        if ((double) (float) value != value || input.shape().dimension(1).isDynamic()) return false;
        for (int i = 1; i < node.inputs().size(); i++) {
            var parameter = graph.value(node.inputs().get(i)).descriptor();
            if (parameter.dataType() != type || !parameter.shape().dimension(0).equals(input.shape().dimension(1))) return false;
        }
        return true;
    }

    private static double epsilon(ScalarValue value) {
        return value.dataType() == DataType.FLOAT64 ? value.float64Value() : value.float32Value();
    }
}
