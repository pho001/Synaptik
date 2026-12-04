package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.RecurrentDirection;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.ops.RecurrentOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.Set;

import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.axis;
import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.integer;
import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.integers;
import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.scalar;
import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.unique;
import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.valueInfo;

final class OnnxNativeRecurrentExport {
    private OnnxNativeRecurrentExport() {}

    static NodeProto.Builder convert(Operation operation, GraphNode node, Graph graph, Set<String> taken,
                                     GraphProto.Builder output, NodeProto.Builder proto, int opset) {
        return switch (operation) {
            case StructuredOperation.Rnn(var direction) -> recurrent(node, graph, taken, output, proto, "RNN", direction, opset);
            case StructuredOperation.Gru(var direction) -> recurrent(node, graph, taken, output, proto, "GRU", direction, opset);
            case StructuredOperation.Lstm(var direction) -> recurrent(node, graph, taken, output, proto, "LSTM", direction, opset);
            default -> null;
        };
    }

    private static NodeProto.Builder recurrent(GraphNode node, Graph graph, Set<String> taken, GraphProto.Builder output,
                                                NodeProto.Builder proto, String kind, RecurrentDirection direction, int opset) {
        var emit = new Emitter(node, taken, output);
        var descriptor = graph.value(node.outputs().getFirst()).descriptor();
        var storage = descriptor.dataType();
        var work = storage == DataType.FLOAT64 ? storage : DataType.FLOAT32;
        long[] shape = descriptor.shape().toLongArray();
        long time = shape[0], batch = shape[1], hidden = shape[2];
        boolean lstm = kind.equals("LSTM"), reverse = direction == RecurrentDirection.REVERSE;
        String initialH = proto.getInput(2), initialC = lstm ? proto.getInput(3) : null;

        String zeroIndex = emit.constant("zero_index", ScalarValue.int64(0));
        String limit = emit.constant("time", ScalarValue.int64(time));
        String lengths = proto.getInput(1);
        // An out-of-range Gather rejects invalid lengths before any INT64 to INT32 narrowing.
        String invalid = emit.op("Or", emit.op("Less", lengths, zeroIndex), emit.op("Greater", lengths, limit));
        lengths = emit.op("Add", lengths, emit.emit(node("Gather", emit.vector(0), emit.cast(invalid, DataType.INT64))));
        String column = emit.unsqueeze(lengths, 1);
        String nonempty = emit.op("Greater", column, zeroIndex);
        String zero = emit.constant("zero", ScalarValue.zero(storage));
        String positions = emit.op("Range", zeroIndex, limit, emit.constant("one_index", ScalarValue.int64(1)));
        String active = emit.op("Less", emit.unsqueeze(positions, 1, 2), column);

        boolean empty = time == 0 || batch == 0;
        boolean gru = kind.equals("GRU");
        String sequence, lastH, lastC = null;
        if (empty) {
            // Empty tensors need no recurrence; the masks still keep length validation on every result path.
            sequence = emit.op("Expand", zero, emit.vector(shape));
            lastH = zero;
            if (lstm) lastC = zero;
        } else {
            String x = emit.cast(proto.getInput(0), storage, work);
            String h = emit.cast(initialH, storage, work);
            int weights = lstm ? 4 : 3;
            String w = emit.cast(proto.getInput(weights), storage, work);
            String r = emit.cast(proto.getInput(weights + 1), storage, work);
            String bias = proto.getInputCount() > weights + 2 ? emit.cast(proto.getInput(weights + 2), storage, work) : null;
            if (gru) {
                String projected = emit.matmul(x, w);
                if (bias != null) projected = emit.op("Add", projected, bias);
                var scan = gru(emit, work, batch, hidden, h, projected, active, r, reverse, opset);
                lastH = scan.getOutput(0);
                sequence = reverse ? emit.reverseTime(scan.getOutput(1)) : scan.getOutput(1);
            } else {
                if (lstm) {
                    w = emit.lstmOrder(w);
                    r = emit.lstmOrder(r);
                    if (bias != null) bias = emit.lstmOrder(bias);
                }
                // Native bias is Wb. Supply a zero Rb rather than distributing the bias across projections.
                String onnxBias = bias == null ? "" : emit.unsqueeze(emit.concat(0, bias, emit.op("Expand",
                        emit.constant("zero_recurrent_bias", ScalarValue.zero(work)), emit.vector((lstm ? 4 : 1) * hidden))), 0);
                var recurrent = node(kind, x, emit.unsqueeze(w, 0), emit.unsqueeze(r, 0), onnxBias,
                                emit.cast(lengths, DataType.INT32), emit.unsqueeze(h, 0))
                        .addAttribute(integer("hidden_size", hidden))
                        .addOutput(emit.temp("sequence")).addOutput(emit.temp("hidden"));
                if (reverse) recurrent.addAttribute(AttributeProto.newBuilder().setName("direction")
                        .setType(AttributeType.STRING).setS(ByteString.copyFromUtf8("reverse")));
                if (lstm) recurrent.addInput(emit.unsqueeze(emit.cast(initialC, storage, work), 0))
                        .addOutput(emit.temp("cell"));
                output.addNode(recurrent);
                sequence = emit.squeeze(recurrent.getOutput(0), 1);
                lastH = emit.squeeze(recurrent.getOutput(1), 0);
                if (lstm) lastC = emit.squeeze(recurrent.getOutput(2), 0);
            }
            sequence = emit.cast(sequence, work, storage);
            lastH = emit.cast(lastH, work, storage);
            if (lstm) lastC = emit.cast(lastC, work, storage);
        }

        var sequenceResult = gru && !empty ? node("Identity", sequence) : node("Where", active, sequence, zero);
        output.addNode(sequenceResult.addOutput(proto.getOutput(0)));
        // ONNX empty prefixes yield zero terminal values; the native operation preserves initial state.
        // Select after narrowing so untouched half-precision rows do not pass through a work-type conversion.
        var hiddenResult = node("Where", nonempty, lastH, initialH).addOutput(proto.getOutput(1));
        if (!lstm) return hiddenResult;
        output.addNode(hiddenResult);
        return node("Where", nonempty, lastC, initialC).addOutput(proto.getOutput(2));
    }

    private static NodeProto.Builder gru(Emitter outer, DataType type, long batch, long hidden, String initial,
                                         String projected, String active, String r, boolean reverse, int opset) {
        var body = GraphProto.newBuilder().setName(outer.temp("body"));
        var emit = new Emitter(outer.source(), outer.taken(), body);
        String h = emit.input("previous_hidden", type, Shape.of(batch, hidden));
        String xp = emit.input("projected_input", type, Shape.of(batch, 3 * hidden));
        String mask = emit.input("active_row", DataType.BOOL, Shape.of(batch, 1));
        var previous = Tensor.input(type, Shape.of(batch, hidden));
        var inputProjection = Tensor.input(type, Shape.of(batch, 3 * hidden));
        var weights = Tensor.input(type, Shape.of(3 * hidden, hidden));
        var valid = Tensor.input(DataType.BOOL, Shape.of(batch, 1));
        var values = RecurrentOps.gruStep(previous, inputProjection, weights, valid);
        var results = OnnxExport.compositionValues(values, List.of(previous, inputProjection, weights, valid),
                List.of(h, xp, r, mask), outer.taken(), body, opset);
        for (int i = 0; i < values.size(); i++) body.addOutput(valueInfo(results.get(i), values.get(i).descriptor()));
        // Slice both sequences backwards and undo the traversal order on the history.
        // Retain axis-0 forward Scan so evaluators need no directional Scan extensions.
        if (reverse) {
            projected = outer.reverseTime(projected);
            active = outer.reverseTime(active);
        }
        var scan = node("Scan", initial, projected, active).addAttribute(integer("num_scan_inputs", 2))
                .addAttribute(AttributeProto.newBuilder().setName("body").setType(AttributeType.GRAPH).setG(body))
                .addOutput(outer.temp("hidden")).addOutput(outer.temp("sequence"));
        outer.graph().addNode(scan);
        return scan;
    }

    private static NodeProto.Builder node(String op, String... inputs) {
        return NodeProto.newBuilder().setOpType(op).addAllInput(List.of(inputs));
    }

    private record Emitter(GraphNode source, Set<String> taken, GraphProto.Builder graph) {
        String temp(String label) { return unique(taken, "recurrent_" + label + "_" + source.id().value()); }
        String vector(long... values) { return integers(graph, taken, source, values); }
        String constant(String label, ScalarValue value) {
            return scalar(graph, taken, "recurrent_" + label + "_" + source.id().value(), value);
        }

        String input(String label, DataType type, Shape shape) {
            String name = temp(label);
            graph.addInput(valueInfo(name, new TensorDescriptor(type, shape)));
            return name;
        }

        String emit(NodeProto.Builder builder) {
            String name = temp(builder.getOpType());
            graph.addNode(builder.addOutput(name));
            return name;
        }

        String op(String kind, String... inputs) { return emit(node(kind, inputs)); }
        String cast(String value, DataType target) {
            return emit(node("Cast", value).addAttribute(integer("to", OnnxTensor.of(target).number)));
        }
        String cast(String value, DataType from, DataType to) { return from == to ? value : cast(value, to); }
        String unsqueeze(String value, long... axes) { return op("Unsqueeze", value, vector(axes)); }
        String squeeze(String value, long selected) { return op("Squeeze", value, vector(selected)); }
        String transpose(String value) { return emit(node("Transpose", value)); } // Matrix axes are reversed by default.
        String matmul(String value, String weight) { return op("MatMul", value, transpose(weight)); }
        String concat(int selected, String... values) { return emit(node("Concat", values).addAttribute(axis(selected))); }
        String reverseTime(String value) {
            return op("Slice", value, vector(Long.MAX_VALUE), vector(Long.MIN_VALUE), vector(0), vector(-1));
        }

        List<String> split(String value, int selected, int count) {
            var split = node("Split", value).addAttribute(axis(selected)).addAttribute(integer("num_outputs", count));
            for (int i = 0; i < count; i++) split.addOutput(temp("gate"));
            graph.addNode(split);
            return split.getOutputList();
        }

        String lstmOrder(String value) {
            var gates = split(value, 0, 4);
            return concat(0, gates.get(0), gates.get(3), gates.get(1), gates.get(2)); // ifgo -> iofc
        }
    }
}
