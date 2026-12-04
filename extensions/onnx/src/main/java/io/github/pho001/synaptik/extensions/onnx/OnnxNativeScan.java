package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.Scan;
import io.github.pho001.synaptik.artifact.StructuredOps;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.RuntimeControlOps;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

/** Adapts both the legacy batched and modern unbatched ONNX signatures to one native scan. */
final class OnnxNativeScan {
    private OnnxNativeScan() {}

    static Scan read(NodeProto node, long opset, Map<String, AttributeProto> attrs, Block body,
                     Map<String, ValueType> types, Map<String, ValueType> annotations) {
        require(opset >= 8, "Scan requires opset 8 or newer");
        boolean batched = opset == 8;
        var scanCount = attrs.remove("num_scan_inputs");
        require(scanCount != null && scanCount.getType() == AttributeType.INT && scanCount.hasI(),
                "Scan needs an INT num_scan_inputs attribute");
        require(node.getInputCount() >= (batched ? 2 : 1), "Scan is missing its input slots");
        var inputs = node.getInputList().subList(batched ? 1 : 0, node.getInputCount());
        long count = scanCount.getI();
        require(count >= 1 && count <= inputs.size() && inputs.stream().noneMatch(String::isEmpty),
                "Scan requires named state/stream inputs and a positive num_scan_inputs");
        int streams = (int) count;
        int states = inputs.size() - streams;
        int emissions = node.getOutputCount() - states;
        require(emissions >= 0 && node.getOutputCount() != 0 && node.getOutputList().stream().noneMatch(String::isEmpty)
                        && body.inputs().size() == inputs.size() && body.outputs().size() == node.getOutputCount(),
                "Scan body signature differs from the node");
        var inAxes = batched ? Collections.nCopies(streams, 1) : axes(attrs, "scan_input_axes", streams);
        var outAxes = batched ? Collections.nCopies(emissions, 1) : axes(attrs, "scan_output_axes", emissions);
        var reverseIn = directions(attrs, batched ? "directions" : "scan_input_directions", streams);
        var reverseOut = batched ? Collections.nCopies(emissions, false) : directions(attrs, "scan_output_directions", emissions);
        require(attrs.isEmpty(), "Unsupported Scan attributes: " + attrs.keySet());

        var lengths = batched && !node.getInput(0).isEmpty()
                ? Optional.of(new Port(node.getInput(0), types.get(node.getInput(0)))) : Optional.<Port>empty();
        var scan = StructuredOps.scan(lengths, batched, inputs.stream().map(name -> new Port(name, types.get(name))).toList(),
                inAxes, reverseIn, outAxes, reverseOut, body, node.getOutputList());
        var outputs = new ArrayList<Port>(node.getOutputCount());
        for (var port : scan.outputs()) {
            var declared = annotations.get(port.name());
            require(declared == null || declared.accepts(port.type()), "Scan output annotation differs for " + port.name());
            outputs.add(declared == null ? port : new Port(port.name(), declared));
        }
        return new Scan(scan.lengths(), batched, inputs, inAxes, reverseIn, outAxes, reverseOut, body, outputs);
    }

    static List<Integer> axes(Map<String, AttributeProto> attrs, String name, int count) {
        var values = vector(attrs, name, count);
        return values == null ? Collections.nCopies(count, 0) : values.stream().map(Math::toIntExact).toList();
    }

    static List<Boolean> directions(Map<String, AttributeProto> attrs, String name, int count) {
        var values = vector(attrs, name, count);
        if (values == null) return Collections.nCopies(count, false);
        require(values.stream().allMatch(it -> it == 0 || it == 1), "Scan " + name + " must contain only 0 or 1");
        return values.stream().map(it -> it == 1).toList();
    }

    private static List<Long> vector(Map<String, AttributeProto> attrs, String name, int count) {
        var attr = attrs.remove(name);
        if (attr == null) return null;
        require(attr.getType() == AttributeType.INTS && attr.getIntsCount() == count,
                "Scan " + name + " requires " + count + " integers");
        return attr.getIntsList();
    }

    static NodeProto.Builder modern(List<String> inputs, List<String> outputs, GraphProto body, int streams,
                                    List<Integer> inAxes, List<Boolean> reverseIn, List<Integer> outAxes, List<Boolean> reverseOut) {
        var node = NodeProto.newBuilder().setOpType("Scan").addAllInput(inputs).addAllOutput(outputs)
                .addAttribute(OnnxExport.integer("num_scan_inputs", streams))
                .addAttribute(AttributeProto.newBuilder().setName("body").setType(AttributeType.GRAPH).setG(body));
        if (inAxes.stream().anyMatch(axis -> axis != 0)) node.addAttribute(vector("scan_input_axes", inAxes.stream().map(Integer::longValue).toList()));
        if (outAxes.stream().anyMatch(axis -> axis != 0)) node.addAttribute(vector("scan_output_axes", outAxes.stream().map(Integer::longValue).toList()));
        if (reverseIn.contains(true)) node.addAttribute(vector("scan_input_directions", reverseIn.stream().map(reverse -> reverse ? 1L : 0L).toList()));
        if (reverseOut.contains(true)) node.addAttribute(vector("scan_output_directions", reverseOut.stream().map(reverse -> reverse ? 1L : 0L).toList()));
        return node;
    }

    static String lengthWitness(GraphProto.Builder graph, Set<String> taken, int opset, TensorDescriptor lengthType,
                                String lengths, String scalarTime) {
        var prefixes = Tensor.input(lengthType);
        var time = Tensor.input(DataType.INT64, Shape.scalar());
        return OnnxExport.compositionValue(RuntimeControlOps.scanLengthWitness(prefixes, time),
                List.of(prefixes, time), List.of(lengths, scalarTime), taken, graph, opset);
    }

    static String scalarExtent(GraphProto.Builder graph, Set<String> taken, String stream, int axis) {
        String shape = OnnxExport.unique(taken, "scan_time_shape");
        graph.addNode(NodeProto.newBuilder().setOpType("Shape").addInput(stream).addOutput(shape)
                .addAttribute(OnnxExport.integer("start", axis)).addAttribute(OnnxExport.integer("end", axis + 1)));
        String time = OnnxExport.unique(taken, "scan_time");
        String zero = OnnxExport.scalar(graph, taken, "scan_time_index", ScalarValue.int64(0));
        graph.addNode(NodeProto.newBuilder().setOpType("Gather").addInput(shape).addInput(zero).addOutput(time));
        return time;
    }

    private static AttributeProto.Builder vector(String name, List<Long> values) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.INTS).addAllInts(values);
    }
}
