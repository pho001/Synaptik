package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.NodeId;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.UUID;

/** Adds logical block boundaries to the completed public graph. The inference graph has no aliases. */
final class OnnxAuthoring {
    private final Graph graph;
    private final AuthoredPorts ports;
    private final List<GraphValue> values;
    private final List<GraphNode> nodes = new ArrayList<>();
    private final List<ModelStructure> uses = new ArrayList<>();
    private final Map<ValueId, String> state = new HashMap<>();
    private final Map<String, Model.StateSlot> slots = new LinkedHashMap<>();
    private final BitSet emitted = new BitSet();

    private OnnxAuthoring(StatefulGraph inference) {
        graph = inference.graph().graph();
        ports = new AuthoredPorts(graph);
        values = new ArrayList<>(graph.values());
        for (int i = 0; i < inference.bindings().size(); i++) {
            var input = graph.inputs().get(inference.bindings().get(i).inputIndex());
            state.put(input, inference.schema().entries().get(i).name());
        }
    }

    static boolean supports(GraphProto graph) {
        return graph.getInputCount() > 0 && graph.getNodeCount() > 0 && graph.getNodeList().stream().allMatch(node ->
                (node.getDomain().isEmpty() || node.getDomain().equals("ai.onnx"))
                        && (node.getOpType().equals("Gemm") || node.getOpType().equals("Relu")));
    }

    static ModelArtifact finish(ModelArtifact imported, List<NodeProto> instructions, Map<String, Tensor> tensors,
                                Map<Tensor, ValueId> captured, Map<NodeProto, OnnxImport.NativeInvocation> plans) {
        var program = imported.program();
        if (program.inputNames().isEmpty()) return imported;
        var author = new OnnxAuthoring(program.inference());
        for (var node : instructions) {
            var inputs = node.getInputList().stream().filter(name -> !name.isEmpty())
                    .map(name -> captured.get(tensors.get(name))).toList();
            var output = captured.get(tensors.get(node.getOutput(0)));
            if (output == null || inputs.stream().anyMatch(Objects::isNull)
                    || author.descriptor(output).dataType() != DataType.FLOAT32) return imported;
            String name = node.getName().isBlank() ? node.getOpType() + "/" + author.uses.size() : node.getName();
            if (author.state.containsKey(inputs.getFirst())) return imported;
            if (node.getOpType().equals("Gemm")) {
                if (!inputs.subList(1, inputs.size()).stream().allMatch(author.state::containsKey)) return imported;
                author.gemm(name, inputs, output, (OnnxImport.GemmPlan) plans.get(node).operation());
            } else {
                var layer = new LayerInfo(name, "ReLU", List.of(author.descriptor(inputs.getFirst())),
                        List.of(author.descriptor(output)), List.of());
                author.copy(output, Map.of());
                author.uses.add(use(layer, List.of(), Map.of("activationPrecision", PrecisionPolicy.FLOAT32.name()),
                        UUID.randomUUID(), List.of(), output));
            }
        }
        if (author.slots.size() != author.state.size()) return imported;
        var source = author.source(program.inference(), program.inputNames(), program.outputNames());
        var authored = Model.fromSource(source, imported.state());
        var prepared = ModelPreparation.inference(authored, imported.state()).program().withDimensions(program.dimensions());
        if (!prepared.inference().equals(program.inference()))
            throw new IllegalStateException("Block declarations changed the imported inference graph");
        if (program.metadata().isPresent()) prepared = prepared.withMetadata(program.metadata().orElseThrow());
        if (program.annotations().isPresent()) prepared = prepared.withAnnotations(program.annotations().orElseThrow());
        return new ModelArtifact(prepared, imported.state());
    }

    private void gemm(String name, List<ValueId> inputs, ValueId output, OnnxImport.GemmPlan plan) {
        var owner = UUID.randomUUID();
        var roles = new ArrayList<ModelStructure.StateUse>();
        for (int i = 1; i < inputs.size(); i++) {
            var role = i == 1 ? "weight" : "bias";
            var slot = state.get(inputs.get(i));
            slots.putIfAbsent(slot, new Model.StateSlot(owner, role, false, Optional.empty()));
            roles.add(new ModelStructure.StateUse(role, slot));
        }
        var data = inputs.getFirst();
        var inlet = marker(name + "/input/0", "ScopeInput", data);
        copy(output, Map.of(data, inlet.anchor().orElseThrow().result()));
        var layer = new LayerInfo(name, "Gemm", List.of(descriptor(data)), List.of(descriptor(output)),
                roles.stream().map(ModelStructure.StateUse::slot).toList());
        var attributes = Map.of("blockBoundary", "true", "alpha", Float.toString(plan.alpha()),
                "beta", Float.toString(plan.beta()), "transA", Boolean.toString(plan.transA()),
                "transB", Boolean.toString(plan.transB()), "exactBias", Boolean.toString(plan.exactBias()));
        uses.add(use(layer, List.of(inlet), attributes, owner, roles, output));
    }

    // Follow this result back to its own inputs. Other uses of the same input must bypass this inlet.
    private void copy(ValueId output, Map<ValueId, ValueId> inlets) {
        var pending = new ArrayDeque<ValueId>();
        pending.push(output);
        var fragment = new ArrayList<GraphNode>();
        while (!pending.isEmpty()) {
            var value = pending.pop();
            if (inlets.containsKey(value)) continue;
            var node = ports.producer(value);
            if (node == null || emitted.get(node.id().value())) continue;
            emitted.set(node.id().value());
            fragment.add(node);
            pending.addAll(node.inputs());
        }
        fragment.sort(java.util.Comparator.comparingInt(node -> node.id().value()));
        for (var node : fragment) {
            var inputs = node.inputs().stream().map(id -> inlets.getOrDefault(id, id)).toList();
            nodes.add(new GraphNode(new NodeId(nodes.size()), node.operation(), inputs, node.outputs()));
        }
    }

    private TensorDescriptor descriptor(ValueId id) { return values.get(id.value()).descriptor(); }

    private ModelStructure marker(String name, String kind, ValueId from) {
        var output = new ValueId(values.size());
        var type = descriptor(from);
        values.add(new GraphValue(output, type));
        nodes.add(new GraphNode(new NodeId(nodes.size()), new GraphOperation.Alias(), List.of(from), List.of(output)));
        return use(new LayerInfo(name, kind, List.of(type), List.of(type), List.of()), List.of(), Map.of(),
                UUID.randomUUID(), List.of(), output);
    }

    private static ModelStructure use(LayerInfo layer, List<ModelStructure> children, Map<String, String> attributes,
                                      UUID id, List<ModelStructure.StateUse> roles, ValueId output) {
        return new ModelStructure(layer, children, attributes, Optional.of(id), roles,
                Optional.of(new ModelStructure.Anchor(List.of(), output)));
    }

    private Model.Source source(StatefulGraph inference, List<String> inputNames, List<String> outputNames) {
        var data = new ArrayList<Model.DataInput>();
        var inputs = new ArrayList<TensorDescriptor>();
        for (int i = 0; i < inputNames.size(); i++) {
            data.add(new Model.DataInput(inputNames.get(i), i, Model.InputPolicy.EXACT));
            inputs.add(descriptor(graph.inputs().get(i)));
        }
        var published = new ArrayList<ValueId>();
        for (var value : inference.graph().forwardOutputs()) {
            var publication = marker("model/publication/" + published.size(), "ScopeOutput", value);
            uses.add(publication);
            published.add(publication.anchor().orElseThrow().result());
        }
        var wired = new Graph(values, nodes, graph.inputs(), published);
        var computation = new StatefulGraph(new CapturedGraph(wired, published, List.of()),
                inference.schema(), inference.bindings(), published.size());
        var layer = new LayerInfo("model", "Wired", inputs, published.stream().map(this::descriptor).toList(),
                inference.schema().entries().stream().map(StateEntry::name).toList());
        var root = new ModelStructure(layer, uses, Map.of("precision", PrecisionPolicy.FLOAT32.name()),
                Optional.of(UUID.randomUUID()), List.of(), Optional.empty());
        return new Model.Source(computation, root, PrecisionPolicy.FLOAT32, data, outputNames, OptionalInt.empty(), slots);
    }
}
