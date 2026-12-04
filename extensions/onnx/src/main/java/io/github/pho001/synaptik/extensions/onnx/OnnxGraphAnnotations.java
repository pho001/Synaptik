package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.GraphAnnotations;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.DeviceConfigurationProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.IntIntListEntryProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeDeviceConfigurationProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ShardedDimProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ShardingSpecProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.SimpleShardedDimProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.StringStringEntryProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorAnnotation;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.Set;
import java.util.function.IntFunction;
import java.util.function.ToIntFunction;
import java.util.function.UnaryOperator;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

final class OnnxGraphAnnotations {
    private OnnxGraphAnnotations() {}

    static List<GraphAnnotations.Quantization> readQuantization(GraphProto graph) {
        require(graph.getQuantizationAnnotationCount() <= Onnx.MAX_NODES, "Too many ONNX quantization annotations");
        var result = new ArrayList<GraphAnnotations.Quantization>(graph.getQuantizationAnnotationCount());
        var targets = new HashSet<String>();
        for (var annotation : graph.getQuantizationAnnotationList()) {
            require(annotation.hasTensorName() && annotation.getUnknownFields().asMap().isEmpty(),
                    "Invalid ONNX quantization annotation");
            var target = annotation.getTensorName();
            require(targets.add(target), "Duplicate ONNX quantization annotation: " + target);
            result.add(new GraphAnnotations.Quantization(target, OnnxImport.properties(annotation.getQuantParameterTensorNamesList())));
        }
        return result;
    }

    static void quantizationReferences(GraphProto graph, Set<String> references) {
        for (var annotation : graph.getQuantizationAnnotationList()) {
            references.add(annotation.getTensorName());
            for (var parameter : annotation.getQuantParameterTensorNamesList()) references.add(parameter.getValue());
        }
    }

    static void writeQuantization(GraphProto.Builder graph, List<GraphAnnotations.Quantization> values,
                                  UnaryOperator<String> name) {
        for (var annotation : values) {
            var proto = TensorAnnotation.newBuilder().setTensorName(name.apply(annotation.tensor()));
            annotation.parameters().forEach((role, tensor) -> proto.addQuantParameterTensorNames(
                    StringStringEntryProto.newBuilder().setKey(role).setValue(name.apply(tensor))));
            graph.addQuantizationAnnotation(proto);
        }
    }

    static List<GraphAnnotations.DeviceConfiguration> readConfigurations(List<DeviceConfigurationProto> configs, long ir) {
        require(configs.isEmpty() || ir >= 11, "ONNX device configurations require IR 11");
        require(configs.size() <= Onnx.MAX_NODES, "Too many ONNX device configurations");
        return configs.stream().map(config -> {
            require(config.hasName() && config.hasNumDevices() && config.getUnknownFields().asMap().isEmpty(),
                    "Malformed ONNX device configuration");
            return new GraphAnnotations.DeviceConfiguration(config.getName(), config.getNumDevices(), config.getDeviceList());
        }).toList();
    }

    static Optional<GraphAnnotations.Region> regionDescription(GraphProto graph) {
        return graph.getName().isEmpty() && graph.getDocString().isEmpty() && graph.getMetadataPropsCount() == 0
                ? Optional.empty()
                : Optional.of(new GraphAnnotations.Region(graph.getName(), graph.getDocString(),
                        OnnxImport.properties(graph.getMetadataPropsList())));
    }

    static void describeRegion(GraphProto.Builder graph, GraphAnnotations.Region description) {
        if (!description.name().isEmpty()) graph.setName(description.name());
        if (!description.document().isEmpty()) graph.setDocString(description.document());
        description.properties().forEach((key, value) ->
                graph.addMetadataProps(StringStringEntryProto.newBuilder().setKey(key).setValue(value)));
    }

    static void renamePlacements(NodeProto.Builder node, UnaryOperator<String> rename) {
        for (int i = 0; i < node.getDeviceConfigurationsCount(); i++) {
            var placement = node.getDeviceConfigurationsBuilder(i);
            for (int j = 0; j < placement.getShardingSpecCount(); j++) {
                var shard = placement.getShardingSpecBuilder(j);
                shard.setTensorName(rename.apply(shard.getTensorName()));
            }
        }
    }

    /** Initialization adds write-only state inputs after lexical capture. Shift only the retained suffix. */
    static GraphAnnotations appendInputs(GraphAnnotations annotations, Graph before, Graph after) {
        var retained = annotations.exportGraph().orElseThrow();
        int start = before.values().size(), shift = after.values().size() - start;
        var values = new ArrayList<>(after.values());
        var nodes = new ArrayList<>(after.nodes());
        UnaryOperator<ValueId> remap = value -> value.value() < start ? value : new ValueId(value.value() + shift);
        for (var value : retained.values().subList(start, retained.values().size()))
            values.add(new GraphValue(remap.apply(value.id()), value.descriptor()));
        for (var node : retained.nodes().subList(before.nodes().size(), retained.nodes().size()))
            nodes.add(new GraphNode(node.id(), node.operation(), node.inputs().stream().map(remap).toList(),
                    node.outputs().stream().map(remap).toList()));
        var descriptions = new LinkedHashMap<Integer, GraphAnnotations.Node>();
        annotations.nodes().forEach((index, node) -> descriptions.put(index, new GraphAnnotations.Node(
                node.name(), node.document(), node.properties(), node.placements().stream().map(placement ->
                new GraphAnnotations.Placement(placement.configuration(), placement.pipelineStage(),
                        placement.tensors().stream().map(shard -> new GraphAnnotations.Sharding(
                                remap.apply(new ValueId(shard.valueIndex())).value(), shard.devices(), shard.deviceGroups(),
                                shard.axes())).toList())).toList())));
        return new GraphAnnotations(descriptions, annotations.configurations(),
                Optional.of(new Graph(values, nodes, after.inputs(), after.outputs())));
    }

    private record Pending(NodeProto source, Tensor representative, Map<String, Tensor> ports) {}

    record Projection(List<Pending> nodes, List<Tensor> selected) {
        static final Projection EMPTY = new Projection(List.of(), List.of());

        GraphAnnotations resolve(Graph graph, Map<Tensor, ValueId> captured,
                                 List<GraphAnnotations.DeviceConfiguration> configurations, Optional<Graph> exportGraph) {
            var descriptions = new LinkedHashMap<Integer, GraphAnnotations.Node>();
            if (!nodes.isEmpty()) {
                var owners = new int[graph.values().size()];
                graph.nodes().forEach(node -> node.outputs().forEach(value -> owners[value.value()] = node.id().value()));
                for (var pending : nodes) {
                    var source = pending.source();
                    var id = captured.get(pending.representative());
                    require(id != null, "ONNX node has no native annotation anchor: " + source.getOpType());
                    var description = readNode(source, name -> {
                        var port = captured.get(pending.ports().get(name));
                        require(port != null, "Sharded tensor has no normalized value: " + name);
                        return port.value();
                    });
                    if (exportGraph.isEmpty()) {
                        var anchor = graph.nodes().get(owners[id.value()]);
                        for (var port : pending.ports().values()) {
                            var value = captured.get(port);
                            if (!anchor.inputs().contains(value) && !anchor.outputs().contains(value)) {
                                exportGraph = Optional.of(graph);
                                break;
                            }
                        }
                    }
                    require(descriptions.putIfAbsent(owners[id.value()], description) == null,
                            "Multiple ONNX descriptions claim the same normalized node");
                }
            }
            return new GraphAnnotations(descriptions, configurations, exportGraph);
        }
    }

    static Projection select(List<NodeProto> instructions, Map<String, Tensor> values, long ir) {
        if (instructions.stream().noneMatch(OnnxGraphAnnotations::annotated)) return Projection.EMPTY;
        var nodes = new ArrayList<Pending>();
        var selected = new ArrayList<Tensor>();
        var seen = java.util.Collections.newSetFromMap(new IdentityHashMap<Tensor, Boolean>());
        var producers = new IdentityHashMap<TensorProducer, NodeProto>();
        for (var node : instructions) {
            Tensor representative = null;
            Tensor firstOutput = null;
            var inputs = java.util.Collections.newSetFromMap(new IdentityHashMap<Tensor, Boolean>());
            for (String name : node.getInputList()) {
                var input = values.get(name);
                if (input != null) inputs.add(input);
            }
            for (String name : node.getOutputList()) {
                var value = values.get(name);
                if (value == null) continue;
                if (firstOutput == null) firstOutput = value;
                if (inputs.contains(value) || value.provenance().isEmpty()) continue;
                var producer = value.provenance().orElseThrow().producer();
                var previous = producers.putIfAbsent(producer, node);
                if (representative == null && (previous == null || previous == node)) representative = value;
            }
            if (!annotated(node)) continue;
            require(node.getDeviceConfigurationsCount() == 0 || ir >= 11, "ONNX node device configurations require IR 11");
            if (representative == null) {
                // A normalized constant or alias has no source instruction of its own. Keep an
                // explicit, non-executable identity in the exported graph as its annotation anchor.
                require(firstOutput != null, "Annotated ONNX node has no result: " + node.getOpType());
                representative = firstOutput.contiguous();
            }
            if (seen.add(representative)) selected.add(representative);
            var ports = new LinkedHashMap<String, Tensor>();
            var portValues = java.util.Collections.newSetFromMap(new IdentityHashMap<Tensor, Boolean>());
            for (var allocation : node.getDeviceConfigurationsList()) {
                for (var spec : allocation.getShardingSpecList()) {
                    String name = spec.getTensorName();
                    require(!name.isEmpty() && (node.getInputList().contains(name) || node.getOutputList().contains(name)),
                            "Sharding must refer to a named operand or result: " + name);
                    if (ports.containsKey(name)) continue;
                    var value = values.get(name);
                    require(value != null, "Missing sharded tensor: " + name);
                    // Distinct source ports may have become the same native tensor. Keep them
                    // separately addressable without introducing work into the executable graph.
                    if (!portValues.add(value)) value = value.contiguous();
                    ports.put(name, value);
                    if (seen.add(value)) selected.add(value);
                }
            }
            nodes.add(new Pending(node, representative, ports));
        }
        return new Projection(nodes, selected);
    }

    static boolean annotated(NodeProto node) {
        return !node.getName().isEmpty() || !node.getDocString().isEmpty()
                || node.getMetadataPropsCount() != 0 || node.getDeviceConfigurationsCount() != 0;
    }

    static boolean regionsAnnotated(GraphProto graph) {
        return graph.getNodeList().stream().flatMap(node -> OnnxImport.subgraphs(node).stream())
                .anyMatch(OnnxGraphAnnotations::requiresScope);
    }

    static boolean requiresScope(GraphProto graph) {
        return graph.getQuantizationAnnotationCount() != 0 || !graph.getDocString().isEmpty()
                || graph.getMetadataPropsCount() != 0 || graph.getNodeList().stream().anyMatch(OnnxGraphAnnotations::annotated)
                || regionsAnnotated(graph);
    }

    static GraphAnnotations.Node readNode(NodeProto source, ToIntFunction<String> ports) {
        var placements = new ArrayList<GraphAnnotations.Placement>(source.getDeviceConfigurationsCount());
        for (var placement : source.getDeviceConfigurationsList()) {
            require(placement.hasConfigurationId() && placement.getUnknownFields().asMap().isEmpty(),
                    "Malformed node device configuration");
            var stage = placement.hasPipelineStage() ? OptionalInt.of(placement.getPipelineStage()) : OptionalInt.empty();
            var shards = new ArrayList<GraphAnnotations.Sharding>(placement.getShardingSpecCount());
            for (var spec : placement.getShardingSpecList()) {
                String name = spec.getTensorName();
                require(!name.isEmpty() && (source.getInputList().contains(name) || source.getOutputList().contains(name)),
                        "Sharding must refer to a named operand or result: " + name);
                shards.add(sharding(spec, ports.applyAsInt(name)));
            }
            placements.add(new GraphAnnotations.Placement(placement.getConfigurationId(), stage, shards));
        }
        return new GraphAnnotations.Node(source.getName(), source.getDocString(),
                OnnxImport.properties(source.getMetadataPropsList()), placements);
    }

    private static GraphAnnotations.Sharding sharding(ShardingSpecProto spec, int port) {
        require(spec.getUnknownFields().asMap().isEmpty(), "Unknown sharding fields");
        var groups = new HashMap<Long, List<Long>>();
        for (var group : spec.getIndexToDeviceGroupMapList()) {
            require(group.hasKey() && group.getUnknownFields().asMap().isEmpty()
                            && groups.putIfAbsent(group.getKey(), group.getValueList()) == null,
                    "Malformed or repeated ONNX replica group");
        }
        var axes = new ArrayList<GraphAnnotations.Axis>(spec.getShardedDimCount());
        for (var axis : spec.getShardedDimList()) {
            require(axis.hasAxis() && axis.getUnknownFields().asMap().isEmpty(), "Malformed ONNX sharded axis");
            var splits = new ArrayList<GraphAnnotations.Split>(axis.getSimpleShardingCount());
            for (var split : axis.getSimpleShardingList()) {
                require(split.hasNumShards() && split.getUnknownFields().asMap().isEmpty(), "Malformed ONNX sharding factor");
                splits.add(new GraphAnnotations.Split(split.hasDimValue() ? Optional.of(split.getDimValue()) : Optional.empty(),
                        split.hasDimParam() ? Optional.of(split.getDimParam()) : Optional.empty(), split.getNumShards()));
            }
            axes.add(new GraphAnnotations.Axis(axis.getAxis(), splits));
        }
        return new GraphAnnotations.Sharding(port, spec.getDeviceList(), groups, axes);
    }

    /**
     * Use the translated instruction whenever it still directly names the source tensor.
     * Lowering may separate ports across several instructions or consume a port while
     * deriving a native attribute. Attach the remaining advisory hints to identity edges
     * on the actual values, never to a different operand merely occupying the same slot.
     */
    static void write(GraphProto.Builder graph, int first, int last, GraphAnnotations.Node description,
                      String[] names, IntFunction<NodeProto.Builder> alias) {
        var primary = graph.getNodeBuilder(last);
        if (!description.name().isEmpty()) primary.setName(description.name());
        if (!description.document().isEmpty()) primary.setDocString(description.document());
        description.properties().entrySet().stream().sorted(Map.Entry.comparingByKey()).forEach(entry ->
                primary.addMetadataProps(StringStringEntryProto.newBuilder().setKey(entry.getKey()).setValue(entry.getValue())));
        var carriers = new HashMap<Integer, Integer>();
        for (var placement : description.placements()) {
            var allocations = new LinkedHashMap<Integer, NodeDeviceConfigurationProto.Builder>();
            allocations.put(last, allocation(placement));
            for (var shard : placement.tensors()) {
                int port = shard.valueIndex();
                String name = names[port];
                require(name != null && !name.isEmpty(), "No exported ONNX name for a sharded tensor");
                int target = last;
                while (target >= first && !hasPort(graph.getNode(target), name)) target--;
                if (target < first) target = carriers.computeIfAbsent(port, index -> {
                    int carrier = graph.getNodeCount();
                    graph.addNode(alias.apply(index));
                    return carrier;
                });
                var allocation = allocations.computeIfAbsent(target, ignored -> allocation(placement));
                var spec = ShardingSpecProto.newBuilder().setTensorName(name).addAllDevice(shard.devices());
                shard.deviceGroups().entrySet().stream().sorted(Map.Entry.comparingByKey()).forEach(group ->
                        spec.addIndexToDeviceGroupMap(IntIntListEntryProto.newBuilder().setKey(group.getKey()).addAllValue(group.getValue())));
                for (var axis : shard.axes()) {
                    var template = ShardedDimProto.newBuilder().setAxis(axis.index());
                    for (var split : axis.splits()) {
                        var item = SimpleShardedDimProto.newBuilder().setNumShards(split.shards());
                        split.extent().ifPresent(item::setDimValue);
                        split.symbol().ifPresent(item::setDimParam);
                        template.addSimpleSharding(item);
                    }
                    spec.addShardedDim(template);
                }
                allocation.addShardingSpec(spec);
            }
            allocations.forEach((index, allocation) -> graph.getNodeBuilder(index).addDeviceConfigurations(allocation));
        }
    }

    private static boolean hasPort(NodeProto node, String name) {
        return node.getInputList().contains(name) || node.getOutputList().contains(name);
    }

    private static NodeDeviceConfigurationProto.Builder allocation(GraphAnnotations.Placement placement) {
        var allocation = NodeDeviceConfigurationProto.newBuilder().setConfigurationId(placement.configuration());
        placement.pipelineStage().ifPresent(allocation::setPipelineStage);
        return allocation;
    }
}
