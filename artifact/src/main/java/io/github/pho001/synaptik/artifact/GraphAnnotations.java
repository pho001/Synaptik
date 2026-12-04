package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.TreeMap;
import java.util.function.Function;
import java.util.function.IntFunction;

/** Detached graph annotations. Placement descriptions are advisory, not execution policy. */
public record GraphAnnotations(Map<Integer, Node> nodes, List<DeviceConfiguration> configurations,
                               Optional<Graph> exportGraph) {
    public GraphAnnotations {
        nodes = ordered(nodes);
        configurations = List.copyOf(configurations);
        Objects.requireNonNull(exportGraph, "exportGraph");
        if (exportGraph.isPresent() && nodes.isEmpty())
            throw new IllegalArgumentException("Annotation provenance needs at least one description");
        var known = new HashSet<String>();
        for (var config : configurations)
            if (!known.add(config.name())) throw new IllegalArgumentException("Duplicate device configuration: " + config.name());
    }

    public GraphAnnotations(Map<Integer, Node> nodes, List<DeviceConfiguration> configurations) {
        this(nodes, configurations, Optional.empty());
    }

    /** Advisory mapping from a scoped tensor to the scoped tensors supplying its quantization parameters. */
    public record Quantization(String tensor, Map<String, String> parameters) {
        public Quantization {
            requireName(tensor);
            parameters = ordered(parameters);
            parameters.forEach((key, reference) -> {
                requireName(key);
                requireName(reference);
            });
        }

        Quantization rename(Function<String, String> scopedName) {
            var rebound = new HashMap<String, String>(parameters.size());
            parameters.forEach((role, name) -> rebound.put(role, scopedName.apply(name)));
            return new Quantization(scopedName.apply(tensor), rebound);
        }

        private static void requireName(String name) {
            if (name == null || name.isEmpty()) throw new IllegalArgumentException("Empty quantization reference or role");
        }
    }

    /** Description of a lexical region, independent of its executable instructions. */
    public record Region(String name, String document, Map<String, String> properties) {
        public Region {
            Objects.requireNonNull(name, "name");
            Objects.requireNonNull(document, "document");
            properties = ordered(properties);
        }
    }

    /** Source description attached to the normalized node identified by its graph-local ordinal. */
    public record Node(String name, String document, Map<String, String> properties, List<Placement> placements) {
        public Node {
            Objects.requireNonNull(name, "name");
            Objects.requireNonNull(document, "document");
            properties = ordered(properties);
            placements = List.copyOf(placements);
        }
    }

    /** Named device topology. An empty names list leaves individual device names unspecified. */
    public record DeviceConfiguration(String name, int devices, List<String> names) {
        public DeviceConfiguration {
            names = List.copyOf(names);
            if (name.isEmpty() || devices <= 0 || !names.isEmpty() && names.size() != devices)
                throw new IllegalArgumentException("Invalid device configuration: " + name);
        }
    }

    /** Per-node placement and pipeline hint in one declared device topology. */
    public record Placement(String configuration, OptionalInt pipelineStage, List<Sharding> tensors) {
        public Placement {
            tensors = List.copyOf(tensors);
            if (configuration.isEmpty() || pipelineStage.orElse(0) < 0)
                throw new IllegalArgumentException("Invalid placement configuration or pipeline stage");
        }
    }

    /** Placement for one native tensor operand or result. Device entries may denote named replica groups. */
    public record Sharding(int valueIndex, List<Long> devices, Map<Long, List<Long>> deviceGroups, List<Axis> axes) {
        public Sharding {
            devices = List.copyOf(devices);
            axes = List.copyOf(axes);
            var groups = new TreeMap<Long, List<Long>>();
            deviceGroups.forEach((id, group) -> groups.put(id, List.copyOf(group)));
            deviceGroups = Collections.unmodifiableMap(groups);
            if (valueIndex < 0) throw new IllegalArgumentException("Negative sharded value index");
        }
    }

    /** Factorization of one logical axis before partitioning. */
    public record Axis(long index, List<Split> splits) {
        public Axis {
            splits = List.copyOf(splits);
            if (splits.isEmpty()) throw new IllegalArgumentException("A sharded axis needs at least one factor");
        }
    }

    /** A static or named dimension divided into a fixed number of shards. */
    public record Split(Optional<Long> extent, Optional<String> symbol, long shards) {
        public Split {
            if (extent.isPresent() == symbol.isPresent() || extent.orElse(0L) < 0 || symbol.filter(String::isEmpty).isPresent() || shards <= 0)
                throw new IllegalArgumentException("Invalid sharding factor");
        }
    }

    /** Checks graph-local indices and validates placements against their operand descriptors. */
    public void check(Graph executable) {
        var graph = exportGraph.orElse(executable);
        if (graph != executable && (!graph.inputs().equals(executable.inputs()) || !graph.outputs().equals(executable.outputs())
                || graph.nodes().size() < executable.nodes().size() || graph.values().size() < executable.values().size()
                || !graph.nodes().subList(0, executable.nodes().size()).equals(executable.nodes())
                || !graph.values().subList(0, executable.values().size()).equals(executable.values()))) {
            throw new IllegalArgumentException("Annotation provenance cannot change the executable graph");
        }
        for (var entry : nodes.entrySet()) {
            int index = entry.getKey();
            if (index < 0 || index >= graph.nodes().size()) throw new IllegalArgumentException("Unknown annotated node: " + index);
            var anchor = graph.nodes().get(index);
            checkPlacement(entry.getValue(), configurations, port -> {
                var value = new ValueId(port);
                return port < graph.values().size() && (exportGraph.isPresent()
                        || anchor.inputs().contains(value) || anchor.outputs().contains(value))
                        ? graph.value(value).descriptor().shape() : null;
            });
        }
    }

    /** Checks hints against the topology and the shapes of the annotated instruction's own ports. */
    public static void checkPlacement(Node node, List<DeviceConfiguration> configurations, IntFunction<Shape> shapes) {
        var seenConfigs = new HashSet<String>();
        for (var placement : node.placements()) {
            int count = configurations.stream().filter(config -> config.name().equals(placement.configuration()))
                    .findFirst().map(DeviceConfiguration::devices).orElse(0);
            if (count == 0 || !seenConfigs.add(placement.configuration()))
                throw new IllegalArgumentException("Unknown or repeated placement configuration: " + placement.configuration());
            var seenValues = new HashSet<Integer>();
            for (var shard : placement.tensors()) {
                var shape = shapes.apply(shard.valueIndex());
                if (shape == null || !seenValues.add(shard.valueIndex()))
                    throw new IllegalArgumentException("Sharding must name a distinct tensor operand or result");
                validateDevices(shard, count);
                var seenAxes = new HashSet<Long>();
                for (var axis : shard.axes()) {
                    long i = axis.index();
                    if (shape.isRanked() && i < 0) i += shape.rank();
                    if (shape.isRanked() && (i < 0 || i >= shape.rank()) || !seenAxes.add(i))
                        throw new IllegalArgumentException("Unknown or repeated sharding axis: " + axis.index());
                }
            }
        }
    }

    private static void validateDevices(Sharding shard, int count) {
        for (var group : shard.deviceGroups().entrySet()) {
            if (group.getKey() < 0 || group.getValue().isEmpty()
                    || group.getValue().stream().anyMatch(device -> device < 0 || device >= count))
                throw new IllegalArgumentException("Invalid replica device group: " + group.getKey());
        }
        for (var device : shard.devices()) {
            if (device < 0 || device >= count && !shard.deviceGroups().containsKey(device))
                throw new IllegalArgumentException("Invalid device or replica group index: " + device);
        }
    }

    private static <K extends Comparable<? super K>, V> Map<K, V> ordered(Map<K, V> source) {
        var ordered = new TreeMap<K, V>();
        source.forEach((key, value) -> ordered.put(key, Objects.requireNonNull(value)));
        return Collections.unmodifiableMap(ordered);
    }
}
