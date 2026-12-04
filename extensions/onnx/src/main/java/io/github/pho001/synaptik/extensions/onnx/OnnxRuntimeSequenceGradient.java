package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.CollectionAdjoints;
import io.github.pho001.synaptik.artifact.PackedSequenceOps;
import io.github.pho001.synaptik.artifact.SequenceAdjoints;
import io.github.pho001.synaptik.artifact.StructuredGraph.Builtin;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kind;
import io.github.pho001.synaptik.artifact.StructuredOps;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.function.Function;

/** Replays runtime sequence topology on integer addresses; only tensor lanes receive cotangents. */
final class OnnxRuntimeSequenceGradient {
    private static final int MAX_MAP_DEPTH = 32;

    private OnnxRuntimeSequenceGradient() {}

    private static Tensor int64(long value) { return Tensor.scalar(ScalarValue.int64(value)); }

    record Edit(String position, String inserted) {}
    record EditedCut(String base, List<Edit> edits, String position, TensorDescriptor member) {}

    /** Recognizes a native cut/edit/select route without emitting anything. */
    static EditedCut editedCut(Builtin projection, OnnxGradientRouting graph, java.util.function.Predicate<String> cut) {
        if (projection.kind() != Kind.SEQUENCE_AT
                || !(graph.type(projection.inputs().getFirst()) instanceof ValueType.Sequence sequence)
                || !CollectionAdjoints.hasFloatingMembers(sequence)) return null;
        var edits = new ArrayList<Edit>();
        String base = projection.inputs().getFirst();
        while (!cut.test(base)) {
            if (!(graph.typedProducer(base) instanceof Builtin producer)) return null;
            switch (producer.kind()) {
                case SEQUENCE_INSERT -> edits.add(new Edit(argument(producer, 2), producer.inputs().get(1)));
                case SEQUENCE_ERASE -> edits.add(new Edit(argument(producer, 1), null));
                case IDENTITY -> { }
                default -> { return null; }
            }
            base = producer.inputs().getFirst();
        }
        return edits.isEmpty() ? null : new EditedCut(base, List.copyOf(edits.reversed()), projection.inputs().get(1),
                ((ValueType.Tensor) sequence.element()).descriptor().withShape(Shape.unranked()));
    }

    private static String argument(Builtin node, int at) {
        return node.inputs().size() > at ? node.inputs().get(at) : "";
    }

    /** The native route fixes the branch and packed coordinates; only dense cones enter the pullback. */
    static void projectEdited(EditedCut cut, SequenceAdjoints.Selection selection, String packed,
                              String output, OnnxGradientRouting graph) {
        var inserted = cut.edits().stream().map(Edit::inserted).filter(java.util.Objects::nonNull).toList();
        var coordinates = selection.coordinates().name();
        var shape = selection.shape().name();
        var names = List.of(packed, coordinates, shape);
        if (inserted.isEmpty()) {
            graph.splice(names, List.of(output), OnnxRuntimeSequenceGradient::gather);
            return;
        }
        var original = selection.original().orElseThrow().name();
        var origin = selection.origin().name();
        var dependencies = new LinkedHashSet<>(List.of(original, origin, packed, coordinates, shape));
        var bodies = new ArrayList<OnnxImport.MemberKernel>(inserted.size());
        for (var name : inserted) {
            var body = OnnxSequenceGradient.memberKernel(name, cut.member(), graph);
            dependencies.addAll(body.captures());
            bodies.add(body);
        }
        var inputs = List.copyOf(dependencies);
        graph.spliceRegion(inputs, List.of(output), (values, regions) -> {
            var lexical = OnnxSequenceGradient.scope(inputs, values);
            var alternatives = new ArrayList<SequenceAdjoints.Member>(bodies.size());
            for (var body : bodies) alternatives.add(regions.decodeMember(body, lexical));
            return List.of(SequenceAdjoints.projectEdited(lexical.get(original), lexical.get(origin), lexical.get(packed),
                    lexical.get(coordinates), lexical.get(shape), alternatives));
        });
    }

    private static List<Tensor> gather(List<Tensor> values) {
        return List.of(PackedSequenceOps.gatherMember(values.getFirst(), values.get(1), values.getLast()));
    }

    static boolean rewrite(Builtin projection, String output, OnnxGradientRouting graph, Function<String, String> cuts) {
        return switch (projection.kind()) {
            case SEQUENCE_AT -> rewrite(projection.inputs().getFirst(), projection.inputs().get(1), null, output, graph, cuts, 0);
            case CONCAT_FROM_SEQUENCE -> rewrite(projection.inputs().getFirst(), null, projection, output, graph, cuts, 0);
            default -> false;
        };
    }

    private static boolean rewrite(String source, String index, Builtin projection,
                                   String output, OnnxGradientRouting graph, Function<String, String> cuts, int depth) {
        if (!(graph.type(source) instanceof ValueType.Sequence sequence)
                || !CollectionAdjoints.hasFloatingMembers(sequence)) return false;
        if (index != null && depth < MAX_MAP_DEPTH) {
            String mapped = source;
            var map = graph.producer(mapped);
            while (map != null && graph.typedStep(map) instanceof Builtin alias && alias.kind() == Kind.IDENTITY) {
                mapped = alias.inputs().getFirst();
                map = graph.producer(mapped);
            }
            if (map != null && map.getDomain().isEmpty() && map.getOpType().equals("SequenceMap")) {
                var members = new HashMap<String, String>();
                if (OnnxSequenceGradient.mappedRow(map, mapped, output, graph, input ->
                        members.computeIfAbsent(input, name -> {
                            String selected = graph.fresh();
                            if (!rewrite(name, index, null, selected, graph, cuts, depth + 1))
                                graph.selectSequence(name, index, selected, false);
                            return selected;
                        }))) {
                    // The top-level selection must still be checked when the mapped body ignores every row argument.
                    if (depth == 0) graph.validate(output);
                    return true;
                }
            }
        }
        return new Route(graph, cuts, sequence).project(source, index, projection, output);
    }

    private record Segment(String symbol, boolean packed, String start, String end) {}

    private static final class Route {
        private final OnnxGradientRouting graph;
        private final Function<String, String> cuts;
        private final ValueType.Sequence sequence;
        private final LinkedHashMap<String, Segment> segments = new LinkedHashMap<>();
        private String zero;
        private String next;

        Route(OnnxGradientRouting graph, Function<String, String> cuts, ValueType.Sequence sequence) {
            this.graph = graph;
            this.cuts = cuts;
            this.sequence = sequence;
        }

        boolean project(String source, String index, Builtin projection, String output) {
            String shadow = shadow(source);
            if (shadow == null || segments.isEmpty()) return false;
            String addresses;
            boolean single = index != null;
            if (single) {
                addresses = graph.fresh();
                graph.selectSequence(shadow, index, addresses, true);
            } else {
                addresses = graph.spliceValue(List.of(shadow), true, (inputs, names) ->
                        StructuredOps.concatenate(names.getFirst(), inputs.getFirst(), projection.axis(), projection.flag()));
            }
            var bodies = new ArrayList<OnnxImport.MemberKernel>(segments.size());
            var dependencies = new LinkedHashSet<String>();
            dependencies.add(addresses);
            var element = CollectionAdjoints.packedSequenceType(sequence).descriptor().withShape(Shape.unranked());
            for (var segment : segments.values()) {
                var body = OnnxSequenceGradient.memberKernel(segment.symbol(), element, graph);
                bodies.add(body);
                dependencies.add(segment.start());
                dependencies.add(segment.end());
                dependencies.addAll(body.captures());
            }
            var names = List.copyOf(dependencies);
            graph.spliceRegion(names, List.of(output), (values, regions) -> {
                var lexical = OnnxSequenceGradient.scope(names, values);
                var sources = new ArrayList<SequenceAdjoints.Segment>(bodies.size());
                int i = 0;
                for (var segment : segments.values()) {
                    var decoded = regions.decodeMember(bodies.get(i++), lexical);
                    var member = decoded.member();
                    var lanes = segment.packed() ? member : FunctionBody.recomputing(member.formals(),
                            List.of(PackedSequenceOps.flatten(member.outputs().getFirst())));
                    sources.add(new SequenceAdjoints.Segment(lexical.get(segment.start()), lexical.get(segment.end()),
                            decoded.operands(), lanes));
                }
                return List.of(SequenceAdjoints.projectSegments(values.getFirst(), sources, single));
            });
            return true;
        }

        private String shadow(String name) {
            var chain = new ArrayList<Builtin>();
            String base = null;
            while (base == null) {
                var packed = cuts.apply(name);
                if (packed != null) {
                    var segment = segment(packed, true);
                    base = graph.sequenceAddresses(name, segment.start());
                    break;
                }
                if (!(graph.typedProducer(name) instanceof Builtin definition)) return null;
                switch (definition.kind()) {
                    case SEQUENCE_INSERT, SEQUENCE_ERASE -> chain.add(definition);
                    case IDENTITY -> { }
                    case OPTIONAL_GET_ELEMENT -> {
                        var input = definition.inputs().getFirst();
                        if (graph.typedProducer(input) instanceof Builtin wrapped
                                && wrapped.kind() == Kind.OPTIONAL && !wrapped.inputs().isEmpty()) definition = wrapped;
                        else if (!(graph.type(input) instanceof ValueType.Sequence)) return null;
                    }
                    case SEQUENCE_EMPTY -> base = graph.spliceValue(List.of(), true, (_, names) ->
                            StructuredOps.sequenceEmpty(names.getFirst(),
                                    new ValueType.Tensor(new TensorDescriptor(DataType.INT64, Shape.unranked()))));
                    case SEQUENCE_CONSTRUCT -> {
                        var addresses = definition.inputs().stream().map(this::addresses).toList();
                        base = graph.spliceValue(addresses, true, (inputs, names) ->
                                StructuredOps.sequence(names.getFirst(), inputs));
                    }
                    case SPLIT_TO_SEQUENCE -> base = graph.splitSequence(addresses(definition.inputs().getFirst()),
                            argument(definition, 1), definition.axis(), definition.flag());
                    default -> { return null; }
                }
                if (base == null) name = definition.inputs().getFirst();
            }
            for (var edit : chain.reversed()) {
                boolean insert = edit.kind() == Kind.SEQUENCE_INSERT;
                base = graph.editSequence(base, insert ? addresses(edit.inputs().get(1)) : null, argument(edit, insert ? 2 : 1));
            }
            return base;
        }

        private Segment segment(String symbol, boolean packed) {
            return segments.computeIfAbsent(symbol, name -> {
                var start = next == null ? zero() : next;
                next = discrete(List.of(name, start), values -> SequenceAdjoints.segmentEnd(values.getFirst(), values.getLast()));
                return new Segment(name, packed, start, next);
            });
        }

        private String addresses(String symbol) {
            var segment = segment(symbol, false);
            return discrete(List.of(symbol, segment.start(), segment.end()), values ->
                    SequenceAdjoints.segmentAddresses(values.getFirst(), values.get(1), values.getLast()));
        }

        private String zero() { return zero == null ? zero = discrete(List.of(), _ -> int64(0)) : zero; }

        private String discrete(List<String> inputs, Function<List<Tensor>, Tensor> plan) {
            return graph.spliceDiscrete(inputs, plan);
        }
    }
}
