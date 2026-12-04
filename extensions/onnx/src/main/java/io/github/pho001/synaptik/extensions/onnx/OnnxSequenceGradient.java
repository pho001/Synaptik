package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.SequenceAdjoints;
import io.github.pho001.synaptik.artifact.StructuredAdjoints;
import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Builtin;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kind;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorExpressions;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.SliceSpec;
import io.github.pho001.synaptik.tensor.ops.TransformOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.OptionalLong;
import java.util.function.Function;
import java.util.function.IntFunction;

/** Projects finite sequence membership into native tensor adjoints. */
final class OnnxSequenceGradient {
    // Map-on-map plans are evaluated recursively; edits themselves are walked iteratively.
    private static final int MAX_MAP_DEPTH = 32;

    private OnnxSequenceGradient() {}

    static boolean rewrite(Builtin projection, String output, OnnxGradientRouting graph) {
        boolean select = projection.kind() == Kind.SEQUENCE_AT;
        if ((!select && projection.kind() != Kind.CONCAT_FROM_SEQUENCE)
                || !(graph.type(projection.inputs().getFirst()) instanceof ValueType.Sequence sequence)
                || !(sequence.element() instanceof ValueType.Tensor element)) return false;
        var elements = members(projection.inputs().getFirst(), graph, new HashMap<>(), 0);
        if (elements == null || elements.size() == 0) return false;
        if (select) {
            String selector = projection.inputs().get(1);
            var index = positionIndex(selector, graph);
            if (index.isPresent()) {
                int position = position(index.getAsLong(), elements.size(), false);
                return position >= 0 && identity(elements.at().apply(position), output, graph);
            }
            var selection = elements.selection();
            if (selection == null) {
                if (elements.size() == 1) {
                    graph.validate(output);
                    return identity(elements.at().apply(0), output, graph);
                }
                if (elements.size() > Onnx.MAX_NODES) return false;
                selection = new Selection(ids(elements.size(), graph), elements.size(), elements.at());
            }
            select(selection, selector, output, element, graph);
            return true;
        }
        if (elements.size() > Onnx.MAX_NODES) return false;
        var inputs = new ArrayList<String>(elements.size());
        for (int i = 0; i < elements.size(); i++) inputs.add(elements.at().apply(i));
        graph.spliceRegion(inputs, List.of(output),
                (operands, regions) -> List.of(regions.join(operands, projection.axis(), projection.flag())));
        return true;
    }

    // Static routes only materialize the requested members. A dynamic route has a fixed result
    // length, but its slots use a shadow sequence of candidate IDs to track runtime order.
    private record Members(int size, IntFunction<String> at, int mapDepth, Selection selection) {
        Members(int size, IntFunction<String> at) { this(size, at, 0, null); }
    }
    private record Edit(int position, String selector, String inserted) {}
    private record Selection(String ids, int count, IntFunction<String> at) {}

    private static Members members(String name, OnnxGradientRouting graph, Map<String, Members> known, int mapDepth) {
        var cached = known.get(name);
        if (cached != null) return cached;
        var original = name;
        var edits = new ArrayList<Builtin>();
        while (true) {
            var node = graph.producer(name);
            if (node == null) return null;
            Members base;
            if (graph.typedStep(node) instanceof Builtin step) {
                switch (step.kind()) {
                    case SEQUENCE_INSERT, SEQUENCE_ERASE -> {
                        edits.add(step);
                        name = step.inputs().getFirst();
                        continue;
                    }
                    case IDENTITY -> {
                        name = step.inputs().getFirst();
                        continue;
                    }
                    case OPTIONAL_GET_ELEMENT -> {
                        var input = step.inputs().getFirst();
                        if (graph.typedProducer(input) instanceof Builtin wrapped
                                && wrapped.kind() == Kind.OPTIONAL && !wrapped.inputs().isEmpty())
                            name = wrapped.inputs().getFirst();
                        else if (denseSequence(graph.type(input))) name = input;
                        else return null;
                        continue;
                    }
                    case SEQUENCE_EMPTY, SEQUENCE_CONSTRUCT -> base = new Members(step.inputs().size(), step.inputs()::get);
                    case SPLIT_TO_SEQUENCE -> base = split(step, graph);
                    default -> { return null; }
                }
            } else {
                if (mapDepth == MAX_MAP_DEPTH || !node.getDomain().isEmpty() || !node.getOpType().equals("SequenceMap")) return null;
                base = mapped(node, name, graph, known, mapDepth + 1);
            }
            var result = base == null || edits.isEmpty() ? base : edited(original, base, edits, graph);
            if (result != null) known.put(original, result);
            return result;
        }
    }

    private static Members edited(String name, Members base, List<Builtin> nodes, OnnxGradientRouting graph) {
        var edits = new ArrayList<Edit>(nodes.size());
        int count = base.size();
        boolean dynamic = false;
        int insertions = 0;
        for (int i = nodes.size() - 1; i >= 0; i--) {
            var node = nodes.get(i);
            boolean insert = node.kind() == Kind.SEQUENCE_INSERT;
            String index = argument(node, insert ? 2 : 1);
            int at = count - (insert ? 0 : 1);
            if (!index.isEmpty()) {
                var value = positionIndex(index, graph);
                if (value.isPresent()) at = position(value.getAsLong(), count, insert);
                else {
                    if (!insert && count == 0) return null;
                    dynamic = true;
                }
            }
            if (at < 0 || insert && count == Integer.MAX_VALUE) return null;
            edits.add(new Edit(at, index, insert ? node.inputs().get(1) : null));
            count += insert ? 1 : -1;
            if (insert) insertions++;
        }
        if (!dynamic) return new Members(count, index -> {
            for (int i = edits.size() - 1; i >= 0; i--) {
                var edit = edits.get(i);
                if (edit.inserted() == null) {
                    if (index >= edit.position()) index++;
                } else {
                    if (index == edit.position()) return edit.inserted();
                    if (index > edit.position()) index--;
                }
            }
            return base.at().apply(index);
        }, base.mapDepth(), null);
        if (count == 0 || (long) base.size() + insertions > Onnx.MAX_NODES
                || !(graph.type(name) instanceof ValueType.Sequence sequence)
                || !(sequence.element() instanceof ValueType.Tensor element)) return null;
        if (base.size() == 0 && insertions == 1) return new Members(count, ignored -> {
            graph.validate(name);
            return edits.getFirst().inserted();
        }, base.mapDepth(), null);

        // Replay IDs without evaluating member values. Native edits validate each index
        // at the replacement point before the selected member is evaluated.
        var inserted = new ArrayList<String>(insertions);
        String ids = ids(base.size(), graph);
        for (var edit : edits) {
            String id = null;
            if (edit.inserted() != null) {
                id = scalar(base.size() + inserted.size(), graph);
                inserted.add(edit.inserted());
            }
            ids = graph.editSequence(ids, id, edit.selector());
        }
        var selection = new Selection(ids, base.size() + insertions,
                i -> i < base.size() ? base.at().apply(i) : inserted.get(i - base.size()));
        var slots = new HashMap<Integer, String>();
        return new Members(count, index -> slots.computeIfAbsent(index, i -> {
            var output = graph.fresh();
            select(selection, scalar(i, graph), output, element, graph);
            return output;
        }), base.mapDepth(), selection);
    }

    private static String ids(int count, OnnxGradientRouting graph) {
        var ids = graph.spliceDiscrete(List.of(), _ -> Tensor.iota(Shape.of(count), 0, DataType.INT64));
        return graph.splitSequence(ids, "", 0, false);
    }

    private static void select(Selection selection, String index, String output, ValueType.Tensor element,
                               OnnxGradientRouting graph) {
        String id = graph.fresh();
        graph.selectSequence(selection.ids(), index, id, true);
        var resultType = element.descriptor().withShape(Shape.unranked());
        var bodies = new ArrayList<OnnxImport.MemberKernel>(selection.count());
        var dependencies = new LinkedHashSet<String>();
        dependencies.add(id);
        for (int i = 0; i < selection.count(); i++) {
            var body = memberKernel(selection.at().apply(i), resultType, graph);
            dependencies.addAll(body.captures());
            bodies.add(body);
        }
        var names = List.copyOf(dependencies);
        graph.spliceRegion(names, List.of(output), (values, regions) -> {
            var lexical = scope(names, values);
            var candidates = new ArrayList<SequenceAdjoints.Member>(bodies.size());
            for (var body : bodies) candidates.add(regions.decodeMember(body, lexical));
            return List.of(SequenceAdjoints.selectMember(values.getFirst(), candidates));
        });
    }

    static Map<String, Tensor> scope(List<String> names, List<Tensor> values) {
        var lexical = new HashMap<String, Tensor>(names.size());
        for (int i = 0; i < names.size(); i++) lexical.put(names.get(i), values.get(i));
        return lexical;
    }

    static OnnxImport.MemberKernel memberKernel(String member, TensorDescriptor type, OnnxGradientRouting graph) {
        var body = new OnnxImport.TensorSchedule.Builder();
        var result = localize(member, body, graph);
        return OnnxImport.MemberKernel.close(body.build(), result, type);
    }

    private record Visit(String name, MemberDefinition complete) {}

    private record MemberDefinition(Object identity, OnnxImport.NativeInvocation invocation) {}

    // A capture of a precomputed member alone would send a numerical zero through its
    // unselected pullback. Place its dense dependency cone inside the lazy branch instead.
    private static String localize(String member, OnnxImport.TensorSchedule.Builder body, OnnxGradientRouting graph) {
        var pending = new ArrayDeque<Visit>();
        pending.push(new Visit(member, null));
        var members = new IdentityHashMap<Object, OnnxImport.NativeInvocation>();
        var localSources = new HashMap<String, Object>();
        var ordered = new ArrayList<MemberDefinition>();
        while (!pending.isEmpty()) {
            var visit = pending.pop();
            if (visit.complete() != null) {
                ordered.add(visit.complete());
                continue;
            }
            if (localSources.containsKey(visit.name())) continue;
            var source = graph.producer(visit.name());
            var invocation = source == null ? graph.nativeProducer(visit.name()) : members.get(source);
            if (source != null && invocation == null) invocation = graph.retainedMember(source);
            if (invocation != null && !invocation.outputs().contains(visit.name())) invocation = null;
            if (source != null && invocation == null) {
                var literal = graph.retainedLiteral(source);
                if (literal != null) {
                    invocation = new OnnxImport.NativeInvocation(List.of(), source.getOutputList(), new OnnxImport.LiteralPlan(literal));
                } else if (denseWireMember(source, graph)) {
                    throw new IllegalArgumentException("Gradient cannot localize sequence member " + member
                            + ": no retained native plan for " + source.getOpType() + " producing " + visit.name());
                }
            }
            Object identity = source == null ? invocation : source;
            boolean local = invocation != null && denseMember(invocation.inputs(), invocation.outputs(), graph);
            localSources.put(visit.name(), local ? identity : null);
            if (!local || members.putIfAbsent(identity, invocation) != null) continue;
            pending.push(new Visit(visit.name(), new MemberDefinition(identity, invocation)));
            for (var input : invocation.inputs()) if (!input.isEmpty()) pending.push(new Visit(input, null));
        }
        var local = new HashMap<String, String>();
        for (var definition : ordered) {
            var names = definition.invocation().outputs();
            var outputs = names.stream().map(name -> name.isEmpty() ? name : graph.fresh()).toList();
            body.add(graph.rebindInvocation(definition.invocation(), local, outputs));
            for (int i = 0; i < outputs.size(); i++) {
                String name = names.get(i);
                if (localSources.get(name) == definition.identity()) local.put(name, outputs.get(i));
            }
        }
        return local.getOrDefault(member, member);
    }

    private static boolean denseWireMember(NodeProto node, OnnxGradientRouting graph) {
        if (OnnxStructuredImport.usesStructuredValues(node) || OnnxGradient.matches(node)
                || OnnxStructuredImport.stochastic(node)) return false;
        var inputs = new LinkedHashSet<String>();
        OnnxImport.addNodeReferences(node, inputs);
        return denseMember(inputs, node.getOutputList(), graph);
    }

    private static boolean denseMember(Iterable<String> inputs, List<String> outputs, OnnxGradientRouting graph) {
        for (var input : inputs) if (hostType(graph.type(input))) return false;
        for (var output : outputs) if (hostType(graph.type(output))) return false;
        return true;
    }

    private static boolean hostType(ValueType type) {
        return type != null && !(type instanceof ValueType.Tensor);
    }

    private static Members split(Builtin node, OnnxGradientRouting graph) {
        String input = node.inputs().getFirst();
        var type = stableType(input, graph);
        if (!(type instanceof ValueType.Tensor tensor)) return null;
        var shape = tensor.descriptor().shape();
        if (!shape.isRanked()) return null;
        long rawAxis = node.axis();
        long axis = rawAxis < 0 ? rawAxis + shape.rank() : rawAxis;
        if (axis < 0 || axis >= shape.rank() || !(shape.dimension((int) axis) instanceof StaticDimension extent)) return null;
        String sizes = argument(node, 1);
        boolean squeeze = sizes.isEmpty() && !node.flag();
        if (!sizes.isEmpty()) {
            long[] chunks = graph.vectorIndex(sizes);
            if (chunks != null) {
                var offsets = new long[chunks.length + 1];
                for (int i = 0; i < chunks.length; i++) {
                    if (chunks[i] < 0 || chunks[i] > extent.size() - offsets[i]) return null;
                    offsets[i + 1] = offsets[i] + chunks[i];
                }
                if (offsets[chunks.length] != extent.size()) return null;
                return new Members(chunks.length, i -> slice(input, axis, offsets[i], offsets[i + 1], extent.size(), false, graph));
            }
        }
        var size = sizes.isEmpty() ? OptionalLong.of(1) : graph.scalarIndex(sizes);
        if (size.isEmpty() || size.getAsLong() <= 0) return null;
        long width = size.getAsLong();
        long count = extent.size() / width + (extent.size() % width == 0 ? 0 : 1);
        if (count > Integer.MAX_VALUE) return null;
        return new Members((int) count, i -> {
            long start = i * width;
            return slice(input, axis, start, start + Math.min(width, extent.size() - start), extent.size(), squeeze, graph);
        });
    }

    private static ValueType stableType(String name, OnnxGradientRouting graph) {
        while (true) {
            var type = graph.stableType(name);
            if (type != null) return type;
            var node = graph.producer(name);
            if (node == null || !node.getDomain().isEmpty() || !node.getOpType().equals("Identity")) return null;
            name = node.getInput(0);
        }
    }

    private static String slice(String input, long axis, long start, long end, long extent, boolean squeeze,
                                OnnxGradientRouting graph) {
        if (start == 0 && end == extent && !squeeze) return input;
        int selected = Math.toIntExact(axis);
        var name = graph.fresh();
        if (squeeze) {
            graph.splice(List.of(input), List.of(name),
                    operands -> List.of(operands.getFirst().select(selected, start)));
        } else {
            long length = end - start;
            var spec = new SliceSpec(List.of(length == 0 ? 0L : start), List.of(length), List.of(selected), List.of(1L));
            graph.splice(List.of(input), List.of(name),
                    operands -> List.of(TransformOps.slice(operands.getFirst(), spec)));
        }
        return name;
    }

    private static Members mapped(NodeProto map, String output, OnnxGradientRouting graph, Map<String, Members> known,
                                  int depth) {
        var plan = mapPlan(map, output, graph);
        if (plan == null) return null;
        var sources = new HashMap<String, Members>();
        int count = -1;
        int maximumInputDepth = 0;
        for (var input : map.getInputList()) if (denseSequence(graph.type(input))) {
            var elements = members(input, graph, known, depth);
            if (elements == null || count >= 0 && count != elements.size()) return null;
            sources.put(input, elements);
            count = elements.size();
            maximumInputDepth = Math.max(maximumInputDepth, elements.mapDepth());
        }
        if (maximumInputDepth == MAX_MAP_DEPTH) return null;
        var rows = new HashMap<Integer, String>();
        return new Members(count, index -> rows.computeIfAbsent(index, row ->
                plan.emit(input -> sources.get(input).at().apply(row), graph)), maximumInputDepth + 1, null);
    }

    static boolean mappedRow(NodeProto map, String output, String selected, OnnxGradientRouting graph,
                             Function<String, String> member) {
        var plan = mapPlan(map, output, graph);
        return plan != null && identity(plan.emit(member, graph), selected, graph);
    }

    private static MapPlan mapPlan(NodeProto map, String output, OnnxGradientRouting graph) {
        var typed = graph.sequenceMap(map);
        if (typed == null || typed.stochastic()) return null;
        var instruction = typed.map();
        int column = instruction.outputs().stream().map(port -> port.name()).toList().indexOf(output);
        if (column < 0) return null;
        var body = instruction.body();
        var projection = new Block(body.inputs(), body.steps(), List.of(body.outputs().get(column)));
        var row = StructuredAdjoints.packedSequenceRow(projection,
                name -> graph.type(name) instanceof ValueType.Tensor tensor ? tensor : null, List::of).orElse(null);
        if (row == null) return null;
        var arguments = new ArrayList<Argument>();
        for (var input : instruction.inputs()) {
            var type = graph.type(input);
            if (!(type instanceof ValueType.Tensor) && !denseSequence(type)) return null;
            arguments.add(new Argument(input, denseSequence(type)));
        }
        return new MapPlan(output, List.copyOf(arguments), row, graph.replayState(map, row));
    }

    private record MapPlan(String output, List<Argument> arguments, StructuredAdjoints.DenseRow row, List<String> state) {
        String emit(Function<String, String> member, OnnxGradientRouting graph) {
            // Validate row agreement at the replacement point even when only one row is needed here.
            graph.validate(output);
            var inputs = new ArrayList<String>(arguments.size() + row.captures().size() + state.size());
            for (var argument : arguments) inputs.add(argument.sequence() ? member.apply(argument.input()) : argument.input());
            inputs.addAll(row.captures());
            inputs.addAll(state);
            var result = graph.fresh();
            graph.splice(inputs, List.of(result), operands ->
                    TensorExpressions.inline(row.bind(operands.stream().map(Tensor::descriptor).toList()), operands));
            return result;
        }
    }

    private record Argument(String input, boolean sequence) {}

    private static boolean denseSequence(ValueType type) {
        return type instanceof ValueType.Sequence sequence && sequence.element() instanceof ValueType.Tensor;
    }

    // Only immutable literals can fix a position independently of the Gradient evaluation point.
    private static OptionalLong positionIndex(String name, OnnxGradientRouting graph) {
        var scalar = graph.scalarIndex(name);
        if (scalar.isPresent()) return scalar;
        var vector = graph.vectorIndex(name);
        return vector != null && vector.length == 1 ? OptionalLong.of(vector[0]) : OptionalLong.empty();
    }

    private static int position(long index, int size, boolean insert) {
        long at = index < 0 ? index + size : index;
        return at >= 0 && (insert ? at <= size : at < size) ? (int) at : -1;
    }

    private static String argument(Builtin node, int index) {
        return index < node.inputs().size() ? node.inputs().get(index) : "";
    }

    private static String scalar(long value, OnnxGradientRouting graph) {
        return graph.spliceDiscrete(List.of(), _ -> Tensor.scalar(ScalarValue.int64(value)));
    }

    private static boolean identity(String input, String output, OnnxGradientRouting graph) {
        graph.splice(List.of(input), List.of(output), List::copyOf);
        return true;
    }
}
