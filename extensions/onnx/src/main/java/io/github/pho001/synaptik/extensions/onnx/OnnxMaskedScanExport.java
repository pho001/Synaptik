package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphScanActivity;
import io.github.pho001.synaptik.graph.ir.GraphScanRows;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.NodeId;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.ReductionOperation;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.OptionalInt;
import java.util.Set;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;
import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.ScanActivityExport.BOOL;
import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.fillValue;
import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.integer;
import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.integers;
import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.publish;
import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.scalar;
import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.subgraph;
import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.unique;
import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.valueInfo;

/** Modern ONNX has no lengths operand. A time Scan executes a lazy, independent step per row. */
final class OnnxMaskedScanExport {
    private static final TensorDescriptor INT64 = new TensorDescriptor(DataType.INT64, Shape.scalar());
    private static final StaticDimension ONE = new StaticDimension(1);

    private OnnxMaskedScanExport() {}

    static NodeProto.Builder emit(GraphNode node, GraphOperation.Scan scan, Graph owner, String[] names, Set<String> taken,
                                  GraphProto.Builder outer, int opset, Set<ValueId> used) {
        var length = descriptor(owner, node.inputs().getLast());
        require(length.dataType() == DataType.INT64 && length.encodedDataType().isEmpty()
                        && length.shape().isRanked() && length.shape().rank() == 1,
                "Masked Scan valid lengths must be INT64[B]");
        int carries = scan.carryCount(), sequences = scan.sequenceCount();
        require(node.inputs().stream().noneMatch(id -> "".equals(names[id.value()])),
                "Masked Scan export does not support implicit RNG state");
        var stream = node.inputs().get(carries);
        var timeShape = descriptor(owner, stream).shape();
        require(timeShape.isRanked() && timeShape.rank() > 0, "Masked Scan export requires a ranked time stream");
        var time = timeShape.dimension(0).staticSize();
        var plan = plan(scan, length.shape().dimension(0), node, used);
        int channels = plan.activity() == null ? 0 : plan.activity().channelCount();
        var inputs = new ArrayList<String>();
        var outputs = new ArrayList<String>();
        var body = GraphProto.newBuilder().setName(unique(taken, "masked_scan_time"));
        var formals = new String[plan.inputs().size()];
        for (int i = 0; i < carries; i++) {
            inputs.add(names[node.inputs().get(i).value()]);
            outputs.add(names[node.outputs().get(i).value()]);
            formals[i] = input(body, taken, "time_carry", plan.inputs().get(i).descriptor());
        }
        var lengths = names[node.inputs().getLast().value()];
        String maximum = time.isPresent() ? scalar(outer, taken, "maximum_length", ScalarValue.int64(time.getAsLong()))
                : OnnxNativeScan.scalarExtent(outer, taken, names[stream.value()], 0);
        String validated = OnnxNativeScan.lengthWitness(outer, taken, opset, length, lengths, maximum);
        var presence = new ArrayList<String>(channels);
        var presenceType = BOOL.withShape(length.shape());
        if (channels > 0) {
            String shape = op(outer, taken, "Shape", lengths);
            String[] initial = new String[2];
            for (boolean present : plan.activity().initialPresence()) {
                int bit = present ? 1 : 0;
                if (initial[bit] == null)
                    initial[bit] = op(outer, taken, "Expand", scalar(outer, taken, "initial_presence", ScalarValue.bool(present)), shape);
                inputs.add(initial[bit]);
                outputs.add(unique(taken, "final_presence"));
                presence.add(input(body, taken, "time_presence", presenceType));
            }
        }
        var first = scan.reverse() && time.isEmpty()
                ? op(outer, taken, "Sub", maximum, scalar(outer, taken, "one", ScalarValue.int64(1)))
                : scalar(outer, taken, "first_time", ScalarValue.int64(scan.reverse() ? time.orElseThrow() - 1 : 0));
        // The initial carry is evaluated even if no time step reads the captured lengths.
        inputs.add(op(outer, taken, "Add", first, validated));
        outputs.add(unique(taken, "final_time"));
        String coordinate = input(body, taken, "time_coordinate", INT64);
        for (int i = carries; i < formals.length; i++) {
            var name = names[node.inputs().get(i).value()];
            if (i < carries + sequences) {
                inputs.add(name);
                formals[i] = input(body, taken, "time_slice", plan.inputs().get(i).descriptor());
            } else {
                formals[i] = name;
            }
        }
        var row = rows(plan, node, lengths, coordinate, formals, presence, taken, opset, body);
        for (int i = 0; i < scan.rowCarryCount(); i++)
            publish(body, taken, row.values().get(i), plan.outputs().get(i).descriptor());
        if (!plan.accumulators().isEmpty()) {
            var masks = new RowMasks(body, taken, plan.activity(), presence, op(body, taken, "Less", coordinate, lengths));
            for (var accumulator : plan.accumulators()) {
                String updated = accumulate(accumulator, row.values().get(accumulator.contributor()), formals[accumulator.slot()],
                        masks, node);
                publish(body, taken, updated, accumulator.type());
            }
        }
        for (String next : row.presence()) publish(body, taken, next, presenceType);
        String step = scalar(body, taken, "time_step", ScalarValue.int64(1));
        publish(body, taken, op(body, taken, scan.reverse() ? "Sub" : "Add", coordinate, step), INT64);
        int histories = 0;
        for (int i = scan.rowCarryCount(); i < plan.outputs().size(); i++) {
            var result = plan.outputs().get(i);
            if (result.slot() < 0) continue; // Internal row contributions are consumed within this time step.
            outputs.add(names[node.outputs().get(result.slot()).value()]);
            String value = row.values().get(i);
            // Each active row observed the same saved scalar decision. Inactive
            // rows contribute false, so an entirely inactive step saves false.
            if (result.axis() < 0) value = anyRows(body, taken, value);
            publish(body, taken, value, result.descriptor());
            histories++;
        }
        return OnnxNativeScan.modern(inputs, outputs, body.build(), sequences, Collections.nCopies(sequences, 0),
                Collections.nCopies(sequences, scan.reverse()), Collections.nCopies(histories, 0),
                Collections.nCopies(histories, scan.reverse()));
    }

    private record Rows(List<String> values, List<String> presence) {}

    private static Rows rows(Plan plan, GraphNode node, String lengths, String coordinate, String[] formals,
                             List<String> presence, Set<String> taken, int opset, GraphProto.Builder timeBody) {
        var row = GraphProto.newBuilder().setName(unique(taken, "masked_scan_row"));
        var inputs = new ArrayList<String>();
        var axes = new ArrayList<Integer>();
        var args = formals.clone();
        for (int i = 0; i < args.length; i++) {
            var formal = plan.inputs().get(i);
            if (formal.axis() < 0) continue;
            inputs.add(formals[i]);
            axes.add(formal.axis());
            args[i] = input(row, taken, "row_slice", remove(formal.descriptor(), formal.axis()));
        }
        inputs.add(lengths);
        axes.add(0);
        String limit = input(row, taken, "row_length", INT64);
        var bits = new ArrayList<String>(presence.size());
        for (String channel : presence) {
            inputs.add(channel);
            axes.add(0);
            bits.add(input(row, taken, "row_presence", BOOL));
        }

        var active = GraphProto.newBuilder().setName(unique(taken, "active_row"));
        var inactive = GraphProto.newBuilder().setName(unique(taken, "inactive_row"));
        var names = new String[plan.graph().values().size()];
        for (int i = 0; i < args.length; i++) {
            var formal = plan.inputs().get(i);
            if (formal.value() != null) {
                names[formal.value().value()] = formal.axis() < 0 ? args[i]
                        : op(active, taken, "Unsqueeze", args[i], integers(active, taken, node, new long[]{formal.axis()}));
            }
        }
        var activity = plan.activity() == null ? null : new OnnxExport.ScanActivityExport(plan.activity(), active, taken);
        if (activity != null) activity.bindPresence(bits);
        OnnxExport.emitNodes(plan.graph(), names, taken, active, opset, plan.graph().outputs(), Map.of(), activity);

        var choice = NodeProto.newBuilder().setOpType("If").addInput(op(row, taken, "Less", coordinate, limit));
        var outputAxes = new ArrayList<Integer>();
        var outputs = new ArrayList<String>();
        var nextPresence = new ArrayList<String>(bits.size());
        for (var member : plan.outputs()) {
            int axis = member.axis();
            var type = axis < 0 ? member.descriptor() : remove(member.descriptor(), axis);
            String value = names[member.value().value()];
            if (member.slot() >= 0 && member.slot() < bits.size()) {
                var descriptor = descriptor(plan.graph(), member.value());
                requirePlainZero(descriptor);
                String present = activity.scope(plan.activity().nextCarryScopes().get(member.slot()));
                value = activity.select(value, present, descriptor);
            }
            if (axis >= 0)
                value = op(active, taken, "Squeeze", value, integers(active, taken, node, new long[]{axis}));
            publish(active, taken, value, type);
            String fallback = member.slot() >= 0 && member.slot() < plan.rowCarries()
                    ? args[member.slot()] : zero(inactive, taken, node, type);
            publish(inactive, taken, fallback, type);
            publishChoice(row, taken, choice, type, Math.max(0, axis), outputAxes, outputs);
        }
        for (int i = 0; i < bits.size(); i++) {
            publish(active, taken, activity.scope(plan.activity().nextCarryScopes().get(i)), BOOL);
            publish(inactive, taken, bits.get(i), BOOL);
            publishChoice(row, taken, choice, BOOL, 0, outputAxes, nextPresence);
        }
        row.addNode(choice.addAttribute(subgraph("then_branch", active)).addAttribute(subgraph("else_branch", inactive)));
        var scanOutputs = new ArrayList<String>(outputAxes.size());
        scanOutputs.addAll(outputs);
        scanOutputs.addAll(nextPresence);
        timeBody.addNode(OnnxNativeScan.modern(inputs, scanOutputs, row.build(), inputs.size(), axes,
                Collections.nCopies(inputs.size(), false), outputAxes, Collections.nCopies(outputAxes.size(), false)));
        return new Rows(outputs, nextPresence);
    }

    private static void publishChoice(GraphProto.Builder body, Set<String> taken, NodeProto.Builder choice,
                                      TensorDescriptor type, int axis, List<Integer> axes, List<String> outputs) {
        String value = unique(taken, "selected_row");
        choice.addOutput(value);
        body.addOutput(valueInfo(value, type));
        axes.add(axis);
        outputs.add(unique(taken, "stacked_row"));
    }

    private record Member(int slot, ValueId value, TensorDescriptor descriptor, int axis) {}
    private record Plan(Graph graph, int rowCarries, List<Member> inputs, List<Member> outputs, GraphScanActivity activity,
                        List<Accumulator> accumulators) {}

    private record Accumulator(int slot, int contributor, int rowAxis, int rank, TensorDescriptor type,
                               List<Integer> axes, boolean keepDimensions, boolean reshape,
                               List<Integer> reductionScope, List<Integer> updateScope) {}

    private static Plan plan(GraphOperation.Scan scan, Dimension batch, GraphNode outer, Set<ValueId> used) {
        var body = scan.body();
        var graph = body.graph();
        int rowCarries = scan.rowCarryCount();
        var rules = scan.activity().orElse(null);
        var proof = GraphScanRows.independent(scan, batch, i -> used.contains(outer.outputs().get(body.results().size() + i)));
        var values = new ArrayList<GraphValue>();
        var loweredNodes = new ArrayList<GraphNode>();
        var loweredIds = new ValueId[graph.values().size()];
        var nodeIds = new NodeId[graph.nodes().size()];
        var inputs = new ArrayList<Member>();
        for (int i = 0; i < graph.inputs().size(); i++) {
            var id = graph.inputs().get(i);
            var type = descriptor(graph, id);
            var axis = proof.value(id).rowAxis();
            boolean live = proof.dependencies().uses(id);
            // Even an unused previous row carry is required as the inactive-row fallback.
            int row = live || i < rowCarries ? axis.orElse(-1) : -1;
            inputs.add(new Member(i, live ? define(values, loweredIds, id, singleton(type, axis)) : null, type, row));
        }
        for (var node : graph.nodes()) {
            if (!proof.dependencies().includes(node.id())) continue;
            var locals = new ArrayList<ValueId>(node.outputs().size());
            for (var id : node.outputs()) {
                var type = singleton(descriptor(graph, id), proof.value(id).rowAxis());
                locals.add(define(values, loweredIds, id, type));
            }
            var localInputs = node.inputs().stream().map(id -> loweredIds[id.value()]).toList();
            var id = new NodeId(loweredNodes.size());
            nodeIds[node.id().value()] = id;
            loweredNodes.add(new GraphNode(id, proof.singletonOperation(node.id()), localInputs, locals));
        }
        var outputs = new ArrayList<Member>();
        for (var output : proof.outputs()) {
            var id = output.value();
            outputs.add(new Member(output.slot(), loweredIds[id.value()], descriptor(graph, id), proof.value(id).rowAxis().orElse(-1)));
        }
        var accumulators = new ArrayList<Accumulator>(proof.accumulators().size());
        var contributors = new LinkedHashMap<ValueId, Integer>();
        for (var draft : proof.accumulators()) {
            var reduction = draft.reduction();
            var contributor = reduction.inputs().getFirst();
            var type = descriptor(graph, contributor);
            int axis = proof.value(contributor).rowAxis().orElseThrow();
            var accumulatorType = descriptor(graph, graph.inputs().get(draft.slot()));
            var reductionType = descriptor(graph, reduction.outputs().getFirst());
            var operation = ((GraphOperation.Primitive) reduction.operation()).operation();
            List<Integer> axes;
            boolean keepDimensions;
            boolean reshape;
            if (operation instanceof Operation.Sum sum) {
                axes = sum.axes();
                keepDimensions = sum.keepDimensions();
                reshape = false;
            } else if (operation instanceof ReductionOperation.Reduce sum) {
                axes = sum.axes();
                keepDimensions = sum.keepDimensions();
                reshape = false;
            } else {
                var source = type.shape();
                var target = reductionType.shape();
                int prefix = source.rank() - target.rank();
                axes = new ArrayList<>();
                for (int j = 0; j < source.rank(); j++) {
                    var expected = j < prefix ? ONE : target.dimension(j - prefix);
                    if (expected.equals(ONE) && !expected.equals(source.dimension(j))) axes.add(j);
                }
                keepDimensions = true;
                reshape = prefix > 0;
            }
            int offset = contributors.computeIfAbsent(contributor, id -> {
                outputs.add(new Member(-1, loweredIds[id.value()], type, axis));
                return outputs.size() - 1;
            });
            var reductionScope = rules == null ? null : rules.operations().get(reduction.id());
            var updateScope = rules == null ? null : rules.accumulators().get(draft.update().id());
            accumulators.add(new Accumulator(draft.slot(), offset, axis, type.shape().rank(), accumulatorType,
                    axes, keepDimensions, reshape, reductionScope, updateScope));
        }
        var lowered = new Graph(values, loweredNodes, inputs.stream().map(Member::value).filter(java.util.Objects::nonNull).toList(),
                outputs.stream().map(Member::value).distinct().toList());
        var activity = rules == null ? null : new GraphScanActivity(rules.channelCount(), rules.initialPresence(),
                rules.nextCarryScopes(), rules.emissionSeed(), remap(rules.operations(), nodeIds), remap(rules.merges(), nodeIds),
                remap(rules.accumulators(), nodeIds));
        return new Plan(lowered, rowCarries, inputs, outputs, activity, accumulators);
    }

    private static String accumulate(Accumulator accumulator, String contributions, String previous, RowMasks masks,
                                     GraphNode node) {
        var type = accumulator.type();
        requirePlainZero(type);
        var whenPresent = GraphProto.newBuilder().setName(unique(masks.taken, "accumulate_rows"));
        var whenAbsent = GraphProto.newBuilder().setName(unique(masks.taken, "preserve_accumulator"));
        if (!masks.allActive(accumulator.reductionScope())) {
            String predicate = masks.scope(accumulator.reductionScope());
            if (accumulator.rank() > 1) {
                var axes = new long[accumulator.rank() - 1];
                for (int i = 0, next = 0; i < accumulator.rank(); i++)
                    if (i != accumulator.rowAxis()) axes[next++] = i;
                predicate = op(whenPresent, masks.taken, "Unsqueeze", predicate, integers(whenPresent, masks.taken, node, axes));
            }
            contributions = op(whenPresent, masks.taken, "Where", predicate, contributions,
                    scalar(whenPresent, masks.taken, "absent_contribution", ScalarValue.zero(type.dataType())));
        }
        String combined = contributions;
        if (!accumulator.axes().isEmpty()) {
            combined = unique(masks.taken, "row_contribution_sum");
            whenPresent.addNode(NodeProto.newBuilder().setOpType("ReduceSum").addInput(contributions)
                    .addInput(integers(whenPresent, masks.taken, node, accumulator.axes().stream().mapToLong(Integer::longValue).toArray()))
                    .addAttribute(integer("keepdims", accumulator.keepDimensions() ? 1 : 0)).addOutput(combined));
        }
        if (accumulator.reshape()) {
            String reshaped = unique(masks.taken, "shared_contribution");
            whenPresent.addNode(NodeProto.newBuilder().setOpType("Reshape").addInput(combined)
                    .addInput(integers(whenPresent, masks.taken, node, type.shape().toLongArray()))
                    .addAttribute(integer("allowzero", 1)).addOutput(reshaped));
            combined = reshaped;
        }
        publish(whenPresent, masks.taken, op(whenPresent, masks.taken, "Add", previous, combined), type);
        publish(whenAbsent, masks.taken, previous, type);
        var updated = unique(masks.taken, "updated_accumulator");
        masks.graph.addNode(NodeProto.newBuilder().setOpType("If").addInput(masks.any(accumulator.updateScope())).addOutput(updated)
                .addAttribute(subgraph("then_branch", whenPresent)).addAttribute(subgraph("else_branch", whenAbsent)));
        return updated;
    }

    private static final class RowMasks {
        private final GraphProto.Builder graph;
        private final Set<String> taken;
        private final GraphScanActivity rules;
        private final List<String> presence;
        private final String active;
        private final Map<List<Integer>, String> scopes = new LinkedHashMap<>();
        private final Map<String, String> any = new LinkedHashMap<>();

        RowMasks(GraphProto.Builder graph, Set<String> taken, GraphScanActivity rules, List<String> presence, String active) {
            this.graph = graph;
            this.taken = taken;
            this.rules = rules;
            this.presence = presence;
            this.active = active;
        }

        boolean allActive(List<Integer> roots) {
            return roots == null || rules.emissionSeed() && roots.contains(rules.channelCount());
        }

        String scope(List<Integer> roots) {
            if (allActive(roots)) return active;
            return scopes.computeIfAbsent(roots, key -> {
                String value = null;
                for (int root : key) {
                    if (root == presence.size()) continue;
                    value = value == null ? presence.get(root) : op(graph, taken, "Or", value, presence.get(root));
                }
                if (value == null) value = scalar(graph, taken, "absent_scope", ScalarValue.bool(false));
                return op(graph, taken, "And", active, value);
            });
        }

        String any(List<Integer> roots) {
            return any.computeIfAbsent(scope(roots), value -> anyRows(graph, taken, value));
        }
    }

    private static <T> Map<NodeId, T> remap(Map<NodeId, T> entries, NodeId[] ids) {
        var result = new LinkedHashMap<NodeId, T>();
        entries.forEach((id, rule) -> {
            var lowered = ids[id.value()];
            if (lowered != null) result.put(lowered, rule);
        });
        return result;
    }

    private static ValueId define(List<GraphValue> values, ValueId[] ids, ValueId old, TensorDescriptor type) {
        var id = new ValueId(values.size());
        values.add(new GraphValue(id, type));
        return ids[old.value()] = id;
    }

    private static TensorDescriptor singleton(TensorDescriptor type, OptionalInt axis) {
        if (axis.isEmpty()) return type;
        var dimensions = new ArrayList<>(type.shape().dimensions());
        dimensions.set(axis.getAsInt(), ONE);
        return type.withShape(Shape.ofDimensions(dimensions.toArray(Dimension[]::new)));
    }

    private static TensorDescriptor remove(TensorDescriptor type, int axis) {
        var dimensions = new ArrayList<>(type.shape().dimensions());
        dimensions.remove(axis);
        return type.withShape(Shape.ofDimensions(dimensions.toArray(Dimension[]::new)));
    }

    private static TensorDescriptor descriptor(Graph graph, ValueId id) {
        return graph.value(id).descriptor();
    }

    private static String anyRows(GraphProto.Builder graph, Set<String> taken, String value) {
        String count = unique(taken, "present_rows");
        graph.addNode(NodeProto.newBuilder().setOpType("ReduceSum").addInput(castInt64(graph, taken, value)).addOutput(count)
                .addAttribute(integer("keepdims", 0)));
        return op(graph, taken, "Greater", count, scalar(graph, taken, "no_rows", ScalarValue.int64(0)));
    }

    private static String castInt64(GraphProto.Builder graph, Set<String> taken, String value) {
        String result = unique(taken, "masked_int64");
        graph.addNode(NodeProto.newBuilder().setOpType("Cast").addInput(value).addOutput(result)
                .addAttribute(integer("to", OnnxTensor.INT64.number)));
        return result;
    }

    private static String zero(GraphProto.Builder graph, Set<String> taken, GraphNode node, TensorDescriptor type) {
        requirePlainZero(type);
        var value = ScalarValue.zero(type.dataType());
        if (type.shape().rank() == 0) return scalar(graph, taken, "inactive_zero", value);
        String output = unique(taken, "inactive_zeros");
        graph.addNode(NodeProto.newBuilder().setOpType("ConstantOfShape")
                .addInput(integers(graph, taken, node, type.shape().toLongArray())).addOutput(output).addAttribute(fillValue(value)));
        return output;
    }

    private static void requirePlainZero(TensorDescriptor type) {
        require(type.encodedDataType().isEmpty() && type.narrowInteger().isEmpty(),
                "Masked Scan export does not support zeroing an encoded or narrow tensor");
    }

    private static String input(GraphProto.Builder graph, Set<String> taken, String label, TensorDescriptor type) {
        String name = unique(taken, label);
        graph.addInput(valueInfo(name, type));
        return name;
    }

    private static String op(GraphProto.Builder graph, Set<String> taken, String op, String... inputs) {
        String output = unique(taken, "masked_" + op.toLowerCase(java.util.Locale.ROOT));
        graph.addNode(NodeProto.newBuilder().setOpType(op).addAllInput(List.of(inputs)).addOutput(output));
        return output;
    }
}
