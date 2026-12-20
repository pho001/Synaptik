package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelProgram;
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
import io.github.pho001.synaptik.graph.specialization.ShapeValues;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.BitSet;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.Set;
import java.util.UUID;

/** Adds logical block boundaries to the completed public graph. The inference graph has no aliases. */
final class OnnxAuthoring {
    private static final Set<String> CONTROL = Set.of("If", "Loop", "Scan");
    private static final Set<String> COMPOSITE = Set.of("STFT", "DepthToSpace", "SpaceToDepth");
    private static final Set<String> NORMALIZATIONS = Set.of("BatchNormalization", "GroupNormalization",
            "InstanceNormalization", "LayerNormalization", "RMSNormalization");
    private static final Set<String> SPATIAL = Set.of("Conv", "ConvTranspose", "MaxPool", "AveragePool",
            "GlobalMaxPool", "GlobalAveragePool");
    private static final Set<String> ARITHMETIC = Set.of("Add", "Sub", "Mul", "Div", "Pow");
    private static final Set<String> TRANSFORMS = Set.of("Reshape", "Slice", "Squeeze", "Unsqueeze");
    private final Graph graph;
    private final AuthoredPorts ports;
    private final List<GraphValue> values;
    private final List<GraphNode> nodes = new ArrayList<>();
    private final List<ModelStructure> uses = new ArrayList<>();
    private final Map<ValueId, String> state = new HashMap<>();
    private final Map<String, Model.StateSlot> slots = new LinkedHashMap<>();
    private final BitSet emitted = new BitSet();

    private OnnxAuthoring(StatefulGraph inference, Graph graph) {
        this.graph = graph;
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
                        && switch (node.getOpType()) {
                            case "Gemm", "Relu", "Sigmoid", "Tanh", "Gelu", "Elu", "LeakyRelu", "Softplus", "Exp", "Log",
                                    "Softmax", "LogSoftmax", "Cast", "Identity", "Dropout", "Concat", "Gather", "TopK", "Clip" -> true;
                            default -> TRANSFORMS.contains(node.getOpType()) || ARITHMETIC.contains(node.getOpType())
                                    || SPATIAL.contains(node.getOpType()) || NORMALIZATIONS.contains(node.getOpType())
                                    || OnnxRecurrent.Kind.supports(node.getOpType()) || CONTROL.contains(node.getOpType())
                                    || COMPOSITE.contains(node.getOpType());
                        });
    }

    static ModelArtifact finish(ModelArtifact imported, List<NodeProto> instructions, Map<String, Tensor> tensors,
                                Map<Tensor, ValueId> captured, Map<NodeProto, OnnxImport.NativeInvocation> plans,
                                Map<String, OnnxTensor.Literal> literals, ShapeValues shapes, Graph graph) {
        var program = imported.program();
        if (program.inputNames().isEmpty() || !replayable(graph)) return imported;
        var author = new OnnxAuthoring(program.inference(), graph);
        for (var node : instructions) {
            String name = node.getName().isBlank() ? node.getOpType() + "/" + author.uses.size() : node.getName();
            var plan = plans.get(node);
            List<String> operands = node.getInputList();
            if (node.getOpType().equals("Dropout")) {
                if (plan == null || !(plan.operation() instanceof OnnxImport.InferenceDropoutPlan drop)
                        || drop.probability() == null || drop.mask() && captured.containsKey(tensors.get(node.getOutput(1))))
                    return imported;
                operands = operands.subList(0, 1);
            }
            if (node.getOpType().equals("TopK")) {
                if (!(plan.operation() instanceof OnnxImport.TopKPlan top) || top.fixed() <= 0) return imported;
                operands = operands.subList(0, 1);
            }
            if (TRANSFORMS.contains(node.getOpType())) {
                var input = captured.get(tensors.get(operands.getFirst()));
                var result = captured.get(tensors.get(node.getOutput(0)));
                if (input == null || result == null || !author.transform(name, input, result, node, plan, literals)) return imported;
                continue;
            }
            boolean control = CONTROL.contains(node.getOpType());
            if (control) {
                // Only outer captures cross the boundary. Local constants and region ports stay in their graph.
                var captures = new java.util.LinkedHashSet<String>();
                for (var body : OnnxImport.subgraphs(node)) captures.addAll(OnnxImport.freeNames(body));
                // An explicit carry and a lexical capture are independent connections, even for the same value.
                if (!java.util.Collections.disjoint(captures, operands)) return imported;
                operands = new ArrayList<>(operands);
                operands.addAll(captures);
            }
            if (node.getOpType().equals("STFT")) {
                var transform = (OnnxShortTimeFourier.Plan) plan.operation();
                var attrs = new LinkedHashMap<String, String>();
                attrs.put("onesided", Boolean.toString(transform.onesided()));
                var roles = List.of("signal", "frameStep", "window", "frameLength");
                var names = new ArrayList<>(operands);
                var inputs = new ArrayList<ValueId>();
                for (int i = 0; i < operands.size(); i++) {
                    if (operands.get(i).isEmpty()) continue;
                    var value = tensors.get(operands.get(i));
                    var id = captured.get(value);
                    var fixed = i == 1 || i == 3 ? shapes.scalar(value) : null;
                    if (fixed != null && fixed.symbolic() == null) {
                        // A sibling may still use the original scalar. A symbolic frame count can also
                        // retain the raw length for a range check that cannot be rewired independently.
                        if (i == 3 && id != null && !tensors.get(operands.getFirst()).descriptor()
                                .shape().dimension(1).isStatic()) return imported;
                        attrs.put(roles.get(i), Long.toString(fixed.literal()));
                        names.set(i, "");
                    } else inputs.add(id);
                }
                var result = captured.get(tensors.get(node.getOutput(0)));
                if (result == null || !author.verifiedPorts(inputs, List.of(result))) return imported;
                author.block(node, name, "STFT", inputs, roles, List.of(result), List.of("spectrum"), attrs, names);
                continue;
            }
            var inputs = operands.stream().filter(port -> !port.isEmpty())
                    .map(port -> captured.get(tensors.get(port))).toList();
            if (SPATIAL.contains(node.getOpType()) || NORMALIZATIONS.contains(node.getOpType())
                    || OnnxRecurrent.Kind.supports(node.getOpType()) || control || COMPOSITE.contains(node.getOpType())) {
                var results = node.getOutputList().stream().filter(port -> !port.isEmpty())
                        .map(port -> captured.get(tensors.get(port))).toList();
                if (!author.verifiedPorts(inputs, results)) return imported;
                if (control) {
                    var roles = new ArrayList<String>();
                    for (int i = 0; i < operands.size(); i++)
                        roles.add(i < node.getInputCount() ? "input/" + i : "capture/" + (i - node.getInputCount()));
                    var outputs = new ArrayList<String>();
                    for (int i = 0; i < results.size(); i++) outputs.add("output/" + i);
                    author.block(node, name, "Region" + node.getOpType(), inputs, roles, results, outputs, Map.of(), operands);
                    continue;
                }
                if (plan.operation() instanceof OnnxShapeTransforms.Rearrange image) {
                    author.block(node, name, node.getOpType(), inputs, List.of("data"), results, List.of("output"),
                            Map.of("blockSize", Long.toString(image.size()), "packing", image.packing().name()));
                    continue;
                }
                if (plan.operation() instanceof OnnxRecurrent.Plan scan) {
                    var options = scan.options();
                    // The operands still carry packed gates. Do not describe them as native cell parameters.
                    var attrs = new LinkedHashMap<String, String>();
                    attrs.put("layout", options.layout().name());
                    attrs.put("direction", options.direction().name());
                    attrs.put("gatePermutation", scan.kind().gates.toString());
                    if (Float.isFinite(options.clip())) attrs.put("clip", Float.toString(options.clip()));
                    if (scan.hidden() > 0) attrs.put("hiddenSize", Long.toString(scan.hidden()));
                    author.block(node, name, "Packed" + scan.kind(), inputs,
                            List.of("data", "inputWeights", "recurrentWeights", "bias", "lengths",
                                    "initialHidden", "initialCell", "peepholes"),
                            results, List.of("sequence", "finalHidden", "finalCell"), attrs);
                    continue;
                }
                if (NORMALIZATIONS.contains(node.getOpType())) {
                    author.normalization(node, name, inputs, results, plan);
                    continue;
                }
                var convolution = node.getOpType().startsWith("Conv");
                // Native ConvTranspose has a different stride recipe and requires a data inlet.
                    var kind = node.getOpType().equals("ConvTranspose") ? "TransposedConvolution" : node.getOpType();
                    author.block(node, name, kind, inputs, convolution ? List.of("data", "weight", "bias") : List.of("data"),
                        results, List.of("values", "indices"), spatialOptions(plan));
                continue;
            }
            var output = captured.get(tensors.get(node.getOutput(0)));
            if (output == null || inputs.stream().anyMatch(Objects::isNull)
                    || author.descriptor(output).hasLogicalFormat() || author.descriptor(inputs.getFirst()).hasLogicalFormat())
                return imported;
            if (ARITHMETIC.contains(node.getOpType()) || node.getOpType().equals("Clip")) {
                if (!author.distinctInlets(inputs)) return imported;
                var roles = node.getOpType().equals("Clip") ? List.of("data", "lower", "upper") : List.of("left", "right");
                author.block(node, name, node.getOpType(), inputs, roles, List.of(output), List.of("output"), Map.of());
                continue;
            }
            if (node.getOpType().equals("Gather")) {
                var gather = (OnnxIndexing.Gather) plan.operation();
                if (gather.foldedIndices() || inputs.getFirst().equals(inputs.getLast())) return imported;
                author.block(node, name, "IndexedGather", inputs, List.of("data", "indices"), List.of(output),
                        List.of("output"), Map.of("axis", Integer.toString(gather.axis())));
                continue;
            }
            if (author.state.containsKey(inputs.getFirst())) return imported;
            if (node.getOpType().equals("Gemm")) {
                if (author.descriptor(output).dataType() != DataType.FLOAT32) return imported;
                if (!inputs.subList(1, inputs.size()).stream().allMatch(author.state::containsKey)) return imported;
                var gemm = (OnnxImport.GemmPlan) plan.operation();
                author.block(node, name, "Gemm", inputs, List.of("data", "weight", "bias"), List.of(output),
                        List.of("output"), Map.of("alpha", Float.toString(gemm.alpha()), "beta", Float.toString(gemm.beta()),
                                "transA", Boolean.toString(gemm.transA()), "transB", Boolean.toString(gemm.transB()),
                                "exactBias", Boolean.toString(gemm.exactBias())));
            } else if (node.getOpType().equals("TopK")) {
                var top = (OnnxImport.TopKPlan) plan.operation();
                var indices = captured.get(tensors.get(node.getOutput(1)));
                if (indices == null) return imported;
                author.block(node, name, "RankedSelection", inputs, List.of("data"), List.of(output, indices),
                        List.of("values", "indices"), Map.of("axis", Integer.toString(top.signedAxis()),
                                "largest", Boolean.toString(top.largest()), "k", Long.toString(top.fixed())));
            } else if (node.getOpType().equals("Concat")) {
                if (inputs.stream().anyMatch(author.state::containsKey)) return imported;
                var concat = (OnnxImport.ConcatPlan) plan.operation();
                author.copy(output, Map.of());
                var layer = new LayerInfo(name, "Concat", inputs.stream().map(author::descriptor).toList(),
                        List.of(author.descriptor(output)), List.of());
                author.uses.add(use(layer, List.of(), Map.of("axis", Integer.toString(concat.axis())),
                        UUID.randomUUID(), List.of(), output));
            } else if (!author.unary(name, node, inputs.getFirst(), output, plan)) return imported;
        }
        var defaults = new ArrayList<ModelStructure.StateUse>();
        for (var input : program.inputDefaults()) {
            String role = "default/" + input.position();
            author.slots.putIfAbsent(input.stateName(), new Model.StateSlot(UUID.randomUUID(), role, false, Optional.empty()));
            defaults.add(new ModelStructure.StateUse(role, input.stateName()));
        }
        if (author.slots.size() != author.state.size()) return imported;
        var source = author.source(program, defaults);
        var authored = Model.fromSource(source, imported.state());
        var prepared = ModelPreparation.inference(authored, imported.state()).program().withDimensions(program.dimensions());
        if (!prepared.inference().equals(program.inference()))
            throw new IllegalStateException("Block declarations changed the imported inference graph");
        prepared = prepared.withInputDefaults(program.inputDefaults());
        if (program.metadata().isPresent()) prepared = prepared.withMetadata(program.metadata().orElseThrow());
        if (program.annotations().isPresent()) prepared = prepared.withAnnotations(program.annotations().orElseThrow());
        return new ModelArtifact(prepared, imported.state());
    }

    static Map<String, String> stateLabels(ModelProgram program) {
        if (program.source().isEmpty()) return Map.of();
        var labels = new HashMap<String, String>();
        var pending = new ArrayDeque<ModelStructure>();
        pending.push(program.source().orElseThrow().structure());
        while (!pending.isEmpty()) {
            var use = pending.pop();
            for (var role : use.stateUses()) {
                var label = use.attributes().get("stateName/" + role.role());
                if (label != null && !label.isEmpty()) labels.putIfAbsent(role.slot(), label);
            }
            pending.addAll(use.children());
        }
        return labels;
    }

    private static boolean replayable(Graph graph) {
        for (var node : graph.nodes()) {
            boolean supported = switch (node.operation()) {
                case GraphOperation.RuntimeIf _, GraphOperation.RuntimeLoop _ -> false;
                case GraphOperation.If branch -> branch.whenTrue().residuals().isEmpty() && branch.whenFalse().residuals().isEmpty()
                        && replayable(branch.whenTrue().graph()) && replayable(branch.whenFalse().graph());
                case GraphOperation.While loop -> replayable(loop.condition().graph()) && replayable(loop.body().graph());
                case GraphOperation.Scan scan -> !scan.lengthAware() && scan.activity().isEmpty() && replayable(scan.body().graph());
                case GraphOperation.Primitive _, GraphOperation.Alias _ -> true;
            };
            if (!supported) return false;
        }
        return true;
    }

    private boolean distinctInlets(List<ValueId> inputs) {
        var seen = new java.util.HashSet<ValueId>();
        for (var input : inputs) if (!state.containsKey(input) && !seen.add(input)) return false;
        return true;
    }

    private boolean verifiedPorts(List<ValueId> inputs, List<ValueId> outputs) {
        return !outputs.isEmpty() && inputs.stream().noneMatch(id -> id == null || descriptor(id).hasLogicalFormat())
                && distinctInlets(inputs)
                && outputs.stream().noneMatch(id -> id == null || descriptor(id).hasLogicalFormat() || inputs.contains(id))
                && outputs.stream().distinct().count() == outputs.size();
    }

    private void normalization(NodeProto node, String name, List<ValueId> inputs, List<ValueId> results,
                               OnnxImport.NativeInvocation invocation) {
        var attrs = new LinkedHashMap<String, String>();
        var roles = List.of("data", "scale", "bias");
        var outputs = List.of("output");
        switch (invocation.operation()) {
            case OnnxBatchNormalization.Plan batch -> {
                roles = List.of("data", "scale", "bias", "runningMean", "runningVariance");
                outputs = List.of("output", "runningMean", "runningVariance", "batchMean", "batchVariance");
                attrs.put("epsilon", Float.toString(batch.epsilon()));
                attrs.put("statistics", batch.training() ? "batch" : "running");
                attrs.put("layout", batch.layout().name());
                // Returned averages are explicit results. No mode or mutable state update is implied.
                if (batch.training() && (present(node, 1) || present(node, 2)))
                    attrs.put("previousWeight", Float.toString(batch.momentum()));
            }
            case OnnxAxisNormalization.Plan axis -> {
                attrs.put("epsilon", Float.toString(axis.epsilon()));
                attrs.put("axis", Long.toString(axis.axis()));
                attrs.put("accumulationType", axis.stash().name());
                outputs = List.of("output", "mean", "inverseStdDev");
            }
            case OnnxChannelNormalization.GroupPlan group -> {
                attrs.put("epsilon", Float.toString(group.epsilon()));
                attrs.put("groups", Long.toString(group.groups()));
                if (group.stash() != null) attrs.put("accumulationType", group.stash().name());
            }
            case OnnxChannelNormalization.InstancePlan instance -> attrs.put("epsilon", Float.toString(instance.epsilon()));
            default -> throw new IllegalStateException("Missing normalization plan");
        }
        block(node, name, node.getOpType(), inputs, roles, results, outputs, attrs);
    }

    private static boolean present(NodeProto node, int output) {
        return output < node.getOutputCount() && !node.getOutput(output).isEmpty();
    }

    private static Map<String, String> spatialOptions(OnnxImport.NativeInvocation invocation) {
        var attrs = new LinkedHashMap<String, String>();
        switch (invocation.operation()) {
            case OnnxSpatial.ConvPlan conv -> {
                var geometry = conv.geometry();
                geometry(attrs, geometry.groups(), geometry.padding().name(), geometry.strides(), geometry.dilations(),
                        geometry.pads(), geometry.kernel());
            }
            case OnnxTransposedConvolution.Plan conv -> {
                geometry(attrs, conv.group(), conv.padding().name(), conv.strides(), conv.dilations(),
                        conv.sizes() == null ? conv.pads() : null, conv.kernels());
                if (conv.adjustment() != null) attrs.put("outputPadding", Arrays.toString(conv.adjustment()));
                if (conv.sizes() != null) attrs.put("outputShape", Arrays.toString(conv.sizes()));
            }
            case OnnxSpatial.PoolPlan pool -> {
                var op = pool.operation();
                attrs.put("padding", op.padding().name());
                attrs.put("ceilMode", Boolean.toString(op.ceilMode()));
                attrs.put("reduction", op.reduction().name());
                for (int i = 0; i < op.axes().size(); i++) {
                    var axis = op.axes().get(i);
                    attrs.put("kernel/" + i, Long.toString(axis.kernel()));
                    attrs.put("stride/" + i, Long.toString(axis.stride()));
                    attrs.put("dilation/" + i, Long.toString(axis.dilation()));
                    attrs.put("before/" + i, Long.toString(axis.before()));
                    attrs.put("after/" + i, Long.toString(axis.after()));
                }
                if (pool.indexed()) attrs.put("columnMajor", Boolean.toString(pool.columnMajor()));
            }
            default -> { } // Global pooling has no window geometry.
        }
        return attrs;
    }

    private static void geometry(Map<String, String> attrs, long groups, String padding,
                                 long[] strides, long[] dilations, long[] pads, long[] kernel) {
        attrs.put("groups", Long.toString(groups));
        attrs.put("padding", padding);
        if (strides != null) attrs.put("strides", Arrays.toString(strides));
        if (dilations != null) attrs.put("dilations", Arrays.toString(dilations));
        if (pads != null) attrs.put("pads", Arrays.toString(pads));
        if (kernel != null) attrs.put("kernel", Arrays.toString(kernel));
    }

    private void block(NodeProto node, String name, String kind, List<ValueId> inputs, List<String> roles,
                       List<ValueId> outputs,
                       List<String> outputRoles, Map<String, String> options) {
        block(node, name, kind, inputs, roles, outputs, outputRoles, options, node.getInputList());
    }

    private void block(NodeProto node, String name, String kind, List<ValueId> inputs, List<String> roles,
                       List<ValueId> outputs, List<String> outputRoles, Map<String, String> options, List<String> operands) {
        var owner = UUID.randomUUID();
        var inlets = new ArrayList<ModelStructure>();
        var aliases = new HashMap<ValueId, ValueId>();
        var states = new ArrayList<ModelStructure.StateUse>();
        var attrs = new LinkedHashMap<>(options);
        for (int i = 0, port = 0; port < inputs.size(); i++) {
            if (operands.get(i).isEmpty()) continue;
            var id = inputs.get(port++);
            var role = roles.get(i);
            if (state.containsKey(id)) {
                var slot = state.get(id);
                attrs.put("stateName/" + role, operands.get(i));
                slots.putIfAbsent(slot, new Model.StateSlot(owner, role, false, Optional.empty()));
                states.add(new ModelStructure.StateUse(role, slot));
            } else {
                var inlet = marker(name + "/input/" + i, "ScopeInput", id,
                        Map.of("role", role, "operand", Integer.toString(i)));
                inlets.add(inlet);
                aliases.put(id, inlet.anchor().orElseThrow().result());
            }
        }
        int start = nodes.size();
        for (var output : outputs) copy(output, aliases);
        if (CONTROL.contains(node.getOpType())) {
            // Initializers declared inside a region are captured by its enclosing IR operation.
            var seen = new java.util.HashSet<>(inputs);
            for (var operation : nodes.subList(start, nodes.size())) {
                for (var id : operation.inputs()) {
                    if (!state.containsKey(id) || !seen.add(id)) continue;
                    var role = "local/" + states.size();
                    var slot = state.get(id);
                    slots.putIfAbsent(slot, new Model.StateSlot(owner, role, false, Optional.empty()));
                    states.add(new ModelStructure.StateUse(role, slot));
                }
            }
        }
        var data = inlets.stream().map(inlet -> inlet.layer().inputs().getFirst()).toList();
        attrs.put("blockBoundary", "true");
        var names = states.stream().map(ModelStructure.StateUse::slot).toList();
        var primary = new LayerInfo(name, kind, data, List.of(descriptor(outputs.getFirst())), names);
        var selected = new ArrayList<Integer>();
        for (int i = 0; i < node.getOutputCount(); i++) if (present(node, i)) selected.add(i);
        attrs.put("outputRole", outputRoles.get(selected.getFirst()));
        var first = use(primary, inlets, attrs, owner, states, outputs.getFirst());
        if (outputs.size() == 1) {
            uses.add(first);
            return;
        }
        var children = new ArrayList<ModelStructure>();
        children.add(first);
        for (int i = 1; i < outputs.size(); i++) {
            var role = outputRoles.get(selected.get(i));
            var port = new LayerInfo(name + "/" + role, "BlockOutput", List.of(), List.of(descriptor(outputs.get(i))), List.of());
            children.add(use(port, List.of(), Map.of("outputRole", role), UUID.randomUUID(), List.of(), outputs.get(i)));
        }
        var tuple = new LayerInfo(name, kind, data, outputs.stream().map(this::descriptor).toList(), names);
        attrs.remove("outputRole");
        uses.add(new ModelStructure(tuple, children, attrs, Optional.of(UUID.randomUUID()), List.of(), Optional.empty()));
    }

    private boolean transform(String name, ValueId input, ValueId output, NodeProto wire,
                              OnnxImport.NativeInvocation plan, Map<String, OnnxTensor.Literal> literals) {
        var node = ports.producer(output);
        if (state.containsKey(input) || descriptor(input).hasLogicalFormat() || node == null
                || !node.inputs().equals(List.of(input)) || !(node.operation() instanceof GraphOperation.Primitive primitive))
            return false;
        var options = new LinkedHashMap<String, String>();
        options.put("transformPrecision", precision(descriptor(input)).name());
        String kind;
        switch (primitive.operation()) {
            case Operation.Reshape ignored -> kind = "reshape";
            case Operation.Squeeze _, Operation.ExpandDims _ -> {
                var singleton = (OnnxShapeOps.Singleton) plan.operation();
                kind = singleton.squeeze() ? "squeeze" : "expandDims";
                var axes = singleton.foldedAxes() ? OnnxShapeOps.vector(wire, literals, 1, 32, false, !singleton.squeeze())
                        : singleton.attributeAxes();
                if (axes == null || axes.length != 1) return false;
                options.put("axis", Long.toString(axes[0]));
            }
            case IndexOperation.Slice sliced when sliced.slice().axes().size() == 1 -> {
                kind = "sliceAxis";
                // Normalized coordinates lose the requested end and the sign of the axis.
                if (plan.operation() instanceof OnnxShapeOps.LegacySlice spec) {
                    options.put("start", Long.toString(spec.starts()[0]));
                    options.put("end", Long.toString(spec.ends()[0]));
                    options.put("axis", spec.axes() == null ? "0" : Long.toString(spec.axes()[0]));
                } else {
                    for (int i = 1; i < wire.getInputCount(); i++)
                        if (!wire.getInput(i).isEmpty() && !literals.containsKey(wire.getInput(i))) return false;
                    options.put("start", Long.toString(OnnxShapeOps.vector(wire, literals, 1, 1, true)[0]));
                    options.put("end", Long.toString(OnnxShapeOps.vector(wire, literals, 2, 1, true)[0]));
                    options.put("axis", wire.getInputCount() < 4 || wire.getInput(3).isEmpty() ? "0"
                            : Long.toString(OnnxShapeOps.vector(wire, literals, 3, 1, true)[0]));
                }
                options.put("step", sliced.slice().steps().getFirst().toString());
            }
            default -> { return false; }
        }
        // Keep the original result ID on the public alias so all consumers follow subsequent shape edits.
        var inlet = marker(name + "/input/0", "ScopeInput", input);
        var internal = new ValueId(values.size());
        values.add(new GraphValue(internal, descriptor(output)));
        emitted.set(node.id().value());
        nodes.add(new GraphNode(new NodeId(nodes.size()), node.operation(),
                List.of(inlet.anchor().orElseThrow().result()), List.of(internal)));
        nodes.add(new GraphNode(new NodeId(nodes.size()), new GraphOperation.Alias(), List.of(internal), List.of(output)));
        var layer = new LayerInfo(name, kind, List.of(descriptor(input)), List.of(descriptor(output)), List.of());
        uses.add(use(layer, List.of(inlet), options, UUID.randomUUID(), List.of(), output));
        return true;
    }

    private boolean unary(String name, NodeProto node, ValueId input, ValueId output, OnnxImport.NativeInvocation plan) {
        var type = descriptor(input);
        if (input.equals(output)) return false;
        var attributes = new LinkedHashMap<String, String>();
        boolean scoped = false;
        String kind;
        String op = node.getOpType();
        if (op.equals("Identity")) {
            kind = "identity";
        } else if (op.equals("Dropout")) {
            kind = "Dropout";
            var drop = (OnnxImport.InferenceDropoutPlan) plan.operation();
            attributes.put("probability", Double.toString(drop.probability()));
            attributes.put("mode", "inference");
        } else if (op.equals("Exp") || op.equals("Log")) {
            kind = op;
        } else if (op.equals("Cast")) {
            kind = "cast";
            attributes.put("targetType", descriptor(output).dataType().name());
        } else {
            if (!type.dataType().isFloating()) return false;
            attributes.put("activationPrecision", precision(type).name());
            switch (op) {
                case "Relu" -> kind = "ReLU";
                case "Tanh", "Sigmoid" -> kind = op;
                case "Gelu" -> kind = ports.producer(output).operation() instanceof GraphOperation.Primitive primitive
                        && primitive.operation() instanceof ElementwiseOperation.GeluTanhApproximation
                        ? "geluTanhApproximation" : "gelu";
                case "Softplus" -> {
                    kind = "softplus";
                    scoped = true;
                }
                case "Elu", "LeakyRelu" -> {
                    scoped = true;
                    var activation = (OnnxActivations.Plan) plan.operation();
                    if (!Float.isFinite(activation.alpha())) return false;
                    boolean elu = op.equals("Elu");
                    kind = elu ? "elu" : "leakyRelu";
                    // ONNX supplies a binary32 value. Widen it before formatting so F64 reproduces those bits.
                    attributes.put(elu ? "alpha" : "negativeSlope", Double.toString(activation.alpha()));
                }
                case "Softmax", "LogSoftmax" -> {
                    scoped = true;
                    var softmax = (OnnxImport.SoftmaxPlan) plan.operation();
                    if (softmax.suffix()) return false;
                    kind = softmax.logarithm() ? "logSoftmax" : "softmax";
                    attributes.put("axis", Integer.toString(softmax.axis()));
                }
                default -> throw new IllegalArgumentException("Unexpected unary block " + op);
            }
        }
        List<ModelStructure> inlets = scoped ? List.of(marker(name + "/input/0", "ScopeInput", input)) : List.of();
        copy(output, inlets.isEmpty() ? Map.of() : Map.of(input, inlets.getFirst().anchor().orElseThrow().result()));
        var layer = new LayerInfo(name, kind, List.of(type), List.of(descriptor(output)), List.of());
        uses.add(use(layer, inlets, attributes, UUID.randomUUID(), List.of(), output));
        return true;
    }

    private static PrecisionPolicy precision(TensorDescriptor input) {
        return switch (input.dataType()) {
            case FLOAT64 -> PrecisionPolicy.FLOAT64;
            case FLOAT16 -> PrecisionPolicy.FLOAT16;
            case BFLOAT16 -> PrecisionPolicy.BFLOAT16;
            default -> PrecisionPolicy.FLOAT32;
        };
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
        return marker(name, kind, from, Map.of());
    }

    private ModelStructure marker(String name, String kind, ValueId from, Map<String, String> attributes) {
        var output = new ValueId(values.size());
        var type = descriptor(from);
        values.add(new GraphValue(output, type));
        nodes.add(new GraphNode(new NodeId(nodes.size()), new GraphOperation.Alias(), List.of(from), List.of(output)));
        return use(new LayerInfo(name, kind, List.of(type), List.of(type), List.of()), List.of(), attributes,
                UUID.randomUUID(), List.of(), output);
    }

    private static ModelStructure use(LayerInfo layer, List<ModelStructure> children, Map<String, String> attributes,
                                      UUID id, List<ModelStructure.StateUse> roles, ValueId output) {
        return new ModelStructure(layer, children, attributes, Optional.of(id), roles,
                Optional.of(new ModelStructure.Anchor(List.of(), output)));
    }

    private Model.Source source(ModelProgram program, List<ModelStructure.StateUse> defaults) {
        var inference = program.inference();
        var inputNames = program.inputNames();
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
        var precision = precision(inputs.getFirst());
        var root = new ModelStructure(layer, uses, Map.of("precision", precision.name()),
                Optional.of(UUID.randomUUID()), defaults, Optional.empty());
        return new Model.Source(computation, root, precision, data, program.outputNames(), OptionalInt.empty(), slots);
    }
}
