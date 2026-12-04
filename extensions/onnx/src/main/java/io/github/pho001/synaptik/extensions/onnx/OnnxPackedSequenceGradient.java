package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.CollectionAdjoints;
import io.github.pho001.synaptik.artifact.StructuredAdjoints;
import io.github.pho001.synaptik.artifact.StructuredGraph.Annotated;
import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Builtin;
import io.github.pho001.synaptik.artifact.StructuredGraph.If;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kernel;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kind;
import io.github.pho001.synaptik.artifact.StructuredGraph.Loop;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.Scan;
import io.github.pho001.synaptik.artifact.StructuredGraph.SequenceMap;
import io.github.pho001.synaptik.artifact.StructuredGraph.Step;
import io.github.pho001.synaptik.artifact.StructuredOps;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.extensions.onnx.OnnxImport.RepeatKernel;
import io.github.pho001.synaptik.extensions.onnx.OnnxImport.RepeatPort;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorExpressions;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.IndexOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.ArrayList;
import java.util.BitSet;
import java.util.HashMap;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.function.Function;

import static io.github.pho001.synaptik.extensions.onnx.OnnxPackedSequenceOps.Code;
import static io.github.pho001.synaptik.extensions.onnx.OnnxPackedSequenceOps.Packed;
import static io.github.pho001.synaptik.extensions.onnx.OnnxPackedSequenceOps.SplitSpec;
import static io.github.pho001.synaptik.tensor.Scan.fromTimeMajor;

/** Binds typed numerical collection replay and its dense fields to ONNX Gradient ports. */
final class OnnxPackedSequenceGradient {
    private static final ValueType.Tensor INDEX = tensor(DataType.INT64, Shape.scalar());
    private static final ValueType.Tensor CONDITION = tensor(DataType.BOOL, Shape.scalar());
    private static final int MAX_DEPTH = 64;

    private OnnxPackedSequenceGradient() {}

    static final class Cache {
        private final Map<String, Value> sequences = new HashMap<>();
        private final Map<NodeProto, List<Value>> regions = new IdentityHashMap<>();
        private boolean usePackedProjection;
    }

    static boolean rewrite(NodeProto node, String output, OnnxGradientRouting graph, Function<String, String> cuts, Cache cache) {
        if (!node.getDomain().isEmpty() || !(graph.type(output) instanceof ValueType.Tensor result)
                || result.descriptor().hasLogicalFormat()) return false;
        var typed = graph.typedStep(node);
        var collection = typed instanceof Builtin builtin ? builtin : null;
        boolean projection = collection != null && (collection.kind() == Kind.SEQUENCE_AT || collection.kind() == Kind.CONCAT_FROM_SEQUENCE);
        var optional = collection != null && collection.kind() == Kind.OPTIONAL_GET_ELEMENT
                && optionalTensorMember(graph.type(collection.inputs().getFirst())) != null ? collection : null;
        boolean region = node.getOpType().equals("Loop") || node.getOpType().equals("If") || node.getOpType().equals("Scan");
        if (!projection && optional == null && !region) return false;
        if ((projection || optional != null) && !result.descriptor().dataType().isFloating()) return false;
        var lowering = new Lowering(graph, cuts, cache);
        var root = new Scope(lowering, new Code(graph, null), null, Map.of(), 0);
        try {
            if (projection) {
                lowering.project(collection, root.get(collection.inputs().getFirst(), 0).packed(), output, root.code);
            } else {
                var values = optional == null ? lowering.region(node, root, 0) : lowering.typed(node, optional, root, 0);
                if (values == null) return false;
                var selected = values.get(node.getOutputList().indexOf(output)).name();
                if (optional == null) graph.validate(output);
                root.code.alias(selected, output);
            }
            return true;
        } catch (UnsupportedRegion unsupported) {
            return false;
        }
    }

    static boolean projectTypedControl(NodeProto node, String output, OnnxGradientRouting graph,
                                    Function<String, String> cuts, Cache cache) {
        var step = graph.typedStep(node);
        if (!control(step) || !(graph.type(output) instanceof ValueType.Tensor tensor)
                || tensor.descriptor().hasLogicalFormat()) return false;
        var lowering = new Lowering(graph, cuts, cache);
        var root = new Scope(lowering, new Code(graph, null), null, Map.of(), 0);
        try {
            var result = lowering.controlResult(node, step, output, root, 0);
            if (result == null) return false;
            root.code.alias(result.name(), output);
            return true;
        } catch (UnsupportedRegion unsupported) {
            return false;
        }
    }

    static boolean projectAppendHistory(Builtin consumer, String output, OnnxGradientRouting graph,
                                        Function<String, String> cuts, Cache cache) {
        if (!(graph.type(output) instanceof ValueType.Tensor target) || target.descriptor().hasLogicalFormat()) return false;
        boolean select = consumer.kind() == Kind.SEQUENCE_AT;
        if (!select && (consumer.kind() != Kind.CONCAT_FROM_SEQUENCE || !consumer.flag())) return false;
        if (select && (!(graph.type(consumer.inputs().get(1)) instanceof ValueType.Tensor index)
                || !index.descriptor().shape().equals(Shape.scalar()))) return false;
        var sequence = consumer.inputs().getFirst();
        var source = graph.producer(sequence);
        if (source == null || OnnxStructuredImport.stochastic(source) || !(graph.typedStep(source) instanceof Loop loop)) return false;
        int slot = source.getOutputList().indexOf(sequence);
        if (slot < 0 || slot >= loop.initial().size()) return false;
        var initial = graph.producer(loop.initial().get(slot));
        if (initial == null || !(graph.typedStep(initial) instanceof Builtin definition)) return false;
        var history = StructuredAdjoints.appendedSequenceHistory(loop, definition, sequence, graph.fresh()).orElse(null);
        if (history == null) return false;

        var lowering = new Lowering(graph, cuts, cache);
        var root = new Scope(lowering, new Code(graph, null), null, Map.of(), 0);
        try {
            var lowered = lowering.closeTypedRow(source, history, List.of(history.outputs().getLast()), root, 0);
            if (lowered == null) return false;
            var stacked = lowered.getFirst().name();
            graph.validate(output);
            if (select) {
                graph.splice(List.of(stacked, consumer.inputs().get(1)), List.of(output), operands -> {
                    var rows = operands.getFirst();
                    var at = IndexOps.normalizeNegativeIndices(operands.getLast().cast(DataType.INT64), RuntimeShapeOps.extent(rows, 0));
                    return List.of(rows.gather(at, 0));
                });
            } else {
                graph.splice(List.of(stacked), List.of(output),
                        operands -> List.of(fromTimeMajor(operands.getFirst(), consumer.axis(), false)));
            }
            return true;
        } catch (UnsupportedRegion unsupported) {
            return false;
        }
    }

    /** Keeps an ordered effect in the replay even if no data result of the map is on the objective path. */
    static String replayMap(NodeProto node, OnnxGradientRouting graph, Function<String, String> cuts, Cache cache) {
        var lowering = new Lowering(graph, cuts, cache);
        var root = new Scope(lowering, new Code(graph, null), null, Map.of(), 0);
        try {
            return lowering.region(node, root, 0).getFirst().packed().data();
        } catch (UnsupportedRegion unsupported) {
            throw new IllegalArgumentException("Gradient needs a replay of SequenceMap with a supported dense row body");
        }
    }

    private static boolean sequenceRegion(Step step, OnnxGradientRouting graph) {
        var operation = unannotated(step);
        return switch (operation) {
            case Loop loop -> loop.initial().stream().map(graph::type).anyMatch(OnnxPackedSequenceGradient::sequenceType)
                    || containsSequence(loop.body());
            case Scan scan -> scan.inputs().stream().map(graph::type).anyMatch(OnnxPackedSequenceGradient::sequenceType)
                    || containsSequence(scan.body());
            case If branch -> containsSequence(branch.whenTrue()) || containsSequence(branch.whenFalse());
            case null, default -> false;
        };
    }

    private static boolean containsSequence(Block block) {
        if (block.inputs().stream().anyMatch(port -> sequenceType(port.type()))
                || block.outputs().stream().anyMatch(port -> sequenceType(port.type()))) return true;
        for (var declaration : block.steps()) {
            var step = unannotated(declaration);
            if (step.outputs().stream().anyMatch(port -> sequenceType(port.type()))) return true;
            if (switch (step) {
                case Builtin builtin -> switch (builtin.kind()) {
                    case SEQUENCE_EMPTY, SEQUENCE_CONSTRUCT, SEQUENCE_INSERT, SEQUENCE_ERASE, SEQUENCE_AT, SEQUENCE_LENGTH,
                            SPLIT_TO_SEQUENCE, CONCAT_FROM_SEQUENCE -> true;
                    default -> false;
                };
                case SequenceMap ignored -> true;
                case Loop loop -> containsSequence(loop.body());
                case Scan scan -> containsSequence(scan.body());
                case If branch -> containsSequence(branch.whenTrue()) || containsSequence(branch.whenFalse());
                default -> false;
            }) return true;
        }
        return false;
    }

    private static boolean control(Step step) {
        var operation = unannotated(step);
        return operation instanceof If || operation instanceof Loop || operation instanceof Scan;
    }

    private static Step unannotated(Step step) {
        return step instanceof Annotated annotated ? annotated.operation() : step;
    }

    private record Value(String dense, ValueType.Tensor type, Packed sequence, String present) {
        static Value tensor(String name, ValueType.Tensor type) { return new Value(name, type, null, null); }
        static Value sequence(Packed value) { return new Value(null, null, value, null); }
        static Value optional(Packed value, String present) { return new Value(null, null, value, present); }
        static Value optionalTensor(Packed value, String present) { return new Value(null, value.element(), value, present); }
        String name() { return dense == null ? unsupported() : dense; }
        Packed packed() { return sequence == null ? unsupported() : sequence; }

        List<String> names() {
            if (sequence == null) return List.of(name());
            return present == null ? sequence.names()
                    : List.of(sequence.data(), sequence.offsets(), sequence.dimensions(), sequence.shapeOffsets(), present);
        }

        ValueType valueType() {
            if (sequence == null) return type;
            ValueType payload = type == null ? new ValueType.Sequence(sequence.element()) : type;
            return present == null ? payload : new ValueType.OptionalValue(payload);
        }

        List<ValueType.Tensor> fieldTypes() {
            var data = CollectionAdjoints.packedSequenceType(new ValueType.Sequence(sequence.element()));
            var offsets = OnnxPackedSequenceGradient.tensor(DataType.INT64, Shape.ofDimensions(OnnxValueTypes.unknown()));
            var dimensions = OnnxPackedSequenceGradient.tensor(DataType.INT64, Shape.ofDimensions(OnnxValueTypes.unknown()));
            return present == null ? List.of(data, offsets, dimensions, offsets)
                    : List.of(data, offsets, dimensions, offsets, CONDITION);
        }
    }

    private static final class Lowering {
        private final OnnxGradientRouting graph;
        private final Function<String, String> cuts;
        private final Cache cache;

        Lowering(OnnxGradientRouting graph, Function<String, String> cuts, Cache cache) {
            this.graph = graph;
            this.cuts = cuts;
            this.cache = cache;
        }

        Value root(String name, Scope scope, int level) {
            var type = graph.type(name);
            var sequence = sequenceMember(type);
            var singleton = optionalTensorMember(type);
            if (sequence == null && singleton == null) {
                if (type == null || type instanceof ValueType.Tensor) return Value.tensor(name, (ValueType.Tensor) type);
                return unsupported();
            }
            var known = cache.sequences.get(name);
            if (known != null) return known;
            var element = singleton == null ? member(sequence) : singleton;
            var packed = cuts.apply(name);
            var node = graph.producer(name);
            var step = node == null ? null : graph.typedStep(node);
            Value result;
            if (node == null && type instanceof ValueType.OptionalValue) {
                result = externalOptional(name, element, singleton != null, scope.code);
            } else if (singleton != null && step instanceof Builtin builtin) {
                var values = typed(node, builtin, scope, level);
                if (values == null) return unsupported();
                result = values.getFirst();
            } else if (singleton == null && (packed != null || node == null)) {
                result = Value.sequence(layout(name, packed, element, scope.code));
            } else if (step instanceof Builtin split && split.kind() == Kind.SPLIT_TO_SEQUENCE) {
                result = Value.sequence(scope.code.split(element, split.inputs().getFirst(),
                        argument(split.inputs(), 1), new SplitSpec(split.axis(), split.flag())));
            } else {
                result = control(step) && !OnnxStructuredImport.stochastic(node)
                        ? controlResult(node, step, name, scope, level) : null;
                if (result == null && node.getDomain().isEmpty() && node.getOpType().equals("SequenceMap")) {
                    var mapped = graph.sequenceMap(node);
                    if (mapped != null && !mapped.stochastic()
                            && mapped.map().outputs().stream().anyMatch(port -> !packedType(port.type()))) {
                        // The primal keeps all fields; close only this numeric result
                        // cone for the adjoint, including the map's row geometry.
                        result = controlResult(node, mapped.map(), name, scope, level);
                    }
                }
                if (result == null) {
                    if (step instanceof Builtin builtin) {
                        result = collection(builtin, scope, type, level);
                    } else if (node.getDomain().isEmpty() && node.getOpType().equals("Identity")) {
                        result = scope.get(node.getInput(0), level + 1);
                    } else {
                        result = region(node, scope, level + 1).get(node.getOutputList().indexOf(name));
                    }
                }
            }
            cache.sequences.put(name, result);
            return result;
        }

        void project(Builtin consumer, Packed source, String output, Code code) {
            if (cache.usePackedProjection) {
                if (consumer.kind() == Kind.SEQUENCE_AT)
                    code.at(source, consumer.inputs().get(1), asTensor(graph.type(output)), output);
                else code.concat(source, consumer.axis(), consumer.flag(), output);
                return;
            }
            // Deterministic host layout is cheaper than recomputing addresses in the tensor adjoint.
            var addresses = graph.sequenceAddresses(consumer.inputs().getFirst(), code.scalar(0));
            var index = code.fresh();
            if (consumer.kind() == Kind.SEQUENCE_AT) {
                code.values(List.of(addresses, consumer.inputs().get(1)), List.of(index), true, (inputs, outputs) ->
                        StructuredOps.sequenceAt(outputs.getFirst(), inputs.getFirst(), inputs.getLast()));
            } else {
                code.values(List.of(addresses), List.of(index), true, (inputs, outputs) ->
                        StructuredOps.concatenate(outputs.getFirst(), inputs.getFirst(), consumer.axis(), consumer.flag()));
            }
            code.projectLanes(source.data(), index, output);
        }

        private Packed layout(String sequence, String data, ValueType.Tensor element, Code code) {
            if (data == null) {
                data = code.fresh();
                code.values(List.of(sequence), List.of(data), false, (inputs, outputs) ->
                        CollectionAdjoints.packSequence(inputs.getFirst().name(), (ValueType.Sequence) inputs.getFirst().type(), outputs.getFirst()));
            }
            String offsets = code.fresh(), dimensions = code.fresh(), shapeOffsets = code.fresh();
            code.values(List.of(sequence), List.of(offsets, dimensions, shapeOffsets), true, (inputs, outputs) ->
                    CollectionAdjoints.sequenceLayout(inputs.getFirst().name(), (ValueType.Sequence) inputs.getFirst().type(), outputs));
            return new Packed(element, data, offsets, dimensions, shapeOffsets);
        }

        private Value externalOptional(String name, ValueType.Tensor element, boolean singleton, Code code) {
            var present = code.fresh();
            code.values(List.of(name), List.of(present), true, (inputs, outputs) ->
                    StructuredOps.hasElement(outputs.getFirst(), Optional.of(inputs.getFirst())));
            var result = result(code, new ValueType.Sequence(element));
            code.values(List.of(name, present), result.names(), false, (inputs, outputs) ->
                    CollectionAdjoints.packPresentSequence(inputs.getFirst(), inputs.getLast(), outputs, code::fresh));
            return singleton ? Value.optionalTensor(result.packed(), present) : Value.optional(result.packed(), present);
        }

        private List<Value> tensorOperation(NodeProto node, Step declaration, Scope scope, List<ValueType> types, int level) {
            if (level > MAX_DEPTH || OnnxGradient.matches(node)) return unsupported();
            var imported = graph.preparedInvocation(node);
            if (OnnxStructuredImport.stochastic(node)
                    && (imported == null || !(imported.operation() instanceof OnnxImport.InferenceDropoutPlan))) return unsupported();
            if (node.getDomain().isEmpty()) switch (node.getOpType()) {
                case "SequenceMap" -> { return unsupported(); }
                case "Loop", "If", "Scan" -> { if (imported == null) return unsupported(); }
                case "Identity" -> { return List.of(scope.get(node.getInput(0), level + 1)); }
                default -> { }
            }
            if (imported == null) {
                if (OnnxStructuredImport.usesStructuredValues(node)) return unsupported();
                var references = new LinkedHashSet<String>();
                OnnxImport.addNodeReferences(node, references);
                references.remove("");
                if (exactKernel(node, declaration, references, scope)) {
                    var nativeResults = closeTypedRow(scope.stateAnchor, declaration, declaration.outputs(), scope, level);
                    if (nativeResults != null) {
                        if (nativeResults.size() == node.getOutputCount()) return nativeResults;
                        var results = new ArrayList<Value>(node.getOutputCount());
                        int next = 0;
                        for (var output : node.getOutputList())
                            results.add(output.isEmpty() ? null : nativeResults.get(next++));
                        return results;
                    }
                }
                imported = graph.retainedInvocation(node, name -> scope.get(name, level + 1).valueType());
            }
            if (imported == null) return unsupported();
            var result = new ArrayList<Value>(node.getOutputCount());
            var renamed = new HashMap<String, String>();
            for (int i = 0; i < node.getOutputCount(); i++) {
                var original = node.getOutput(i);
                if (original.isEmpty()) {
                    result.add(null);
                    continue;
                }
                var name = scope.code.fresh();
                renamed.put(original, name);
                result.add(Value.tensor(name, asTensor(types.get(i))));
            }
            var publications = new ArrayList<String>(imported.outputs().size());
            for (var output : imported.outputs()) {
                var name = output.isEmpty() ? output : renamed.remove(output);
                if (name == null) return unsupported();
                publications.add(name);
            }
            if (!renamed.isEmpty()) return unsupported();
            var names = new HashMap<String, String>();
            for (var name : imported.inputs()) if (!name.isEmpty())
                names.put(name, scope.get(name, level + 1).name());
            scope.block.schedule.add(graph.rebindInvocation(imported, names, publications));
            return result;
        }

        private static boolean exactKernel(NodeProto node, Step declaration, Set<String> references, Scope scope) {
            if (!(unannotated(declaration) instanceof Kernel kernel)
                    || !references.containsAll(kernel.inputs())
                    || !node.getOutputList().stream().filter(name -> !name.isEmpty()).toList()
                            .equals(declaration.outputs().stream().map(Port::name).toList())) return false;
            var state = kernel.graph();
            var graph = state.graph().graph();
            if (graph.inputs().size() != kernel.inputs().size() + state.bindings().size()) return false;
            // A compiled kernel may have folded a data coordinate. The only operands
            // allowed outside its ABI are immutable literals in this scope.
            for (var name : references)
                if (!kernel.inputs().contains(name) && !scope.immutableLocal(name)) return false;
            var stored = new BitSet(graph.inputs().size());
            for (var binding : state.bindings()) stored.set(binding.inputIndex());
            for (int i = 0, input = 0; i < graph.inputs().size(); i++) {
                if (stored.get(i)) continue;
                var expected = graph.value(graph.inputs().get(i)).descriptor();
                if (!expected.shape().isFullyStatic() || !expected.equals(scope.exactBinding(kernel.inputs().get(input++))))
                    return false;
            }
            return true;
        }

        private Value collection(Builtin builtin, Scope scope, ValueType annotated, int level) {
            var args = builtin.inputs();
            var output = builtin.outputs().getFirst().type();
            var code = scope.code;
            return switch (builtin.kind()) {
                case IDENTITY -> scope.get(args.getFirst(), level + 1);
                case OPTIONAL -> {
                    if (!args.isEmpty()) {
                        var payload = scope.get(args.getFirst(), level + 1);
                        yield payload.sequence == null ? payload : asPresent(payload, code);
                    }
                    var type = sequenceMember(output);
                    if (type == null) yield unsupported();
                    yield Value.optional(code.empty(member(type)), truth(code, false));
                }
                case OPTIONAL_GET_ELEMENT -> {
                    var input = scope.get(args.getFirst(), level + 1);
                    if (input.present == null) yield input;
                    var checked = code.requirePresent(input.packed(), input.present);
                    yield input.type == null ? Value.sequence(checked)
                            : Value.tensor(code.at(checked, code.scalar(0), input.type), input.type);
                }
                case OPTIONAL_HAS_ELEMENT -> {
                    if (args.isEmpty()) yield Value.tensor(truth(code, false), CONDITION);
                    var input = scope.get(args.getFirst(), level + 1);
                    yield Value.tensor(input.present == null ? truth(code, true) : input.present, CONDITION);
                }
                case SEQUENCE_EMPTY -> Value.sequence(code.empty(member((ValueType.Sequence) output)));
                case SEQUENCE_CONSTRUCT -> {
                    var values = new ArrayList<String>(args.size());
                    for (var name : args) values.add(scope.get(name, level + 1).name());
                    yield Value.sequence(code.construct(member((ValueType.Sequence) output), values));
                }
                case SPLIT_TO_SEQUENCE -> {
                    var input = scope.get(args.getFirst(), level + 1);
                    var sizeName = argument(args, 1);
                    var sizes = sizeName == null ? null : scope.get(sizeName, level + 1).name();
                    var element = member((ValueType.Sequence) output);
                    yield Value.sequence(code.split(element, input.name(), sizes, new SplitSpec(builtin.axis(), builtin.flag())));
                }
                case SEQUENCE_INSERT, SEQUENCE_ERASE, SEQUENCE_AT, SEQUENCE_LENGTH, CONCAT_FROM_SEQUENCE -> {
                    var sequence = scope.get(args.getFirst(), level + 1).packed();
                    int at = builtin.kind() == Kind.SEQUENCE_INSERT ? 2 : 1;
                    var indexName = argument(args, at);
                    var position = indexName == null ? null : scope.get(indexName, level + 1).name();
                    yield switch (builtin.kind()) {
                        case SEQUENCE_INSERT -> Value.sequence(code.insert(sequence, scope.get(args.get(1), level + 1).name(), position));
                        case SEQUENCE_ERASE -> Value.sequence(code.erase(sequence, position));
                        case SEQUENCE_AT -> {
                            var type = annotated instanceof ValueType.Tensor known ? known : sequence.element();
                            yield Value.tensor(code.at(sequence, position, type), type);
                        }
                        case SEQUENCE_LENGTH -> Value.tensor(code.length(sequence), INDEX);
                        default -> Value.tensor(code.concat(sequence, builtin.axis(), builtin.flag()), asTensor(annotated));
                    };
                }
                default -> unsupported();
            };
        }

        private List<Value> region(NodeProto node, Scope scope, int level) {
            if (level > MAX_DEPTH || !node.getDomain().isEmpty()
                    || !node.getOpType().equals("SequenceMap") && OnnxStructuredImport.stochastic(node)) return unsupported();
            var known = cache.regions.get(node);
            if (known != null) return known;
            var step = graph.typedStep(node);
            var operation = unannotated(step);
            if (operation instanceof SequenceMap) {
                var mapped = graph.sequenceMap(node);
                var values = mapped == null ? null : mapTyped(node, mapped, scope, level + 1);
                if (values != null) {
                    cache.regions.put(node, values);
                    return values;
                }
            } else if (!sequenceRegion(step, graph)) return unsupported();
            var values = region(step, node, scope, level);
            cache.regions.put(node, values);
            return values;
        }

        private List<Value> region(Step step, NodeProto stateAnchor, Scope scope, int level) {
            // A dependency slice is only valid for a pure region. The root map path
            // above uses the explicit-cursor recipe for ordered draws instead.
            if (level > MAX_DEPTH || step == null || StructuredOps.hasRandomUpdates(step)) return unsupported();
            if (scope.parent != null && step.outputs().stream().allMatch(port -> packedType(port.type()))) {
                try {
                    var lowered = closeTypedRow(stateAnchor, step, step.outputs(), scope, level);
                    if (lowered != null) return lowered;
                } catch (UnsupportedRegion unsupported) {
                    // This scope cannot supply the closed row's captures. Try the lazy region ABI.
                }
            }
            return switch (unannotated(step)) {
                case Loop loop -> recurrence(loop, null, stateAnchor, scope, level + 1);
                case Scan scan -> recurrence(null, scan, stateAnchor, scope, level + 1);
                case If branch -> conditional(branch, stateAnchor, scope, level + 1);
                case SequenceMap map -> map(map, stateAnchor, scope, level + 1);
                default -> unsupported();
            };
        }

        private Value controlResult(NodeProto node, Step step, String name, Scope scope, int level) {
            var outputs = cache.regions.get(node);
            if (outputs == null && step.outputs().stream().allMatch(port -> packedType(port.type()))) {
                outputs = typed(node, step, scope, level);
                if (outputs != null) cache.regions.put(node, outputs);
            }
            if (outputs != null) return outputs.get(node.getOutputList().indexOf(name));
            var selected = step.outputs().stream().filter(port -> port.name().equals(name)).findFirst().orElse(null);
            if (selected == null) return null;
            var result = typed(node, step, List.of(selected), scope, level);
            return result == null ? null : result.getFirst();
        }

        private List<Value> typed(NodeProto node, Step step, Scope outer, int level) {
            return step == null ? null : typed(node, step, step.outputs(), outer, level);
        }

        private List<Value> typed(NodeProto node, Step step, List<Port> publications, Scope outer, int level) {
            if (!step.outputs().stream().map(Port::name).toList().equals(node.getOutputList()))
                return null;
            return closeTypedRow(node, step, publications, outer, level);
        }

        private List<Value> closeTypedRow(NodeProto node, Step step, List<Port> publications, Scope outer, int level) {
            var block = new Block(List.of(), List.of(step), publications);
            var row = StructuredAdjoints.packedSequenceRow(block, outer::type, name -> outer.get(name, level + 1).names()).orElse(null);
            if (row == null) return null;
            var names = new ArrayList<>(row.captures());
            names.addAll(graph.replayState(node, row));
            var outputs = publications.stream().map(port -> result(outer.code, port.type())).toList();
            var fields = outputs.stream().flatMap(value -> value.names().stream()).toList();
            outer.code.splice(names, fields, arguments -> TensorExpressions.inline(
                    row.bind(arguments.stream().map(Tensor::descriptor).toList()), arguments));
            if (outer.parent == null) cache.usePackedProjection = true;
            return outputs;
        }

        private List<Value> conditional(If branch, NodeProto stateAnchor, Scope scope, int level) {
            var yes = branch(branch.whenTrue(), stateAnchor, scope, level);
            var no = branch(branch.whenFalse(), stateAnchor, scope, level);
            var selected = scope.get(graph.predicateInput(branch), level).name();
            if (yes.results.size() != no.results.size()) return unsupported();
            var results = new ArrayList<Value>();
            for (int i = 0; i < yes.results.size(); i++) {
                var output = yes.results.get(i);
                if ((output.sequence != null) != (no.results.get(i).sequence != null)
                        || (output.present != null) != (no.results.get(i).present != null)) return unsupported();
                var other = no.results.get(i);
                var type = output.valueType() == null || other.valueType() == null ? null
                        : OnnxValueTypes.join(output.valueType(), other.valueType());
                results.add(result(scope.code, type));
            }
            scope.code.choose(selected, close(yes.block), close(no.block), results.stream().flatMap(value -> value.names().stream()).toList());
            return results;
        }

        private Scope branch(Block typed, NodeProto stateAnchor, Scope outer, int level) {
            var block = new RepeatKernel.Builder();
            var scope = new Scope(this, outer.code.child(block), outer, Map.of(), level)
                    .definition(typed, stateAnchor, block);
            if (!typed.inputs().isEmpty()) return unsupported();
            for (var port : typed.outputs()) {
                var result = scope.get(port.name(), level);
                scope.results.add(result);
                emitResult(scope, result, port.type());
            }
            return scope;
        }

        private List<Value> recurrence(Loop loop, Scan scan, NodeProto stateAnchor, Scope outer, int level) {
            if (scan != null && scan.batched()) return unsupported();
            var typed = loop == null ? scan.body() : loop.body();
            var operands = loop == null ? scan.inputs() : loop.initial();
            int skip = loop == null ? 0 : 2;
            int stateCount = loop == null ? scan.carried() : operands.size();
            var block = new RepeatKernel.Builder();
            var code = outer.code.child(block);
            var formals = new HashMap<String, Value>();
            var states = new ArrayList<ValueType>();
            var inputs = new ArrayList<String>();
            for (int i = 0; i < skip; i++) {
                var declaration = typed.inputs().get(i);
                var fresh = code.fresh();
                var type = i == 0 ? INDEX : CONDITION;
                formals.put(declaration.name(), Value.tensor(fresh, type));
                block.formals.add(port(fresh, type));
                var initial = (i == 0 ? loop.tripCount() : loop.condition()).orElse(null);
                inputs.add(initial == null ? "" : outer.get(initial, level).name());
            }
            for (int i = 0; i < operands.size(); i++) {
                var declaration = typed.inputs().get(i + skip);
                var initial = outer.get(operands.get(i), level);
                boolean carry = i < stateCount;
                if (carry && initial.sequence != null && declaration.type() instanceof ValueType.OptionalValue)
                    initial = asPresent(initial, outer.code);
                var abstractInput = formal(block, code, initial, declaration.type(), carry);
                if (!carry && initial.sequence != null) return unsupported();
                formals.put(declaration.name(), abstractInput);
                if (carry) states.add(abstractInput.valueType());
                inputs.addAll(initial.names());
            }
            var local = new Scope(this, code, outer, formals, level)
                    .definition(typed, stateAnchor, block);
            var values = new ArrayList<Value>();
            var published = new ArrayList<String>();
            for (int i = 0; i < typed.outputs().size(); i++) {
                var output = typed.outputs().get(i);
                var value = local.get(output.name(), level);
                var type = output.type();
                int state = i - (loop == null ? 0 : 1);
                if (value.sequence != null) {
                    if (loop == null || state < 0 || state >= stateCount || !sequenceType(states.get(state))) return unsupported();
                    if (states.get(state) instanceof ValueType.OptionalValue) value = asPresent(value, code);
                    else if (value.present != null) return unsupported();
                }
                emitResult(local, value, type);
                if (loop == null || i != 0) {
                    var result = result(outer.code, loop != null && value.sequence != null
                            ? OnnxValueTypes.unranked(value.valueType()) : value.valueType());
                    published.addAll(result.names());
                    if (type instanceof ValueType.Sequence && result.present != null) result = Value.sequence(result.packed());
                    values.add(result);
                }
            }
            outer.code.repeat(scan, close(block), inputs, published);
            return values;
        }

        private List<Value> map(SequenceMap map, NodeProto stateAnchor, Scope outer, int level) {
            var row = map.body();
            var arguments = map.inputs().stream().map(name -> outer.get(name, level)).toList();
            var block = new RepeatKernel.Builder();
            var code = outer.code.child(block);
            var columns = new ArrayList<Packed>();
            var members = new ArrayList<TensorDescriptor>();
            var unchanged = new ArrayList<String>();
            var denseFormals = new ArrayList<RepeatPort>();
            var formals = new HashMap<String, Value>();
            for (int i = 0; i < arguments.size(); i++) {
                var input = arguments.get(i);
                var formal = row.inputs().get(i);
                var type = asTensor(formal.type());
                String fresh = code.fresh();
                if (input.sequence == null) {
                    unchanged.add(input.name());
                    denseFormals.add(port(fresh, type));
                } else {
                    if (input.present != null) return unsupported();
                    if (type.descriptor().hasLogicalFormat()) return unsupported();
                    block.formals.add(port(fresh, type));
                    columns.add(input.sequence);
                    members.add(type.descriptor());
                }
                formals.put(formal.name(), Value.tensor(fresh, type));
            }
            if (columns.isEmpty()) return unsupported();
            block.formals.addAll(denseFormals);
            var local = new Scope(this, code, outer, formals, level)
                    .definition(row, stateAnchor, block);
            var values = new ArrayList<Value>();
            for (var declaration : row.outputs()) {
                var type = asTensor(declaration.type());
                if (type.descriptor().hasLogicalFormat()) return unsupported();
                var result = local.get(declaration.name(), level);
                if (result.sequence != null) return unsupported();
                emitResult(local, result, type);
                values.add(packedFields(new ValueType.Sequence(type), outer.code));
            }
            var outputs = values.stream().map(Value::packed).toList();
            var scheduled = close(block);
            outer.code.map(new OnnxPackedSequenceOps.ScheduledRow(scheduled), scheduled.captures(),
                    columns, members, unchanged, outputs, null);
            return values;
        }

        private List<Value> mapTyped(NodeProto node, OnnxGradientRouting.MapRegion region, Scope outer, int level) {
            var row = region.row().orElse(null);
            if (row == null) return null;
            var map = region.map();
            var members = new ArrayList<TensorDescriptor>();
            var columns = new ArrayList<Packed>();
            var invariants = new ArrayList<String>();
            for (int i = 0; i < map.inputs().size(); i++) {
                var dense = (ValueType.Tensor) map.body().inputs().get(i).type();
                var value = outer.get(map.inputs().get(i), level);
                if (value.sequence == null) {
                    invariants.add(value.name());
                } else {
                    if (value.present != null) return null;
                    members.add(dense.descriptor());
                    columns.add(value.sequence);
                }
            }
            var state = graph.replayState(node, row);
            var captures = new ArrayList<String>();
            for (var name : row.captures()) captures.add(outer.get(name, level).name());
            captures.addAll(state);
            var results = map.outputs().stream().map(port -> packedFields(port.type(), outer.code)).toList();
            var recipe = new OnnxPackedSequenceOps.TypedRow(row, region.stochastic(), state);
            var replay = region.stochastic() ? graph.mapReplay(node, recipe) : null;
            if (region.stochastic()) {
                if (replay == null) return null;
                cache.usePackedProjection = true;
            }
            outer.code.map(recipe, captures, columns, members, invariants, results.stream().map(Value::packed).toList(), replay);
            return results;
        }
    }

    /** A lazy lexical scope over first-imported instructions and their original bindings. */
    private static final class Scope {
        final Lowering lowering;
        final Code code;
        final Scope parent;
        final Map<String, Value> values;
        private final Map<String, Value> formals;
        final List<Value> results = new ArrayList<>();
        final int depth;
        private RepeatKernel.Builder block;
        private OnnxGradientRouting.NestedOrigin origin;
        private NodeProto stateAnchor;
        private final Map<String, Step> definitions = new HashMap<>();
        private Map<String, ValueType> annotations;

        Scope(Lowering lowering, Code code, Scope parent, Map<String, Value> values, int depth) {
            this.lowering = lowering;
            this.code = code;
            this.parent = parent;
            this.values = new HashMap<>(values);
            this.formals = values;
            this.depth = depth;
        }

        Scope definition(Block typed, NodeProto stateAnchor, RepeatKernel.Builder block) {
            this.origin = lowering.graph.nestedOrigin(typed);
            this.stateAnchor = stateAnchor;
            this.block = block;
            for (var step : typed.steps()) for (var port : step.outputs()) definitions.put(port.name(), step);
            return this;
        }

        private NodeProto wireDefinition(String name) { return origin.producers().get(name); }

        private ValueType annotation(String name) {
            if (annotations == null) annotations = new HashMap<>();
            return annotations.computeIfAbsent(name, origin::annotation);
        }

        private OnnxImport.NativeLiteral localLiteral(String name) {
            var literal = origin.literals().get(name);
            if (literal != null) return literal;
            var node = wireDefinition(name);
            return node == null ? null : lowering.graph.retainedLiteral(node);
        }

        private boolean immutableLocal(String name) {
            return !formals.containsKey(name) && (origin.initializers().contains(name) || localLiteral(name) != null);
        }

        private TensorDescriptor exactBinding(String name) {
            for (var scope = this; scope.parent != null; ) {
                var formal = scope.formals.get(name);
                if (formal != null) return formal.type == null || formal.sequence != null ? null : formal.type.descriptor();
                var literal = scope.localLiteral(name);
                if (literal != null) return literal.descriptor();
                var definition = scope.definitions.get(name);
                if (unannotated(definition) instanceof Builtin alias && alias.kind() == Kind.IDENTITY) {
                    name = alias.inputs().getFirst();
                    continue;
                }
                if (definition != null || scope.wireDefinition(name) != null || scope.origin.initializers().contains(name))
                    return null;
                scope = scope.parent;
            }
            return lowering.graph.stableType(name) instanceof ValueType.Tensor tensor ? tensor.descriptor() : null;
        }

        ValueType type(String name) {
            if (parent == null) return lowering.graph.type(name);
            var local = values.get(name);
            if (local != null) return local.valueType();
            var definition = definitions.get(name);
            if (definition != null) {
                var annotated = annotation(name);
                if (annotated != null) return annotated;
                return definition.outputs().stream().filter(port -> port.name().equals(name)).findFirst().orElseThrow().type();
            }
            var retained = localLiteral(name);
            if (retained != null) return new ValueType.Tensor(retained.descriptor());
            if (wireDefinition(name) != null) return annotation(name);
            if (origin.initializers().contains(name)) return null;
            return parent.type(name);
        }

        Value get(String name, int level) {
            if (level > MAX_DEPTH || depth > MAX_DEPTH || name.isEmpty()) return unsupported();
            var known = values.get(name);
            if (known != null) return known;
            if (parent == null) return lowering.root(name, this, level);
            var retained = localLiteral(name);
            if (retained != null) {
                var fresh = code.fresh();
                lowering.graph.chargeNested();
                block.literals.put(fresh, retained);
                return remember(name, Value.tensor(fresh, new ValueType.Tensor(retained.descriptor())));
            }
            var definition = definitions.get(name);
            var step = unannotated(definition);
            if (step instanceof Builtin builtin) {
                var annotated = switch (builtin.kind()) {
                    case SEQUENCE_AT, CONCAT_FROM_SEQUENCE -> annotation(name);
                    default -> null;
                };
                return remember(name, lowering.collection(builtin, this, annotated, level));
            }
            if (control(step) || step instanceof SequenceMap) {
                var converted = lowering.region(definition, stateAnchor, this, level + 1);
                return publish(definition, converted, name);
            }
            var node = wireDefinition(name);
            if (node != null) {
                var type = node.getOutputList().stream().map(this::annotation).toList();
                var converted = lowering.tensorOperation(node, definition, this, type, level);
                for (int i = 0; i < node.getOutputCount(); i++)
                    if (!node.getOutput(i).isEmpty()) remember(node.getOutput(i), converted.get(i));
                return values.get(name);
            }
            if (step instanceof Kernel) {
                // Import-generated helpers have no practical wire operation to replay.
                var converted = lowering.closeTypedRow(stateAnchor, definition, definition.outputs(), this, level);
                if (converted != null) return publish(definition, converted, name);
            }
            if (definition != null || origin.initializers().contains(name)) return unsupported();
            return parent.get(name, level + 1);
        }

        private Value remember(String name, Value value) {
            if (value.dense != null && annotation(name) instanceof ValueType.Tensor declared)
                block.annotations.add(port(value.dense, declared));
            values.put(name, value);
            return value;
        }

        private Value publish(Step step, List<Value> converted, String name) {
            for (int i = 0; i < step.outputs().size(); i++) remember(step.outputs().get(i).name(), converted.get(i));
            return values.get(name);
        }
    }

    private static Value formal(RepeatKernel.Builder block, Code code, Value initial, ValueType declared, boolean carry) {
        if (initial.sequence != null) {
            var type = carry ? OnnxValueTypes.unranked(initial.valueType()) : initial.valueType();
            var value = packedFields(type, code);
            var fields = value.fieldTypes();
            var names = value.names();
            for (int i = 0; i < fields.size(); i++) block.formals.add(port(names.get(i), fields.get(i)));
            return value;
        }
        var type = asTensor(declared);
        var fresh = code.fresh();
        block.formals.add(port(fresh, type));
        return Value.tensor(fresh, type);
    }

    private static void emitResult(Scope scope, Value value, ValueType declared) {
        if (value.sequence == null) {
            scope.block.terminals.add(port(value.name(), declared instanceof ValueType.Tensor tensor ? tensor : value.type));
        } else {
            var names = value.names();
            var fields = value.fieldTypes();
            for (int i = 0; i < names.size(); i++) scope.block.terminals.add(port(names.get(i), fields.get(i)));
        }
    }

    private static Value result(Code code, ValueType type) {
        return sequenceType(type) || optionalTensorMember(type) != null ? packedFields(type, code)
                : Value.tensor(code.fresh(), asTensor(type));
    }

    private static Value packedFields(ValueType type, Code code) {
        var single = optionalTensorMember(type);
        var packed = new Packed(single == null ? member(sequenceMember(type)) : single,
                code.fresh(), code.fresh(), code.fresh(), code.fresh());
        if (single != null) return Value.optionalTensor(packed, code.fresh());
        return type instanceof ValueType.OptionalValue ? Value.optional(packed, code.fresh()) : Value.sequence(packed);
    }

    private static Value asPresent(Value value, Code code) {
        return value.present != null ? value : Value.optional(value.packed(), truth(code, true));
    }

    private static String truth(Code code, boolean value) {
        return code.constant(ScalarValue.bool(value));
    }

    private static boolean sequenceType(ValueType type) { return sequenceMember(type) != null; }

    private static boolean packedType(ValueType type) {
        var payload = type instanceof ValueType.OptionalValue optional ? optional.element() : type;
        if (payload instanceof ValueType.Sequence sequence) payload = sequence.element();
        return payload instanceof ValueType.Tensor;
    }

    private static ValueType.Sequence sequenceMember(ValueType type) {
        var payload = type instanceof ValueType.OptionalValue optional ? optional.element() : type;
        return payload instanceof ValueType.Sequence sequence ? sequence : null;
    }

    private static ValueType.Tensor optionalTensorMember(ValueType type) {
        return type instanceof ValueType.OptionalValue optional && optional.element() instanceof ValueType.Tensor tensor ? tensor : null;
    }

    private static RepeatPort port(String name, ValueType.Tensor type) {
        var descriptor = type == null ? null : type.descriptor();
        if (descriptor != null) Onnx.checkTensorShape(descriptor);
        return new RepeatPort(name, descriptor);
    }

    private static String argument(List<String> arguments, int at) {
        return at >= arguments.size() || arguments.get(at).isEmpty() ? null : arguments.get(at);
    }

    private static ValueType.Tensor member(ValueType.Sequence type) {
        if (type.element() instanceof ValueType.Tensor tensor) return tensor;
        return unsupported();
    }

    private static ValueType.Tensor asTensor(ValueType type) {
        if (type == null || type instanceof ValueType.Tensor) return (ValueType.Tensor) type;
        return unsupported();
    }

    private static ValueType.Tensor tensor(DataType dtype, Shape shape) { return new ValueType.Tensor(new TensorDescriptor(dtype, shape)); }

    private static RepeatKernel close(RepeatKernel.Builder block) {
        var result = block.build();
        return result == null ? unsupported() : result;
    }

    private static <T> T unsupported() { throw new UnsupportedRegion(); }

    private static final class UnsupportedRegion extends RuntimeException {
        private static final long serialVersionUID = 1L;
        UnsupportedRegion() { super(null, null, false, false); }
    }
}
