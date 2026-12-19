package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.CollectionAdjoints;
import io.github.pho001.synaptik.artifact.GraphAnnotations;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelMetadata;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.SequenceAdjoints;
import io.github.pho001.synaptik.artifact.SplitSequenceAdjoints;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.StoredValue;
import io.github.pho001.synaptik.artifact.StructuredAdjoints;
import io.github.pho001.synaptik.artifact.StructuredGraph.*;
import io.github.pho001.synaptik.artifact.StructuredOps;
import io.github.pho001.synaptik.artifact.StructuredRandom;
import io.github.pho001.synaptik.artifact.StructuredValueReplay;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.SparseTensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TypeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.ml.FittedValues;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorExpressions;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpression;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.ExpressionDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.UncheckedIOException;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalLong;
import java.util.Set;
import java.util.function.Consumer;
import java.util.function.Function;
import java.util.function.Supplier;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

/** Converts collection/control nodes to native SSA and captures contiguous dense tensor kernels. */
final class OnnxStructuredImport {
    private static final ValueType.Tensor BOOL = new ValueType.Tensor(new TensorDescriptor(DataType.BOOL, Shape.of()));
    private static final Map<String, Kind> BUILTINS = Map.ofEntries(
            Map.entry("SequenceEmpty", Kind.SEQUENCE_EMPTY), Map.entry("SequenceConstruct", Kind.SEQUENCE_CONSTRUCT),
            Map.entry("SequenceInsert", Kind.SEQUENCE_INSERT), Map.entry("SequenceErase", Kind.SEQUENCE_ERASE),
            Map.entry("SequenceAt", Kind.SEQUENCE_AT), Map.entry("SequenceLength", Kind.SEQUENCE_LENGTH),
            Map.entry("Optional", Kind.OPTIONAL), Map.entry("OptionalHasElement", Kind.OPTIONAL_HAS_ELEMENT),
            Map.entry("OptionalGetElement", Kind.OPTIONAL_GET_ELEMENT),
            Map.entry("ConcatFromSequence", Kind.CONCAT_FROM_SEQUENCE), Map.entry("SplitToSequence", Kind.SPLIT_TO_SEQUENCE));
    private static final Set<String> TEXT_OPS = Set.of("StringConcat", "StringSplit", "RegexFullMatch", "StringNormalizer");
    private static final Set<String> MAP_OPS = Set.of("ZipMap", "DictVectorizer", "CastMap", "CategoryMapper");
    private final OnnxLocalFunctions.Expanded expanded;
    private final Map<NodeProto, OnnxLocalFunctions.Node> semantics;
    private final Map<NodeProto, Step> importedInstructions = new IdentityHashMap<>();
    private final Map<If, String> unnormalizedPredicates = new IdentityHashMap<>();
    private final Map<Block, OnnxGradientRouting.NestedOrigin> nestedOrigins = new IdentityHashMap<>();
    private final boolean trackNestedOrigins;
    private final Map<GraphProto, GradientCaptures> gradientCaptures = new IdentityHashMap<>();
    private final Set<GraphProto> gradientBodies = Collections.newSetFromMap(new IdentityHashMap<>());
    private final Map<NodeProto, OnnxImport.NativeInvocation> retainedInvocations = new IdentityHashMap<>();
    private final Map<NodeProto, OnnxImport.NativeInvocation> checkedInvocations = new IdentityHashMap<>();
    private final Map<NodeProto, DenseCapture> retainedExpressions = new IdentityHashMap<>();
    private final Map<GraphProto, Map<String, OnnxImport.NativeLiteral>> retainedLiterals = new IdentityHashMap<>();
    private final Map<NodeProto, OnnxImport.RetainedEffect> retainedRandom = new IdentityHashMap<>();
    private final Map<Step, OnnxImport.TensorSchedule> modifierKernels = new IdentityHashMap<>();
    private boolean foldedGeometryOperands;
    private int replayedNodes;
    private final long ir;
    private final OnnxExternalData external;
    private final List<StateEntry> entries = new ArrayList<>();
    private final Map<String, MemorySegment> payloads = new LinkedHashMap<>();
    private final Set<String> replayBufferLinks = new HashSet<>();
    private final Map<String, StoredValue> storedValues = new LinkedHashMap<>();
    private StateEntry rng;
    private int kernels;
    private long savedBytes;
    private final List<GraphAnnotations.DeviceConfiguration> configurations;
    private final Set<String> privateState;
    private final Map<String, StateLink> aliases;
    private final Map<String, StateLink> links = new LinkedHashMap<>();
    private final String prefix;

    private OnnxStructuredImport(OnnxLocalFunctions.Expanded expanded, long ir,
                                 List<GraphAnnotations.DeviceConfiguration> configurations, OnnxExternalData external,
                                 Set<String> privateState, Map<String, StateLink> aliases, String prefix) {
        this.expanded = expanded;
        semantics = new IdentityHashMap<>(expanded.nodes());
        trackNestedOrigins = semantics.keySet().stream().anyMatch(OnnxGradient::matches);
        this.ir = ir;
        this.external = external;
        this.configurations = configurations;
        this.privateState = privateState;
        this.aliases = aliases;
        this.prefix = prefix;
    }

    static boolean usesStructuredValues(GraphProto graph) {
        return graph.getQuantizationAnnotationCount() != 0
                || graph.getInputList().stream().anyMatch(OnnxStructuredImport::composite)
                || graph.getOutputList().stream().anyMatch(OnnxStructuredImport::composite)
                || graph.getValueInfoList().stream().anyMatch(OnnxStructuredImport::composite)
                || graph.getInitializerList().stream().anyMatch(tensor -> OnnxValueTypes.specialDtype(tensor.getDataType()))
                || graph.getSparseInitializerList().stream().anyMatch(tensor -> OnnxValueTypes.specialDtype(tensor.getValues().getDataType()))
                || graph.getNodeList().stream().anyMatch(OnnxStructuredImport::usesStructuredValues);
    }

    static boolean usesStructuredValues(NodeProto node) {
        return (node.getDomain().isEmpty() || node.getDomain().equals("ai.onnx"))
                        && (BUILTINS.containsKey(node.getOpType()) || node.getOpType().equals("SequenceMap")
                        || TEXT_OPS.contains(node.getOpType()) || node.getOpType().equals("ImageDecoder") || isValueConstant(node))
                || node.getDomain().equals("ai.onnx.ml") && MAP_OPS.contains(node.getOpType())
                || OnnxTextAndMaps.declaresHostLabels(node)
                || stringClassifier(node) || valueIdentity(node) || extendedBuiltin(node)
                || OnnxMapAdjointOps.matches(node)
                || OnnxSequenceAdjointOps.matches(node)
                || OnnxNativeConversions.declaredNative(node)
                || OnnxImport.subgraphs(node).stream().anyMatch(OnnxStructuredImport::usesStructuredValues);
    }

    private static boolean stringClassifier(NodeProto node) {
        return node.getDomain().equals("ai.onnx.ml")
                && switch (node.getOpType()) {
                    case "LinearClassifier", "SVMClassifier", "TreeEnsembleClassifier" ->
                            node.getAttributeList().stream().anyMatch(attr -> attr.getName().equals("classlabels_strings"));
                    default -> false;
                };
    }

    private static boolean extendedBuiltin(NodeProto node) {
        return node.getDomain().equals(OnnxMapAdjointOps.DOMAIN) && switch (node.getOpType()) {
            case "Optional", "OptionalHasElement", "OptionalGetElement", "SequenceEmpty", "SequenceConstruct",
                 "SequenceInsert", "SequenceErase", "SequenceAt", "SequenceLength" -> true;
            default -> false;
        };
    }

    private static boolean valueIdentity(NodeProto node) {
        return node.getDomain().equals(OnnxMapAdjointOps.DOMAIN) && node.getOpType().equals("ValueIdentity");
    }

    private static boolean composite(ValueInfoProto port) {
        var type = port.getType();
        return type.hasOptionalType() || type.hasSequenceType() || type.hasMapType() || type.hasSparseTensorType()
                || type.hasTensorType() && OnnxValueTypes.specialDtype(type.getTensorType().getElemType());
    }

    private static boolean isValueConstant(NodeProto node) {
        return node.getOpType().equals("Constant") && node.getAttributeList().stream().anyMatch(attr ->
                attr.getName().equals("value_string") || attr.getName().equals("value_strings")
                        || attr.hasT() && OnnxValueTypes.specialDtype(attr.getT().getDataType())
                        || attr.hasSparseTensor() && OnnxValueTypes.specialDtype(attr.getSparseTensor().getValues().getDataType()));
    }

    static ModelArtifact convert(OnnxLocalFunctions.Expanded expanded, long ir, ModelMetadata metadata,
                                 List<GraphAnnotations.DeviceConfiguration> configurations, OnnxExternalData external) {
        require(!expanded.graph().getName().isEmpty() && expanded.graph().getOutputCount() != 0,
                "Graph needs a name and at least one output");
        var capture = capture(expanded, ir, configurations, external, Set.of(), Map.of(), "");
        var program = program(capture.graph(), metadata, configurations);
        return new ModelArtifact(program, StateSnapshot.copyOf(capture.graph().schema(), capture.payloads()));
    }

    record StateLink(String name, ValueType type) {}

    record Capture(StructuredGraph graph, Map<String, MemorySegment> payloads,
                   Map<String, StateLink> links, Map<String, StoredValue> storedValues) {}

    static Capture capture(OnnxLocalFunctions.Expanded expanded, long ir,
                           List<GraphAnnotations.DeviceConfiguration> configurations, OnnxExternalData external,
                           Set<String> privateState, Map<String, StateLink> aliases, String prefix) {
        var reader = new OnnxStructuredImport(expanded, ir, configurations, external, privateState, aliases, prefix);
        var root = reader.region(expanded.graph(), null, false);
        return new Capture(new StructuredGraph(root, new StateSchema(reader.entries)), Map.copyOf(reader.payloads),
                Map.copyOf(reader.links), Map.copyOf(reader.storedValues));
    }

    static ModelProgram program(StructuredGraph graph, ModelMetadata metadata,
                                List<GraphAnnotations.DeviceConfiguration> configurations) {
        var root = graph.root();
        var program = ModelProgram.structured(graph).withPortNames(
                root.inputs().stream().map(Port::name).toList(), root.outputs().stream().map(Port::name).toList())
                .withMetadata(metadata);
        return configurations.isEmpty() ? program : program.withAnnotations(new GraphAnnotations(Map.of(), configurations));
    }

    private Block region(GraphProto graph, Region parent, boolean loopBody) {
        return region(graph, parent, loopBody, null, null, List.of());
    }

    private Block region(GraphProto graph, Region parent, boolean loopBody, Port phaseInput,
                         OnnxFlexAttention.PhasePorts phasePorts, List<ValueType> inferredFormals) {
        require(graph.getUnknownFields().asMap().isEmpty(),
                "Unsupported structured ONNX graph fields: " + graph.getName());
        var quantization = OnnxGraphAnnotations.readQuantization(graph);
        require(graph.getInputCount() <= Onnx.MAX_NODES && graph.getOutputCount() <= Onnx.MAX_NODES
                        && (long) graph.getInitializerCount() + graph.getSparseInitializerCount() <= Onnx.MAX_NODES,
                "ONNX graph exceeds the 10,000-entry limit");
        var modifierDimensions = phaseInput == null ? null : new HashMap<String, Dimension>();
        if (phaseInput != null) phasePorts.input().check(phaseInput.type(), modifierDimensions);
        var region = new Region(graph, parent, loopBody, phaseInput, inferredFormals);
        if (region.modifierScope) {
            // A local initializer named by metadata must not be separately folded into a
            // kernel and then emitted again under the quantization/placement reference.
            var anchors = new LinkedHashSet<String>();
            OnnxGraphAnnotations.quantizationReferences(graph, anchors);
            for (var node : graph.getNodeList()) {
                for (var placement : node.getDeviceConfigurationsList())
                    for (var shard : placement.getShardingSpecList()) anchors.add(shard.getTensorName());
                for (var child : OnnxImport.subgraphs(node))
                    if (OnnxGraphAnnotations.requiresScope(child)) anchors.addAll(OnnxImport.freeNames(child));
            }
            anchors.forEach(region::materialize);
        }
        var nodes = graph.getNodeList();
        for (int start = 0; start < nodes.size();) {
            var node = nodes.get(start);
            try {
                if (OnnxGradient.matches(node)) {
                    new GradientImport(region, node).lower();
                    start++;
                } else if (stringClassifier(node)) {
                    region.classifier(node);
                    start++;
                } else if (region.denseGradientControl(node)) {
                    for (String ref : references(node)) region.materialize(ref);
                    var effect = region.kernel(List.of(node), new LinkedHashSet<>(node.getOutputList()));
                    if (!region.controlTargets.contains(node)) region.deferEffect(node, effect);
                    start++;
                } else if (isStructured(node, region)) {
                    for (String ref : references(node)) region.materialize(ref);
                    int stateStart = entries.size();
                    var operation = step(node, region);
                    var map = operation instanceof SequenceMap sequence ? sequence : null;
                    boolean control = operation instanceof Loop || operation instanceof If || operation instanceof Scan;
                    if (!(operation instanceof Annotated)) operation = annotateOperation(node, operation);
                    if (region.randomTapes.containsKey(node) && controlNode(node)) region.deferEffect(node, operation);
                    region.add(operation);
                    var imported = operation instanceof Annotated annotated ? annotated.operation() : operation;
                    if (control) {
                        region.controlStages.put(node, operation);
                        importedInstructions.put(node, operation);
                    } else if (map != null) importedInstructions.put(node, operation);
                    else if (imported instanceof Builtin || imported instanceof ValueConstant) importedInstructions.put(node, imported);
                    if (map != null) {
                        boolean random = stochastic(node);
                        var local = random ? entries.subList(stateStart, entries.size()).stream()
                                .filter(entry -> entry.role() != StateRole.RNG).toList() : List.<StateEntry>of();
                        region.mapStages.put(node, new Region.MapStage(operation, random && StructuredOps.hasRandomUpdates(map.body()), local));
                    }
                    start++;
                } else {
                    int end = start + 1;
                    boolean standalone = region.deferredDirect(node);
                    if (!standalone && !region.gradientBoundaries.contains(node)) while (end < nodes.size()
                            && !region.gradientBoundaries.contains(nodes.get(end))
                            && !isStructured(nodes.get(end), region) && !region.deferredDirect(nodes.get(end))) end++;
                    var live = new LinkedHashSet<String>();
                    for (int index = start; index < end; index++)
                        for (String name : nodes.get(index).getOutputList())
                            if (!name.isEmpty() && region.lastUse.getOrDefault(name, -1) >= end) live.add(name);
                    var operation = region.kernel(nodes.subList(start, end), live);
                    if (standalone) region.deferEffect(node, operation);
                    start = end;
                }
            } catch (IllegalArgumentException | IllegalStateException failure) {
                var where = semantics.get(node);
                throw new IllegalArgumentException(where.path() + " (" + node.getOpType() + "): " + failure.getMessage(), failure);
            }
        }
        var outputs = new ArrayList<Port>(graph.getOutputCount());
        for (var declaration : graph.getOutputList()) {
            String name = declaration.getName();
            region.materialize(name);
            var actual = region.type(name);
            if (phaseInput != null) phasePorts.output().check(actual, modifierDimensions);
            var declared = phaseInput == null && declaration.hasType() ? OnnxValueTypes.read(declaration.getType()) : actual;
            outputs.add(new Port(name, loopBody && !(declared instanceof ValueType.Tensor) ? OnnxValueTypes.unranked(declared) : declared));
        }
        for (var annotation : quantization) {
            region.materialize(annotation.tensor());
            for (var parameter : annotation.parameters().values()) region.materialize(parameter);
            if (region.modifierScope) {
                region.type(annotation.tensor());
                for (String parameter : annotation.parameters().values()) region.type(parameter);
            }
        }
        // Even a dead initializer must undergo dtype, payload and external-sidecar admission.
        for (String name : region.initializers.keySet()) if (!region.checkedInitializers.contains(name))
            region.materialize(name);
        var description = graph == expanded.graph() && prefix.isEmpty() ? Optional.<GraphAnnotations.Region>empty()
                : OnnxGraphAnnotations.regionDescription(graph);
        var block = new Block(region.inputs, region.steps, outputs, description, quantization);
        if (parent != null && trackNestedOrigins) {
            var declared = new HashMap<String, ValueInfoProto>();
            for (var ports : List.of(graph.getInputList(), graph.getValueInfoList(), graph.getOutputList()))
                for (var port : ports) if (port.hasType()) declared.put(port.getName(), port);
            var initializers = new HashSet<String>();
            for (var literal : graph.getInitializerList()) initializers.add(literal.getName());
            for (var literal : graph.getSparseInitializerList()) initializers.add(literal.getValues().getName());
            nestedOrigins.put(block, new OnnxGradientRouting.NestedOrigin(region.producers, declared,
                    retainedLiterals.getOrDefault(graph, Map.of()), initializers));
        }
        return block;
    }

    private Step annotateOperation(NodeProto node, Step operation) {
        if (!OnnxGraphAnnotations.annotated(node)) return operation;
        require(node.getDeviceConfigurationsCount() == 0 || ir >= 11, "ONNX node device configurations require IR 11");
        var positions = new LinkedHashMap<String, Integer>();
        var description = OnnxGraphAnnotations.readNode(node, name -> positions.computeIfAbsent(name, ignored -> positions.size()));
        return new Annotated(operation, new GraphAnnotations(Map.of(0, description), configurations),
                List.copyOf(positions.keySet()));
    }

    private record DenseStage(Step operation, List<Port> outputs, Set<String> hiddenValues) {}
    private record ScopedPhase(String input, If selection, OnnxFlexAttention.PhasePorts contract) {}
    private record ScopedStage(List<Step> steps, OnnxFlexAttention.ScopedPlan plan, List<String> operands,
                               Map<String, ScopedPhase> phases, int wireSize) {}

    private boolean isStructured(NodeProto node, Region region) {
        if (OnnxGradient.matches(node) || semantics.get(node).alias() || stringClassifier(node)
                || valueIdentity(node) || extendedBuiltin(node)) return true;
        if (OnnxFlexAttention.needsScope(node)) return true;
        var op = node.getOpType();
        if (node.getDomain().isEmpty()) {
            if (BUILTINS.containsKey(op) || op.equals("If") || op.equals("Loop") || op.equals("Identity")
                    || op.equals("Scan") || op.equals("SequenceMap") || op.equals("ImageDecoder")
                    || TEXT_OPS.contains(op) || isValueConstant(node)) return true;
            if (op.equals("Constant") && node.getOutputCount() == 1
                    && region.annotation(node.getOutput(0)) instanceof ValueType.SparseTensor
                    && node.getAttributeList().stream().anyMatch(AttributeProto::hasSparseTensor)) return true;
        } else if (node.getDomain().equals("ai.onnx.ml") && MAP_OPS.contains(op)) return true;
        return OnnxMapAdjointOps.matches(node) || OnnxSequenceAdjointOps.matches(node) || OnnxNativeConversions.declaredNative(node)
                || OnnxTextAndMaps.declaresHostLabels(node)
                || isTypedOperator(node)
                && (node.getInputList().stream().map(region::typeHint).anyMatch(OnnxStructuredImport::hostOnly)
                    || node.getOutputList().stream().map(region::annotation).anyMatch(OnnxStructuredImport::hostOnly));
    }

    private static boolean isTypedOperator(NodeProto node) {
        return OnnxTextAndMaps.possible(node) || OnnxComplexOps.possible(node) || OnnxNativeIndexing.possible(node)
                || OnnxNativeConversions.possible(node) || OnnxNativeUpdates.possible(node) || OnnxNativeUnique.possible(node)
                || OnnxNativeResize.possible(node) || OnnxNativeGridSample.possible(node);
    }

    private static boolean hostOnly(ValueType type) { return type != null && !(type instanceof ValueType.Tensor);
    }

    private static Set<String> references(NodeProto node) {
        var names = new LinkedHashSet<>(node.getInputList());
        if (OnnxGradient.matches(node)) OnnxGradient.addReferences(node, names);
        for (var child : OnnxImport.subgraphs(node)) names.addAll(OnnxImport.freeNames(child));
        names.remove("");
        return names;
    }

    private static int replayRegionSize(NodeProto node) {
        int size = 1;
        for (var body : OnnxImport.subgraphs(node))
            for (var child : body.getNodeList()) size += replayRegionSize(child);
        return size;
    }

    private record GradientCaptures(Set<String> coordinates, Map<String, Boolean> objectives) {}

    private GradientCaptures capturedGradient(GraphProto graph) {
        var known = gradientCaptures.get(graph);
        if (known != null) return known;
        var coordinates = new HashSet<String>();
        var objectives = new HashMap<String, Boolean>();
        for (var node : graph.getNodeList()) {
            if (OnnxGradient.matches(node)) {
                var signature = OnnxGradient.signature(node, semantics.get(node).opset());
                bindableCoordinates(signature, node, coordinates::add);
                objectives.merge(signature.target(), OnnxGradient.replaces(signature, node), Boolean::logicalOr);
            }
            for (var child : OnnxImport.subgraphs(node)) {
                var captures = capturedGradient(child);
                coordinates.addAll(captures.coordinates());
                captures.objectives().forEach((name, replaced) -> objectives.merge(name, replaced, Boolean::logicalOr));
            }
        }
        if (!coordinates.isEmpty() || !objectives.isEmpty()) {
            var local = OnnxImport.definitions(graph);
            coordinates.removeAll(local);
            objectives.keySet().removeAll(local);
        }
        var captures = new GradientCaptures(Set.copyOf(coordinates), Map.copyOf(objectives));
        gradientCaptures.put(graph, captures);
        return captures;
    }

    private static void bindableCoordinates(OnnxGradient.Signature signature, NodeProto node, Consumer<String> retain) {
        signature.xs().forEach(retain);
        for (int i = 0; i < signature.zs().size(); i++) {
            var name = signature.zs().get(i);
            if (!name.equals(node.getInput(signature.xs().size() + i))) retain.accept(name);
        }
    }

    private record DenseCapture(Region scope, Map<String, Tensor> expressions, boolean unpinned) {}

    private record MaskPlan(Step forward, Function<Set<String>, ? extends Step> retain,
                            Function<Step, List<Step>> initializers) {
        static MaskPlan record(Step step, Function<String, ValueType> enclosingType, Supplier<String> names) {
            return switch (MaskObservation.operation(step)) {
                case Loop loop -> {
                    var masks = StructuredAdjoints.recordLoopMasks(loop, enclosingType, names);
                    yield new MaskPlan(masks.forward(), masks::retaining, selected -> masks.initializers((Loop) selected));
                }
                case Scan scan -> {
                    var masks = StructuredAdjoints.recordScanMasks(scan, enclosingType, names);
                    yield new MaskPlan(masks.forward(), masks::retaining, _ -> List.of());
                }
                default -> throw new AssertionError(step);
            };
        }
    }

    private record MaskObservation(Step original, MaskPlan masks, Step published) {
        static Step operation(Step step) {
            return step instanceof Annotated annotated ? annotated.operation() : step;
        }

        Step atSite(Step replacement) {
            return original instanceof Annotated annotated
                    ? new Annotated(replacement, annotated.descriptions(), annotated.ports()) : replacement;
        }
    }

    private final class Region {
        final Region parent;
        final Map<String, NodeProto> producers = new HashMap<>();
        final Map<String, Step> replayable = new HashMap<>();
        final Map<String, Kernel> generatedKernels = new HashMap<>();
        final Map<Tensor, StateEntry> importedBuffers = new IdentityHashMap<>();
        final Map<String, String> replayBuffers = new HashMap<>();
        final Set<NodeProto> rebindableControls = Collections.newSetFromMap(new IdentityHashMap<>());
        final Map<NodeProto, MapStage> mapStages = new IdentityHashMap<>();
        final Map<NodeProto, Step> controlStages = new IdentityHashMap<>();
        final Map<NodeProto, DenseStage> denseStages = new IdentityHashMap<>();
        final Map<NodeProto, ScopedStage> scopedStages = new IdentityHashMap<>();
        final Map<NodeProto, ClassifierStage> classifierStages = new IdentityHashMap<>();
        final Map<NodeProto, String> mapStarts = new IdentityHashMap<>();
        final Map<NodeProto, List<String>> mapTapes = new IdentityHashMap<>();
        final Map<NodeProto, Map<List<String>, Kernel>> replayStateReads = new IdentityHashMap<>();
        final Map<NodeProto, OnnxImport.RandomTape> randomTapes = new IdentityHashMap<>();
        final Map<NodeProto, Step> deferredEffects = new IdentityHashMap<>();
        final Set<NodeProto> gradientBoundaries = Collections.newSetFromMap(new IdentityHashMap<>());
        final Set<NodeProto> gradientCone = Collections.newSetFromMap(new IdentityHashMap<>());
        final Set<NodeProto> controlTargets = Collections.newSetFromMap(new IdentityHashMap<>());
        final Map<Step, MaskObservation> observedRegions = new IdentityHashMap<>();
        final Map<NodeProto, List<String>> controlTapes = new IdentityHashMap<>();
        final GraphProto graph;
        final List<Port> inputs = new ArrayList<>();
        final List<Step> steps = new ArrayList<>();
        final Map<String, ValueType> values;
        final Map<String, Object> initializers = new LinkedHashMap<>();
        final Map<String, Step> guarded = new HashMap<>();
        final Set<String> checkedInitializers = new HashSet<>();
        final Set<String> gradientInitializers = new HashSet<>();
        final Map<String, Integer> lastUse = new HashMap<>();
        final Map<String, ValueInfoProto> annotations = new HashMap<>();
        final boolean loopBody;
        final boolean modifierScope;
        private Set<String> reservedNames;

        ValueType annotation(String name) {
            var info = annotations.get(name);
            return info != null && info.hasType() ? OnnxValueTypes.read(info.getType()) : null;
        }

        ValueType typeHint(String name) {
            var typed = values.get(name);
            if (typed != null) return typed;
            if (initializers.get(name) instanceof TensorProto tensor && OnnxValueTypes.specialDtype(tensor.getDataType()))
                return OnnxValueTypes.readTensor(tensor.getDataType(), OnnxValueLiterals.shape(tensor));
            if (initializers.get(name) instanceof SparseTensorProto sparse && OnnxValueTypes.specialDtype(sparse.getValues().getDataType())) {
                var annotated = annotation(name);
                if (annotated != null) return annotated;
                return ((ValueType.SparseSpecial) OnnxSparse.read(sparse).type()).tensor();
            }
            return annotation(name);
        }

        Region(GraphProto graph, Region parent, boolean loopBody, Port phaseInput, List<ValueType> inferredFormals) {
            this.graph = graph;
            this.loopBody = loopBody;
            this.parent = parent;
            this.modifierScope = phaseInput != null || parent != null && parent.modifierScope;
            values = parent == null ? new HashMap<>() : new HashMap<>(parent.values);
            for (var tensor : graph.getInitializerList()) initializer(tensor.getName(), tensor);
            require(ir >= 6 || graph.getSparseInitializerCount() == 0, "Sparse initializers require IR 6");
            for (var tensor : graph.getSparseInitializerList()) initializer(tensor.getValues().getName(), tensor);
            var inputNames = new HashSet<String>();
            Map<DynamicDimension, Dimension> scanDimensions = inferredFormals.isEmpty() ? Map.of() : new HashMap<>();
            for (int index = 0; index < graph.getInputCount(); index++) {
                var info = graph.getInput(index);
                String name = info.getName();
                require(inputNames.add(name), "Duplicate ONNX graph input: " + name);
                var initializer = initializers.get(name);
                if (phaseInput != null) {
                    require(initializer == null, "FlexAttention modifier formal cannot also be an initializer: " + name);
                    values.remove(name); // The modifier formal shadows an enclosing value of the same name.
                    add(OnnxFlexAttention.identity(phaseInput, name));
                    continue;
                }
                if (initializer != null) {
                    if (ir >= 4) {
                        require(graph == expanded.graph(), "Overridable initializers are only supported on the root graph: " + name);
                        guardedInput(name, OnnxValueTypes.read(info.getType()), index, initializer, Kind.DEFAULT_INPUT);
                        initializers.remove(name);
                    }
                    continue;
                }
                ValueType type;
                if (inferredFormals.isEmpty()) type = OnnxValueTypes.read(info.getType());
                else {
                    require(inputs.size() < inferredFormals.size(), "Scan body signature differs from the node");
                    type = scan8Formal(info, inferredFormals.get(inputs.size()), scanDimensions);
                }
                if (loopBody && !(type instanceof ValueType.Tensor)) type = OnnxValueTypes.unranked(type);
                values.put(name, type);
                inputs.add(new Port(name, type));
            }
            if (!inferredFormals.isEmpty())
                require(inputs.size() == inferredFormals.size(), "Scan body signature differs from the node");
            if (!scanDimensions.isEmpty()) for (int i = 0; i < inputs.size(); i++) {
                var port = inputs.get(i);
                var type = bindScan8Dimensions(port.type(), scanDimensions);
                if (type != port.type()) {
                    inputs.set(i, new Port(port.name(), type));
                    values.put(port.name(), type);
                }
            }
            for (var info : graph.getValueInfoList()) annotations.put(info.getName(), info);
            for (var info : graph.getOutputList()) annotations.put(info.getName(), info);
            if (graph == expanded.graph() && !privateState.isEmpty()) {
                var iterator = initializers.entrySet().iterator();
                while (iterator.hasNext()) {
                    var entry = iterator.next();
                    if (!privateState.contains(entry.getKey())) continue;
                    guardedInput(entry.getKey(), annotation(entry.getKey()), 0, entry.getValue(), Kind.STATE_VALUE);
                    iterator.remove();
                }
            }
            for (int index = 0; index < graph.getNodeCount(); index++) {
                var node = graph.getNode(index);
                for (String name : references(node)) lastUse.put(name, index);
                for (String name : node.getOutputList()) if (!name.isEmpty()) producers.put(name, node);
            }
            planRandomTapes();
            for (var info : graph.getOutputList()) {
                lastUse.put(info.getName(), graph.getNodeCount());
            }
            if (graph.getQuantizationAnnotationCount() != 0) {
                var references = new HashSet<String>();
                OnnxGraphAnnotations.quantizationReferences(graph, references);
                for (String reference : references) lastUse.put(reference, graph.getNodeCount());
            }
        }

        private void planRandomTapes() {
            var pending = new ArrayDeque<String>();
            boolean replacement = false;
            for (var node : graph.getNodeList()) if (OnnxGradient.matches(node)) {
                var point = OnnxGradient.signature(node, semantics.get(node).opset());
                pending.add(point.target());
                if (OnnxGradient.replaces(point, node)) replacement = true;
                bindableCoordinates(point, node, this::planCoordinate);
            }
            for (var node : graph.getNodeList()) for (var child : OnnxImport.subgraphs(node)) {
                if (gradientBodies.contains(graph)) gradientBodies.add(child);
                var captures = capturedGradient(child);
                captures.coordinates().forEach(this::planCoordinate);
                for (var objective : captures.objectives().entrySet()) if (producers.containsKey(objective.getKey())) {
                    pending.add(objective.getKey());
                    if (objective.getValue()) replacement = true;
                }
            }
            var mapTargets = Collections.newSetFromMap(new IdentityHashMap<NodeProto, Boolean>());
            while (!pending.isEmpty()) {
                var producer = producers.get(pending.removeLast());
                if (producer == null || !gradientCone.add(producer)) continue;
                gradientBodies.addAll(OnnxImport.subgraphs(producer));
                if (directRandom(producer)) randomTapes.put(producer, new OnnxImport.RandomTape(
                        freshGradientValue(), freshGradientValue(),
                        producer.getOpType().equals("Dropout") ? freshGradientValue() : null));
                else if (controlNode(producer) && stochastic(producer)) {
                    if (OnnxImport.subgraphs(producer).stream().noneMatch(OnnxGraphAnnotations::requiresScope))
                        controlTargets.add(producer);
                    randomTapes.put(producer, new OnnxImport.RandomTape(freshGradientValue(), null, null));
                } else if (producer.getDomain().isEmpty() && producer.getOpType().equals("SequenceMap") && stochastic(producer)) {
                    mapTargets.add(producer);
                }
                pending.addAll(references(producer));
            }
            // A direct sample has no data cotangent. Keep the executed value separate
            // from its pure consumers so a Scan adjoint can bind it as a fixed input.
            if (randomTapes.keySet().stream().anyMatch(OnnxStructuredImport.this::scan8))
                for (var node : randomTapes.keySet()) if (numericSample(node)) gradientBoundaries.add(node);
            if (!replacement || (randomTapes.isEmpty() && mapTargets.isEmpty())) return;
            // Off-target draws only need an entry token for replay of a later target draw.
            boolean earlierThanTarget = false;
            for (var node : graph.getNodeList().reversed()) {
                if (randomTapes.containsKey(node) || mapTargets.contains(node)) earlierThanTarget = true;
                else if (earlierThanTarget && (directRandom(node) || controlNode(node) && stochastic(node)))
                    randomTapes.put(node, new OnnxImport.RandomTape(freshGradientValue(), null, null));
            }
            // A predecessor may not reach y by a data edge, but its inputs can
            // change how far it advances the cursor read by a later target draw.
            for (var effect : randomTapes.keySet()) pending.addAll(references(effect));
            while (!pending.isEmpty()) {
                var producer = producers.get(pending.removeLast());
                if (producer == null || !gradientCone.add(producer)) continue;
                gradientBodies.addAll(OnnxImport.subgraphs(producer));
                pending.addAll(references(producer));
            }
        }

        boolean denseGradientControl(NodeProto node) {
            // Keep a Scan-8 objective's recurrence and its observations at the
            // executed batch-major forward site instead of fusing a local primal.
            if (scan8(node) && (controlTargets.contains(node) || !randomTapes.containsKey(node))) return false;
            if (controlTargets.contains(node)) return tensorControl(node, this);
            // Pure targets and off-target predecessors need the same reusable body,
            // but neither needs the residual publications of an active stochastic target.
            return (gradientCone.contains(node) || randomTapes.containsKey(node)) && controlNode(node)
                    && !OnnxGraphAnnotations.annotated(node)
                    && OnnxImport.subgraphs(node).stream().noneMatch(OnnxGraphAnnotations::requiresScope)
                    && node.getOutputList().stream().noneMatch(annotations::containsKey)
                    && tensorControl(node, this);
        }

        boolean deferredDirect(NodeProto node) {
            var tape = randomTapes.get(node);
            return tape != null && tape.result() == null && directRandom(node);
        }

        private void planCoordinate(String name) {
            isolateCoordinate(name);
            var initializer = initializers.get(name);
            if (initializer instanceof TensorProto tensor && !OnnxValueTypes.specialDtype(tensor.getDataType())
                    || initializer instanceof SparseTensorProto sparse
                    && !(annotation(name) instanceof ValueType.SparseTensor)
                    && !OnnxValueTypes.specialDtype(sparse.getValues().getDataType()))
                gradientInitializers.add(name);
        }

        private void isolateCoordinate(String name) {
            var source = producers.get(name);
            // A native derivative cuts the producer, not every preceding instruction
            // that happened to be fused with it. Child regions may also name the cut.
            if (source != null && !semantics.get(source).alias())
                gradientBoundaries.add(source);
        }

        void deferEffect(NodeProto node, Step step) {
            if (step != null && StructuredOps.hasRandomUpdates(step)) deferredEffects.put(node, step);
        }

        private void guardedInput(String name, ValueType declared, int position, Object initializer, Kind kind) {
            var alias = aliases.get(name);
            if ((privateState.contains(name) || alias != null) && (initializer instanceof SparseTensorProto
                    || initializer instanceof TensorProto tensor && tensor.getDataType() == OnnxValueTypes.STRING)) {
                if (alias == null) {
                    var value = initializer instanceof SparseTensorProto sparse ? storedSparse(sparse)
                            : storedText((TensorProto) initializer);
                    alias = new StateLink(prefix + "structured/stored/" + name, value.type());
                    storedValues.put(alias.name(), value);
                }
                var actual = inputView(name, alias.type(), declared);
                if (declared == null) declared = actual;
                require(declared.accepts(actual), "Initializer for " + name + " does not match its input type");
                add(new StoredInput(new Port(name, declared), alias.name(), alias.type(),
                        kind == Kind.DEFAULT_INPUT ? position : -1));
                links.put(name, alias);
                return;
            }
            var hidden = "__synaptik_default_" + steps.size();
            while (!reservedNames().add(hidden)) hidden += "_";
            ValueConstant literal;
            if (initializer instanceof SparseTensorProto sparse) {
                literal = OnnxValueLiterals.sparse(hidden, sparse, external, OnnxStructuredImport.this::saveBuffer);
            } else {
                var tensor = (TensorProto) initializer;
                var type = OnnxValueTypes.readTensor(tensor.getDataType(), OnnxValueLiterals.shape(tensor));
                if (alias != null) {
                    require(alias.type().equals(type), "Incompatible shared ONNX initializer: " + name);
                    var storage = type instanceof ValueType.Tensor numeric ? numeric.descriptor()
                            : OnnxValueLiterals.complexStorage((ValueType.Complex) type);
                    entries.add(new StateEntry(alias.name(), StateRole.BUFFER, storage));
                    literal = new ValueConstant(new Port(hidden, type), List.of(), List.of(alias.name()));
                } else if (type instanceof ValueType.Tensor numeric) {
                    var descriptor = numeric.descriptor();
                    int length = Onnx.tensorBytes(descriptor);
                    require(length <= Onnx.MAX_WEIGHT_BYTES, "Initializer exceeds the ONNX weight limit: " + name);
                    var slot = saveBuffer(descriptor, OnnxTensor.of(tensor.getDataType()).literal(tensor, length, external).data(length));
                    literal = new ValueConstant(new Port(hidden, type), List.of(), List.of(slot));
                } else {
                    literal = OnnxValueLiterals.tensor(hidden, tensor, external, OnnxStructuredImport.this::saveBuffer);
                }
            }
            var actual = inputView(name, literal.output().type(), declared);
            if (declared == null) declared = actual;
            require(declared.accepts(actual), "Initializer for " + name + " does not match its input type");
            add(literal);
            add(new Builtin(kind, List.of(hidden), List.of(new Port(name, declared)), position, false));
            if (graph == expanded.graph() && initializer instanceof TensorProto && !literal.stateNames().isEmpty())
                links.put(name, new StateLink(literal.stateNames().getFirst(), literal.output().type()));
        }

        private ValueType inputView(String name, ValueType actual, ValueType declared) {
            if (declared instanceof ValueType.SparseTensor) return actual;
            return switch (actual) {
                case ValueType.Sparse numeric -> {
                    require(Onnx.tensorBytes(numeric.descriptor()) <= Onnx.MAX_WEIGHT_BYTES,
                            "Dense initializer exceeds the ONNX weight limit: " + name);
                    yield new ValueType.Tensor(numeric.descriptor());
                }
                case ValueType.SparseSpecial special -> {
                    var dense = special.tensor();
                    if (dense instanceof ValueType.Text text)
                        require(ValueType.SparseTensor.indexLimit(text.shape()) <= Onnx.MAX_BYTES,
                                "Dense STRING initializer exceeds the ONNX element limit: " + name);
                    else require(Onnx.tensorBytes(OnnxValueLiterals.complexStorage((ValueType.Complex) dense)) <= Onnx.MAX_WEIGHT_BYTES,
                            "Dense complex initializer exceeds the ONNX weight limit: " + name);
                    yield dense;
                }
                default -> actual;
            };
        }

        private Set<String> reservedNames() {
            if (reservedNames == null) {
                reservedNames = new HashSet<>(values.keySet());
                reservedNames.addAll(initializers.keySet());
                for (var info : graph.getInputList()) reservedNames.add(info.getName());
                for (var info : graph.getOutputList()) reservedNames.add(info.getName());
                for (var info : graph.getValueInfoList()) reservedNames.add(info.getName());
                for (var node : graph.getNodeList()) {
                    reservedNames.addAll(node.getOutputList());
                    reservedNames.addAll(references(node));
                }
            }
            return reservedNames;
        }

        private Step flexAttention(NodeProto node, long opset) {
            var reserved = reservedNames();
            for (var graph : OnnxImport.subgraphs(node)) {
                for (var input : graph.getInputList()) reserved.add(input.getName());
                for (var initializer : graph.getInitializerList()) reserved.add(initializer.getName());
                for (var initializer : graph.getSparseInitializerList()) reserved.add(initializer.getValues().getName());
                for (var child : graph.getNodeList()) reserved.addAll(child.getOutputList());
            }
            require(node.getOutputCount() == 1 && !node.getOutput(0).isEmpty(), "FlexAttention requires a named output");
            require(node.getDeviceConfigurationsCount() == 0,
                    "Placement on the enclosing FlexAttention is not supported with scoped modifiers");
            require(node.getInputCount() == 3 && node.getInputList().stream().noneMatch(String::isEmpty),
                    "FlexAttention requires Q, K and V");
            var inputs = node.getInputList().stream().map(this::port).toList();
            int firstStep = steps.size();
            var definition = OnnxFlexAttention.decode(node, opset);
            var plan = definition.scopedPlan();
            boolean retain = gradientCone.contains(node);
            var phases = retain ? new HashMap<String, ScopedPhase>(2) : null;
            // A statically selected native lexical branch has a direct standard ONNX
            // encoding, including GraphProto quantization and node placement fields.
            var always = StructuredOps.kernel(List.of(), List.of(freshFlexValue("selected")),
                    ignored -> List.of(Tensor.scalar(ScalarValue.bool(true))));
            add(always);
            var output = plan.lower(inputs, node.getOutput(0), OnnxGraphAnnotations.annotated(node),
                    this::freshFlexValue, this::add, (phase, input) -> {
                var graph = (phase.equals("score_mod") ? definition.score() : definition.probability()).getG();
                var contract = OnnxFlexAttention.PhasePorts.read(graph);
                var body = region(graph, this, false, input, contract, List.of());
                require(body.outputs().getFirst().type().equals(input.type()),
                        "FlexAttention modifier must preserve the phase tensor's element type and extents");
                var passthrough = new Block(List.of(), List.of(), List.of(input));
                var selected = StructuredOps.conditional(always.outputs().getFirst(), body, passthrough,
                        List.of(freshFlexValue(phase + "_output")));
                if (retain) phases.put(phase, new ScopedPhase(input.name(), selected, contract));
                add(selected);
                return selected.outputs().getFirst();
            });
            output = annotateOperation(node, output);
            if (retain) {
                var group = new ArrayList<>(steps.subList(firstStep, steps.size()));
                group.add(output);
                scopedStages.put(node, new ScopedStage(List.copyOf(group), plan, node.getInputList(), Map.copyOf(phases),
                        replayRegionSize(node)));
            }
            return output;
        }

        private String freshFlexValue(String label) {
            var name = "__synaptik_flex_" + label + "_" + steps.size();
            while (!reservedNames().add(name)) name += "_";
            return name;
        }

        String freshGradientValue() {
            String name = "__gradient_" + reservedNames().size();
            while (!reservedNames().add(name)) name += "_";
            return name;
        }

        private void initializer(String name, Object tensor) {
            require(!name.isEmpty() && initializers.putIfAbsent(name, tensor) == null, "Duplicate initializer: " + name);
            values.remove(name);
        }

        void materialize(String name) {
            var initializer = initializers.get(name);
            if (initializer == null || values.containsKey(name)) return;
            if (initializer instanceof TensorProto tensor && OnnxValueTypes.specialDtype(tensor.getDataType())) {
                add(OnnxValueLiterals.tensor(name, tensor, external, OnnxStructuredImport.this::saveBuffer));
            } else if (initializer instanceof SparseTensorProto sparse && annotation(name) instanceof ValueType.SparseTensor) {
                add(OnnxValueLiterals.sparse(name, sparse, external, OnnxStructuredImport.this::saveBuffer));
            } else if (initializer instanceof SparseTensorProto sparse && OnnxValueTypes.specialDtype(sparse.getValues().getDataType())) {
                add(OnnxValueLiterals.denseSpecialSparse(name, sparse, external, OnnxStructuredImport.this::saveBuffer));
            } else {
                kernel(List.of(), Set.of(name));
            }
            checkedInitializers.add(name);
        }

        ValueType type(String name) {
            var type = values.get(name);
            require(type != null, "Unknown ONNX value: " + name);
            return type;
        }

        Port port(String name) { return new Port(name, type(name)); }

        Port predicate(String name) {
            var source = port(name);
            require(source.type() instanceof ValueType.Tensor tensor
                            && tensor.descriptor().hasSameElementType(BOOL.descriptor()),
                    "If condition must contain one BOOL element");
            if (source.type().equals(BOOL)) return source;
            var output = "__synaptik_predicate_" + steps.size();
            while (!reservedNames().add(output)) output += "_";
            var scalar = StructuredOps.kernel(List.of(source), List.of(output),
                    operands -> List.of(operands.getFirst().reshape(Shape.scalar())));
            add(scalar);
            generatedKernels.put(output, scalar);
            return scalar.outputs().getFirst();
        }

        ValueType annotated(String name, ValueType fallback) {
            var info = annotations.get(name);
            if (info == null || !info.hasType()) return fallback;
            var type = OnnxValueTypes.read(info.getType());
            if (loopBody && !(type instanceof ValueType.Tensor)) type = OnnxValueTypes.unranked(type);
            require(type.accepts(fallback) || fallback.accepts(type), "Annotation for " + name + " has incompatible type");
            return type;
        }

        void add(Step step) {
            steps.add(step);
            var operation = step instanceof Annotated annotated ? annotated.operation() : step;
            if (!operation.outputs().isEmpty()) {
                var name = operation.outputs().getFirst().name();
                var source = producers.get(name);
                if (operation instanceof StoredInput || operation instanceof Builtin builtin
                        && (builtin.kind() == Kind.DEFAULT_INPUT || builtin.kind() == Kind.STATE_VALUE)) guarded.put(name, operation);
                else if (source != null && (operation instanceof Builtin || operation instanceof ValueOperation))
                    replayable.put(name, operation);
            }
            for (var port : step.outputs()) {
                require(values.putIfAbsent(port.name(), port.type()) == null, "Duplicate definition: " + port.name());
            }
        }

        Step replayable(NodeProto source, String output) {
            return producers.get(output) == source ? replayable.get(output) : null;
        }

        String mapRandomStart(NodeProto node, Step primal) {
            return mapStarts.computeIfAbsent(node, ignored -> publishEffectStart(primal, freshGradientValue()));
        }

        String publishEffectStart(Step primal, String name) {
            if (!values.containsKey(name)) {
                var snapshot = StructuredOps.randomState(rng, name);
                // Read the staged value before the effect, not when evaluating Gradient.
                var observed = observedRegions.get(primal);
                steps.add(steps.indexOf(observed == null ? primal : observed.published()), snapshot);
                values.put(name, snapshot.outputs().getFirst().type());
            }
            return name;
        }

        List<String> recordMapPrimal(NodeProto node, SequenceMap original, List<StateEntry> replacedState,
                                     OnnxPackedSequenceOps.TypedRow typed) {
            return mapTapes.computeIfAbsent(node, ignored -> {
                int first = steps.size();
                var operands = new ArrayList<String>();
                var unchanged = new ArrayList<String>();
                var members = new ArrayList<TensorDescriptor>();
                // The replaced body may contain weights pruned from the numerical row.
                // Keep the slots used by its explicit state read.
                var retainedState = new HashSet<String>();
                for (var slots : replayStateReads.getOrDefault(node, Map.of()).keySet()) retainedState.addAll(slots);
                for (var entry : replacedState)
                    if (!retainedState.contains(entry.name()) && !replayBufferLinks.contains(entry.name())
                            && payloads.remove(entry.name()) != null) {
                        entries.remove(entry);
                        savedBytes = Math.subtractExact(savedBytes, entry.byteSize());
                    }
                for (int i = 0; i < original.inputs().size(); i++) {
                    String name = original.inputs().get(i);
                    if (type(name) instanceof ValueType.Sequence sequence) {
                        var packed = CollectionAdjoints.packSequence(name, sequence, freshGradientValue());
                        var layout = CollectionAdjoints.sequenceLayout(name, sequence,
                                List.of(freshGradientValue(), freshGradientValue(), freshGradientValue()));
                        add(packed);
                        add(layout);
                        operands.add(packed.outputs().getFirst().name());
                        layout.outputs().forEach(port -> operands.add(port.name()));
                        members.add(tensor(original.body().inputs().get(i).type()).descriptor());
                    } else {
                        unchanged.add(name);
                    }
                }
                var captures = typed.captures();
                operands.addAll(unchanged);
                operands.addAll(captures);
                var fields = new LinkedHashSet<String>();
                int packedCount = 4 * original.outputs().size();
                for (int i = 0; i < packedCount; i++) fields.add(freshGradientValue());
                var invocation = new OnnxImport.NativeInvocation(operands, List.copyOf(fields),
                        (args, decoder) -> OnnxPackedSequenceOps.lowerMap(typed, members,
                                unchanged.size(), args, decoder, decoder.rng(), mapped -> {
                                    decoder.finishRandom(mapped.nextState());
                                    var tape = mapped.recordedPrimals();
                                    var names = new ArrayList<String>(tape.size() - packedCount);
                                    for (int i = packedCount; i < tape.size(); i++) names.add(freshGradientValue());
                                    decoder.publishPrimal(names, tape.subList(packedCount, tape.size()));
                                }));
                var execution = kernel(OnnxImport.TensorSchedule.nativeOnly(invocation), fields, Map.of(), Map.of(), null);
                var retained = execution.outputs();
                for (int i = 0; i < original.outputs().size(); i++) {
                    var output = original.outputs().get(i);
                    values.remove(output.name());
                    for (var step : CollectionAdjoints.unpackPackedSequence(retained.subList(4 * i, 4 * i + 4),
                            (ValueType.Sequence) output.type(), output.name(), this::freshGradientValue)) add(step);
                }
                var replacement = new ArrayList<>(steps.subList(first, steps.size()));
                steps.subList(first, steps.size()).clear();
                int position = steps.indexOf(original);
                require(position >= 0, "Forward SequenceMap is not scheduled in its lexical region");
                steps.remove(position);
                steps.addAll(position, replacement);
                return retained.stream().map(Port::name).toList();
            });
        }

        record MapStage(Step primal, boolean random, List<StateEntry> localState) {}

        record ClassifierStage(Step primal, ValueOperation labels) {}

        Step kernel(List<NodeProto> nodes, Set<String> publishes) {
            return kernel(nodes, publishes, Map.of(), Map.of(), null);
        }

        void classifier(NodeProto node) {
            require(node.getOutputCount() == 2 && node.getOutputList().stream().noneMatch(String::isEmpty),
                    "Expected classifier label and score outputs");
            var attrs = new Attributes(node);
            var labels = attrs.values.get("classlabels_strings");
            require(labels != null && labels.getType() == AttributeType.STRINGS && labels.getStringsCount() != 0
                            && labels.getStringsList().stream().allMatch(ByteString::isValidUtf8),
                    "Expected nonempty UTF-8 classlabels_strings");
            var integerLabels = node.getOpType().equals("TreeEnsembleClassifier") ? "classlabels_int64s" : "classlabels_ints";
            require(!attrs.values.containsKey(integerLabels), "Cannot specify both integer and string class labels");
            var original = node.getOutput(0);
            String ordinal = freshGradientValue();
            var primal = kernel(List.of(node), new LinkedHashSet<>(node.getOutputList()), Map.of(), Map.of(original, ordinal), null);
            var shape = tensor(type(ordinal)).descriptor().shape();
            long firstOrdinal = node.getOpType().equals("LinearClassifier") && labels.getStringsCount() == 1 ? 1L : 0L;
            var labelStep = FittedValues.classLabels(ordinal, original, shape,
                    labels.getStringsList().stream().map(ByteString::toStringUtf8).toList(), firstOrdinal);
            add(labelStep);
            if (gradientCone.contains(node)) classifierStages.put(node, new ClassifierStage(primal, labelStep));
        }

        private static TensorDescriptor fragmentInput(TensorDescriptor descriptor, Map<Dimension, Dimension> observed) {
            var shape = descriptor.shape();
            if (!shape.isRanked()) return descriptor;
            Dimension[] axes = null;
            for (int i = 0; i < shape.rank(); i++) {
                var axis = shape.dimension(i);
                if (!(axis instanceof ExpressionDimension expression)
                        || expression.expression() instanceof DimensionExpression.Unknown) continue;
                // At this boundary only the produced size is observable. Its formula's operands
                // belong to another kernel, so do not ask this graph to infer missing inputs.
                if (axes == null) axes = shape.dimensions().toArray(Dimension[]::new);
                axes[i] = observed.computeIfAbsent(axis, _ -> OnnxValueTypes.unknown());
            }
            return axes == null ? descriptor : descriptor.withShape(Shape.ofDimensions(axes));
        }

        private Step kernel(List<NodeProto> nodes, Set<String> publishes, Map<String, String> substitutions,
                            Map<String, String> publications, OnnxImport.NativeBindings nativeBindings) {
            return kernel(new OnnxImport.TensorSchedule(nodes), publishes, substitutions, publications, nativeBindings);
        }

        private Step kernel(OnnxImport.TensorSchedule schedule, Set<String> publishes, Map<String, String> substitutions,
                            Map<String, String> publications, OnnxImport.NativeBindings nativeBindings) {
            var inputInfo = new ArrayList<ValueInfoProto>();
            var outputInfo = new ArrayList<ValueInfoProto>();
            var valueInfo = new ArrayList<ValueInfoProto>();
            var dense = new ArrayList<TensorProto>();
            var sparse = new ArrayList<SparseTensorProto>();
            var nativeInputs = new HashMap<String, TensorDescriptor>();
            var observed = new HashMap<Dimension, Dimension>();
            var externals = new LinkedHashSet<String>();
            var defined = new LinkedHashSet<String>();
            for (var node : schedule.nodes()) {
                for (String name : references(node)) if (!defined.contains(name)) externals.add(name);
                for (String name : node.getOutputList()) if (!name.isEmpty()) defined.add(name);
            }
            for (var invocation : schedule.natives()) {
                for (String name : invocation.inputs()) if (!name.isEmpty() && !defined.contains(name)) externals.add(name);
                for (String name : invocation.outputs()) if (!name.isEmpty()) defined.add(name);
            }
            externals.addAll(publishes.stream().filter(name -> !defined.contains(name)).toList());
            var types = new LinkedHashSet<>(defined);
            types.removeAll(publishes);
            for (String name : types) {
                var info = annotations.get(name);
                if (info != null && info.getType().hasTensorType()) valueInfo.add(info);
            }
            // A Gradient coordinate remains an operand of the first imported graph:
            // folding it into a shape, selector, or RNG parameter would erase the cut.
            var arguments = new ArrayList<String>();
            for (String name : externals) {
                if (nativeBindings != null && (nativeBindings.indices().containsKey(name) || nativeBindings.literals().containsKey(name))) continue;
                String binding = substitutions.get(name);
                if (binding != null) {
                    var descriptor = tensor(type(binding)).descriptor();
                    inputInfo.add(ValueInfoProto.newBuilder().setName(name).build());
                    nativeInputs.put(name, fragmentInput(descriptor, observed));
                    arguments.add(binding);
                    continue;
                }
                var initializer = initializers.get(name);
                if (initializer != null && schedule.size() != 0 && gradientInitializers.contains(name)) {
                    materialize(name);
                    initializer = null;
                }
                if (initializer != null && (!values.containsKey(name)
                        || !modifierScope && !publishes.isEmpty() && !publishes.contains(name))) {
                    if (initializer instanceof TensorProto tensor) dense.add(tensor);
                    else sparse.add((SparseTensorProto) initializer);
                    if (ir <= 3) graph.getInputList().stream().filter(p -> p.getName().equals(name)).findFirst()
                            .ifPresent(inputInfo::add);
                    checkedInitializers.add(name);
                } else {
                    var descriptor = tensor(type(name)).descriptor();
                    inputInfo.add(ValueInfoProto.newBuilder().setName(name).build());
                    nativeInputs.put(name, fragmentInput(descriptor, observed));
                    arguments.add(name);
                }
            }
            if (publishes.isEmpty()) {
                if (defined.isEmpty()) return null;
                outputInfo.add(ValueInfoProto.newBuilder().setName(defined.getLast()).build());
            } else for (String name : publishes) outputInfo.add(ValueInfoProto.newBuilder().setName(name).build());
            var source = new OnnxImport.TensorSource("tensor_kernel", schedule, inputInfo, outputInfo, valueInfo,
                    dense, sparse, nativeInputs, nativeBindings,
                    nativeBindings == null ? randomTapes : Map.of(),
                    nativeBindings == null && !controlTargets.isEmpty()
                            ? new OnnxImport.ControlCapture(controlTargets, controlTapes, this::freshGradientValue) : null,
                    publishes.isEmpty());
            boolean retainBody = gradientBodies.contains(graph);
            var captured = new OnnxImport.RetainedKernel[1];
            Consumer<OnnxImport.RetainedKernel> retain =
                    nativeBindings == null && (retainBody || schedule.nodes().stream().anyMatch(
                            node -> gradientCone.contains(node) || randomTapes.containsKey(node)))
                            ? imported -> {
                captured[0] = imported;
                retainedRandom.putAll(imported.random());
                if (!imported.literals().isEmpty())
                    retainedLiterals.computeIfAbsent(graph, ignored -> new HashMap<>()).putAll(imported.literals());
                imported.invocations().forEach((node, invocation) -> {
                    var destination = imported.wantsDimensionChecks() && !(invocation.operation() instanceof OnnxImport.LiteralPlan)
                            ? checkedInvocations : retainedInvocations;
                    destination.put(node, invocation);
                    foldedGeometryOperands |= switch (invocation.operation()) {
                        case OnnxReduction.Plan plan -> plan.foldedAxes();
                        case OnnxShapeOps.Reshape reshape -> reshape.foldedRequest();
                        case OnnxIndexing.Gather gather -> gather.foldedIndices();
                        case OnnxShapeOps.Slice slice -> slice.foldedParameters();
                        case OnnxShapeOps.Singleton singleton -> singleton.foldedAxes();
                        case OnnxPadding.Plan plan -> plan.foldedParameters();
                        case OnnxImport.ExpandPlan plan -> plan.folded();
                        case OnnxImport.TilePlan plan -> plan.folded();
                        case OnnxShapeOps.Split plan -> plan.foldedLengths();
                        case OnnxImport.OneHotPlan plan -> plan.foldedDepth();
                        case OnnxImport.RangePlan ignored -> true;
                        case OnnxImport.TopKPlan plan -> plan.foldedK();
                        case OnnxImport.CenterCropPlan plan -> plan.foldedRequest();
                        case OnnxImport.FillPlan plan -> plan.foldedShape();
                        case OnnxImport.PrefixPlan plan -> plan.foldedAxis();
                        case OnnxGradientRouting.SignalPlan ignored -> true;
                        case OnnxGridImage.AffineGridPlan ignored -> true;
                        case OnnxResize.Plan plan -> plan.legacyScales() == null;
                        case OnnxExtraPooling.UnpoolPlan plan -> plan.geometry().explicitShape();
                        case OnnxImport.PreparedFlex ignored -> true;
                        default -> false;
                    };
                });
            } : null;
            ModelArtifact model;
            try {
                model = OnnxImport.tensorKernel(source, semantics, ir, configurations, external, retain);
            } catch (UncheckedIOException failure) {
                var location = expanded.graphPaths().get(graph);
                if (location == null) throw failure;
                var cause = failure.getCause();
                throw new UncheckedIOException(location + ": " + cause.getMessage(), cause);
            }
            var program = model.program();
            if (captured[0] != null && !captured[0].expressions().isEmpty()) {
                var capture = new DenseCapture(this, captured[0].expressions(), program.dimensions().isEmpty());
                for (var node : schedule.nodes()) {
                    boolean literal = node.getDomain().isEmpty() && node.getOpType().equals("Constant");
                    if ((retainBody || gradientCone.contains(node))
                            && (literal || captured[0].exactExpressions() && !retainedInvocations.containsKey(node)))
                        retainedExpressions.put(node, capture);
                }
            }
            if (captured[0] != null && program.dimensions().isEmpty())
                for (var node : schedule.nodes()) {
                    if (!controlNode(node)) continue;
                    boolean retained = captured[0].random().containsKey(node)
                            || retainedExpressions.containsKey(node) && !OnnxGraphAnnotations.annotated(node)
                            && OnnxImport.subgraphs(node).stream().noneMatch(OnnxGraphAnnotations::requiresScope);
                    if (retained && portableControlGeometry(node)) rebindableControls.add(node);
                }
            var bindings = program.inference().bindings();
            var localEntries = program.inference().schema().entries();
            for (int i = 0; i < bindings.size(); i++) {
                require(!modifierScope || bindings.get(i).updateIndex().isEmpty(),
                        "RNG state updates are not supported in scoped FlexAttention modifiers");
                require(bindings.get(i).updateIndex().isEmpty() || localEntries.get(i).role() == StateRole.RNG,
                        "Only private RNG state can be written by a structured tensor kernel");
            }
            var descriptions = program.annotations().orElse(null);
            if (publishes.isEmpty() && program.inference().forwardOutputCount() == 1
                    && (descriptions == null || descriptions.nodes().isEmpty())
                    && bindings.stream().noneMatch(binding -> binding.updateIndex().isPresent())) return null;
            var nativeGraph = program.inference().graph();
            var outputs = new ArrayList<Port>(publishes.size());
            int index = 0;
            for (String name : publishes)
                outputs.add(new Port(publications.getOrDefault(name, name),
                        new ValueType.Tensor(nativeGraph.graph().value(nativeGraph.forwardOutputs().get(index++)).descriptor())));
            // The synthetic result used to validate an otherwise dead kernel belongs
            // to its export graph only, not to the enclosing executable block.
            if (publishes.isEmpty() && !program.outputNames().isEmpty()
                    && program.outputNames().getFirst().equals(defined.getLast())) index++;
            for (; index < program.outputNames().size(); index++)
                outputs.add(new Port(program.outputNames().get(index),
                        new ValueType.Tensor(nativeGraph.graph().value(nativeGraph.forwardOutputs().get(index)).descriptor())));
            var slots = new LinkedHashMap<String, String>();
            String prefix = OnnxStructuredImport.this.prefix + "structured/k" + kernels++ + "/";
            for (var entry : model.state().schema().entries()) {
                String name;
                if (entry.role() == StateRole.RNG) {
                    name = OnnxStructuredImport.this.prefix + "structured/rng";
                    if (rng == null) {
                        rng = new StateEntry(name, StateRole.RNG, entry.descriptor());
                        charge(rng.byteSize());
                        entries.add(rng);
                        payloads.put(name, model.state().data(entry.name()));
                    } else require(rng.descriptor().equals(entry.descriptor()), "Incompatible structured ONNX RNG state");
                } else {
                    charge(entry.byteSize());
                    name = prefix + entry.name();
                    var linked = new StateEntry(name, entry.role(), entry.descriptor());
                    entries.add(linked);
                    if (captured[0] != null) {
                        var buffer = captured[0].buffers().get(entry.name());
                        if (buffer != null) importedBuffers.put(buffer, linked);
                    }
                    payloads.put(name, model.state().data(entry.name()));
                }
                slots.put(entry.name(), name);
            }
            Step kernel = new Kernel(arguments, outputs, program.inference(), program.dimensions(), slots);
            if (modifierScope && retainBody && captured[0] != null && (descriptions == null || descriptions.nodes().isEmpty())
                    && valueInfo.isEmpty() && program.dimensions().isEmpty() && schedule.natives().isEmpty() && !publishes.isEmpty()) {
                // A portable schedule must be closed over actual native ports, not wire-only literals or pins.
                var nativeSchedule = new OnnxImport.TensorSchedule.Builder();
                var available = new HashSet<>(arguments);
                for (var node : schedule.nodes()) {
                    var invocation = captured[0].invocations().get(node);
                    var dependencies = references(node);
                    if (invocation == null || !available.containsAll(dependencies) || !invocation.inputs().containsAll(dependencies)
                            || invocation.inputs().stream().anyMatch(name -> !name.isEmpty() && !available.contains(name))) {
                        nativeSchedule = null;
                        break;
                    }
                    nativeSchedule.add(invocation);
                    available.addAll(invocation.outputs());
                }
                if (nativeSchedule != null && available.containsAll(publishes))
                    modifierKernels.put(kernel, nativeSchedule.build());
            }
            if (descriptions != null && !descriptions.nodes().isEmpty())
                kernel = new Annotated(kernel, descriptions, List.of());
            add(kernel);
            if (nativeBindings == null && schedule.natives().isEmpty() && substitutions.isEmpty()
                    && publications.isEmpty() && !publishes.isEmpty()) {
                var ports = new HashMap<String, Port>();
                for (var output : outputs) ports.put(output.name(), output);
                Set<String> hidden = null;
                for (var node : schedule.nodes()) {
                    if (!gradientCone.contains(node)) continue;
                    var names = node.getOutputList().stream().filter(name -> !name.isEmpty()).toList();
                    if (names.isEmpty() || !ports.keySet().containsAll(names)
                            || names.size() != outputs.size() && program.dimensions().isEmpty()) continue;
                    if (hidden == null) {
                        var folded = new HashSet<String>(externals);
                        folded.addAll(defined);
                        folded.removeAll(arguments);
                        folded.removeAll(publishes);
                        hidden = Set.copyOf(folded);
                    }
                    denseStages.put(node, new DenseStage(kernel, names.stream().map(ports::get).toList(), hidden));
                }
            }
            return kernel;
        }
    }

    private sealed interface GradientSource permits WireSource, NativeTensorSource, NativeValueSource {
        Region owner();
        java.util.Collection<String> dependencies();
        List<String> outputs();
        Object identity();
        String description();
    }

    private record WireSource(Region owner, NodeProto node) implements GradientSource {
        @Override public java.util.Collection<String> dependencies() { return references(node); }

        @Override public List<String> outputs() { return node.getOutputList(); }
        @Override public Object identity() { return node; }
        @Override public String description() { return node.getOpType(); }
    }

    private record NativeTensorSource(Region owner, OnnxImport.NativeInvocation invocation, Set<String> dependencies,
                                      boolean discrete) implements GradientSource {
        @Override public List<String> outputs() { return invocation.outputs(); }
        @Override public Object identity() { return this; }
        @Override public String description() { return "native tensor step"; }
    }

    private record NativeValueSource(Region owner, List<String> arguments, List<String> outputs, Set<String> dependencies,
                                     boolean discrete, OnnxGradientRouting.NativeValuePlan plan) implements GradientSource {
        @Override public Object identity() { return this; }
        @Override public String description() { return "native value step"; }
    }

    private record GradientVisit<S extends GradientSource>(String name, S source) {}
    private record GradientMapCut(String formal, ValueType.Associative type, String packed) {}
    private record GradientSequenceCut(String formal, ValueType.Sequence type, String packed) {}
    private record GradientResult(int input, String formal, String name) {}

    /** Project active collection paths onto tensor operations; replay the remaining
     * fixed dependencies at the supplied point without giving them cotangents. */
    private final class GradientImport {
        private final Region region;
        private final NodeProto anchor;
        private final OnnxGradient.Signature signature;
        private final LinkedHashMap<String, String> bindings = new LinkedHashMap<>();
        private final Map<String, long[]> nativeIndices = new LinkedHashMap<>();
        private final Map<String, OnnxImport.NativeLiteral> nativeLiterals = new LinkedHashMap<>();
        private final Set<NodeProto> orderedMaps = Collections.newSetFromMap(new IdentityHashMap<>());
        private final Map<NodeProto, OnnxGradientRouting.MapRegion> typedMaps = new IdentityHashMap<>();
        private final Map<String, GradientMapCut> maps = new LinkedHashMap<>();
        private final Map<String, GradientSequenceCut> sequences = new LinkedHashMap<>();
        private final Map<String, String> evaluation = new HashMap<>();
        private final Set<String> changed = new HashSet<>();
        private final Set<String> active = new HashSet<>();
        private final Map<String, GradientSource> sources = new HashMap<>();
        private final Set<String> validations = new LinkedHashSet<>();
        private final List<GradientResult> results = new ArrayList<>();
        private final OnnxPackedSequenceGradient.Cache packed = new OnnxPackedSequenceGradient.Cache();

        GradientImport(Region region, NodeProto gradient) {
            this.region = region;
            anchor = gradient;
            signature = OnnxGradient.signature(gradient, semantics.get(gradient).opset());
            var names = new ArrayList<>(signature.xs());
            names.addAll(signature.zs());
            for (int i = 0; i < names.size(); i++) {
                var formal = names.get(i);
                var actual = gradient.getInput(i);
                var want = type(formal);
                var got = type(actual);
                require(want.accepts(got), "Gradient evaluation input does not match its named type: " + formal);
                boolean derivative = i < signature.xs().size();
                if (derivative) {
                    if (want instanceof ValueType.Associative map) {
                        var replacement = (ValueType.Associative) got;
                        require(CollectionAdjoints.hasFloatingMapValues(map) && CollectionAdjoints.hasFloatingMapValues(replacement),
                                "Gradient differentiated map requires dense floating values without a logical format: " + formal);
                        maps.put(formal, new GradientMapCut(formal, replacement, region.freshGradientValue()));
                    } else if (want instanceof ValueType.Sequence sequence) {
                        require(CollectionAdjoints.hasFloatingMembers(sequence),
                                "Gradient requires a sequence of floating tensors: " + formal);
                    } else require(want instanceof ValueType.Tensor tensor && tensor.descriptor().dataType().isFloating()
                            && !tensor.descriptor().hasLogicalFormat(), "Gradient differentiated input must be floating: " + formal);
                    var result = gradient.getOutput(i);
                    if (!result.isEmpty()) results.add(new GradientResult(i, formal, result));
                    active.add(formal);
                }
                require(evaluation.putIfAbsent(formal, actual) == null, "Gradient inputs must name distinct independent values");
                if (!formal.equals(actual)) changed.add(formal);
                if (got instanceof ValueType.Tensor) bindings.put(formal, actual);
                if (got instanceof ValueType.Sequence sequence && CollectionAdjoints.hasFloatingMembers(sequence))
                    sequences.put(formal, new GradientSequenceCut(formal, sequence, region.freshGradientValue()));
            }
        }

        void lower() {
            require(type(signature.target()) instanceof ValueType.Tensor target && target.descriptor().dataType().isFloating()
                    && !target.descriptor().hasLogicalFormat(), "Gradient requires a floating target y");
            if (results.isEmpty()) return;
            if (!publishCapturedJacobian()) lowerSpecializedObjective();
        }

        private void lowerSpecializedObjective() {
            for (var map : maps.values()) {
                region.add(CollectionAdjoints.packMap(value(map.formal()), map.type(), map.packed()));
                bindings.put(map.packed(), map.packed());
                active.add(map.packed());
            }
            for (var name : signature.xs()) sequencePack(name);
            var original = slice(List.of(signature.target()), name -> false, this::originalSource, false);
            for (var source : original)
                if (source.dependencies().stream().anyMatch(changed::contains))
                    for (var name : source.outputs()) if (!name.isEmpty() && !isCut(name)) changed.add(name);
            var chain = randomChain(original);
            String replayEntry = chain.isEmpty() ? null : chainEntry(chain.getFirst());
            int prefix = nativeEffectPrefix(chain, original);
            if (prefix != 0) {
                replayEntry = replayNativeEffects(chain.subList(0, prefix), replayEntry);
                chain = chain.subList(prefix, chain.size());
            }
            if (replayEntry != null) bind(replayEntry);
            var effects = new ArrayList<String>(chain.size());
            for (var node : chain) {
                if (orderedMaps.contains(node))
                    effects.add(OnnxPackedSequenceGradient.replayMap(node, routingGraph(region), this::sequencePack, packed));
                else effects.add(node.getOutputList().stream().filter(name -> !name.isEmpty() && !isCut(name)).findFirst()
                        .orElseGet(() -> {
                            // A cut replaces a data port, not the lexical effect which precedes another draw.
                            var effect = region.freshGradientValue();
                            sources.put(effect, new WireSource(region, node));
                            return effect;
                        }));
            }
            var closed = slice(List.of(signature.target()), name -> false);
            for (var source : closed) {
                var refs = source.dependencies();
                boolean different = refs.stream().anyMatch(changed::contains);
                boolean derivative = refs.stream().anyMatch(active::contains) && !discrete(source);
                for (var name : source.outputs()) {
                    if (name.isEmpty() || isCut(name)) continue;
                    if (different) changed.add(name);
                    if (derivative && carriesFloat(source.owner().typeHint(name))) active.add(name);
                }
            }

            var fixed = new LinkedHashSet<String>();
            var roots = new ArrayList<String>();
            roots.add(signature.target());
            roots.addAll(effects.reversed());
            var chained = Collections.newSetFromMap(new IdentityHashMap<NodeProto, Boolean>());
            chained.addAll(chain);
            var dense = slice(roots, name -> {
                var source = source(name);
                if (source == null) {
                    if (!region.values.containsKey(name)) return false;
                    fixed.add(name);
                    return true;
                }
                if (source instanceof NativeTensorSource) return false;
                if (source instanceof WireSource wire && (chained.contains(wire.node()) || dense(wire))) return false;
                require(!active.contains(name), "Gradient needs an adjoint for structured " + source.description() + ": " + name);
                fixed.add(name);
                return true;
            });

            replay(fixed, evaluation, this::source);
            // Some projections remove runtime checks (e.g. on map keys or sequence indices).
            if (!validations.isEmpty()) replay(validations, new HashMap<>(evaluation), this::originalSource);
            for (var name : fixed) bind(name);
            var body = new OnnxImport.TensorSchedule.Builder();
            var internal = new HashSet<String>();
            for (var scheduled : dense) {
                for (var name : scheduled.dependencies()) if (!internal.contains(name)) bind(name);
                if (scheduled instanceof NativeTensorSource nativeTensor) {
                    var invocation = nativeTensor.invocation();
                    var outputs = cutOutputs(invocation.outputs());
                    if (outputs != invocation.outputs()) {
                        chargeReplayNode();
                        invocation = new OnnxImport.NativeInvocation(invocation.inputs(), outputs, invocation.operation());
                    }
                    body.add(invocation);
                    internal.addAll(outputs);
                    continue;
                }
                var source = (WireSource) scheduled;
                var originalNode = source.node();
                var originalOutputs = originalNode.getOutputList();
                var outputs = cutOutputs(originalOutputs);
                var tape = randomTape(source);
                var observed = source.owner() == region ? region.controlTapes.get(originalNode) : null;
                boolean ordered = chained.contains(originalNode);
                OnnxImport.RandomReplay replay = null;
                if (tape != null && (tape.result() != null || observed != null || ordered)) {
                    boolean samePoint = !ordered && (tape.result() != null || observed != null)
                            && source.dependencies().stream().noneMatch(changed::contains);
                    if (!ordered) bind(tape.entry());
                    if (samePoint) {
                        if (observed != null) observed.forEach(this::bind);
                        if (tape.result() != null) bind(tape.result());
                        if (tape.mask() != null) bind(tape.mask());
                    }
                    replay = new OnnxImport.RandomReplay(tape, samePoint, ordered, observed);
                }
                var effect = retainedRandom.get(originalNode);
                OnnxImport.NativeInvocation retained = null;
                if (replay != null && effect instanceof OnnxImport.NativeSampling sampling) {
                    retained = sampling.replay(outputs, replay);
                } else if (replay != null && effect instanceof OnnxImport.NativeDropout dropout) {
                    retained = dropout.replay(outputs, replay);
                } else {
                    var prepared = effect instanceof OnnxImport.PreparedControl control ? control : null;
                    var exact = prepared == null
                            ? effect instanceof OnnxImport.NativeRandom randomBody ? randomBody : null : prepared.exact();
                    if (replay != null && exact != null) {
                        var stored = retainedBuffers(source.owner(), exact.buffers());
                        var primal = stored == null ? null : exact.rebind(changed, name -> {
                            var actual = evaluation.get(name);
                            return actual != null && region.typeHint(actual) instanceof ValueType.Tensor tensor ? tensor.descriptor() : null;
                        }, source.owner().rebindableControls.contains(originalNode));
                        if (primal != null) retained = exact.replay(outputs, replay, readBuffers(stored), primal);
                    }
                    if (retained == null && prepared != null && prepared.admits(changed, false)
                            && (!prepared.stochastic() || replay != null))
                        retained = prepared.replay(outputs, prepared.stochastic() ? replay : null);
                }
                // This schedule preserves the original semantic names. Region.kernel
                // reapplies their declarations to the newly bound native expressions.
                if (retained == null && replay == null) {
                    var checked = checkedInvocations.get(originalNode);
                    if (checked != null && checked.outputs().equals(originalOutputs))
                        retained = new OnnxImport.NativeInvocation(checked.inputs(), outputs, checked.operation());
                }
                require(retained != null, "Gradient has no retained native plan for "
                        + semantics.get(originalNode).path() + " (" + source.description() + ")");
                chargeReplayNode();
                body.add(retained);
                internal.addAll(outputs);
            }
            if (!internal.contains(signature.target())) bind(signature.target());
            // Both captured blocks and specialized invocations end in the native
            // Jacobian. The retained schedule supplies only its primal operands.
            var operands = new ArrayList<String>(bindings.size() + 1);
            operands.add(signature.target());
            operands.addAll(bindings.keySet());
            var slots = new HashMap<String, Integer>(bindings.size());
            for (int i = 1; i < operands.size(); i++) slots.put(operands.get(i), i - 1);
            var targets = new ArrayList<Integer>(results.size());
            var publishes = new LinkedHashSet<String>();
            var unpack = new LinkedHashMap<String, String>();
            for (var result : results) {
                var name = result.name();
                var formal = result.formal();
                var map = maps.get(formal);
                var sequence = sequences.get(formal);
                var operand = map != null ? map.packed() : sequence == null ? formal : sequence.packed();
                if (map != null || sequence != null) {
                    var packed = region.freshGradientValue();
                    unpack.put(name, packed);
                    name = packed;
                }
                var slot = slots.get(operand);
                require(slot != null, "Gradient has no native binding for " + formal);
                targets.add(slot);
                require(publishes.add(name), "Duplicate definition: " + name);
            }
            var names = List.copyOf(publishes);
            body.add(new OnnxImport.NativeInvocation(operands, names, (args, regions) ->
                    regions.jacobian(args.getFirst(), args.subList(1, args.size()), targets, names)));
            region.kernel(body.build(), publishes, bindings, Map.of(),
                    new OnnxImport.NativeBindings(nativeIndices, nativeLiterals, replayEntry));
            for (var result : results) {
                var output = result.name();
                var packed = unpack.get(output);
                if (packed == null) continue;
                var formal = result.formal();
                var map = maps.get(formal);
                var denseOutput = (ValueType.Tensor) region.type(packed);
                region.add(map != null
                        ? CollectionAdjoints.unpackMap(value(formal), map.type(), packed, denseOutput, output)
                        : CollectionAdjoints.unpackSequence(value(formal), sequences.get(formal).type(), packed, denseOutput, output));
            }
        }

        private List<StateEntry> retainedBuffers(Region owner, List<Tensor> buffers) {
            var entries = new ArrayList<StateEntry>(buffers.size());
            for (var value : buffers) {
                var entry = owner.importedBuffers.get(value);
                if (entry == null || !payloads.containsKey(entry.name())) return null;
                entries.add(entry);
            }
            return entries;
        }

        private List<String> readBuffers(List<StateEntry> entries) {
            if (entries.isEmpty()) return List.of();
            var names = new ArrayList<String>(entries.size());
            var missing = new ArrayList<StateEntry>();
            var publications = new ArrayList<String>();
            for (var entry : entries) {
                var name = region.replayBuffers.get(entry.name());
                if (name == null) {
                    name = region.freshGradientValue();
                    region.replayBuffers.put(entry.name(), name);
                    replayBufferLinks.add(entry.name());
                    missing.add(entry);
                    publications.add(name);
                }
                bindings.put(name, name);
                names.add(name);
            }
            if (!missing.isEmpty()) {
                chargeReplayNode();
                region.add(StructuredOps.readState(missing, publications.iterator()::next));
            }
            return names;
        }

        private boolean publishCapturedJacobian() {
            var cuts = new ArrayList<Port>(evaluation.size());
            var actuals = new ArrayList<Port>(evaluation.size());
            var targets = results.stream().map(GradientResult::input).toList();
            var publications = results.stream().map(GradientResult::name).toList();
            var names = new ArrayList<>(signature.xs());
            names.addAll(signature.zs());
            for (int i = 0; i < names.size(); i++) {
                var name = names.get(i);
                if ((i < signature.xs().size() || changed.contains(name)) && !nativeInitializerCut(name)) return false;
                var formal = region.port(name);
                cuts.add(formal);
                actuals.add(region.port(evaluation.get(name)));
            }
            if (needsGeometryRebind(cuts, actuals)) return false;
            var target = region.port(signature.target());
            if (region.parent == null && !region.guarded.isEmpty()) bindGuardedCuts(target.name(), cuts, actuals);
            var owner = region;
            var producer = isCut(target.name()) ? null : originalSource(target.name());
            if (producer != null && unshadowed(producer.owner(), names)) owner = producer.owner();
            var forward = typedPrefix(owner, target.name());
            var firstEffect = rng == null ? null : forward.stream().filter(StructuredOps::hasRandomUpdates).findFirst().orElse(null);
            // The native data slice can discard a preceding draw that does not reach the objective.
            // Avoid publishing a private RNG entry unless the objective actually needs its state.
            if (pureTypedJacobian(forward, target, cuts, actuals, targets, publications)) return true;
            if (firstEffect == null) return false;
            if (changed.isEmpty() && owner == region) {
                if (publishMaskJacobian(forward, target, cuts, targets, publications)) return true;
                if (hasPackedMapReplay(target.name())) return false;
            }
            var replayForward = privateSamplePublications(owner, forward);
            if (replayForward == null) return false;
            var observed = new ArrayList<Port>();
            if (changed.isEmpty()) {
                var saved = new HashSet<String>();
                for (var tape : owner.randomTapes.values()) {
                    if (tape.result() != null) saved.add(tape.result());
                    if (tape.mask() != null) saved.add(tape.mask());
                }
                for (var tape : owner.controlTapes.values()) saved.addAll(tape);
                for (var step : forward) for (var port : step.outputs())
                    if (saved.contains(port.name())) observed.add(port);
            }
            String entry = replayStateName(owner);
            var visible = new LinkedHashMap<String, Port>();
            cuts.forEach(port -> visible.put(port.name(), port));
            for (var port : owner.inputs) visible.putIfAbsent(port.name(), port);
            // Thread in the scope that executed this prefix. Fixed captures must
            // still be named cuts for the derivative to close.
            if (owner.parent != null) for (var name : OnnxImport.freeNames(owner.graph)) {
                var type = owner.parent.values.get(name);
                if (type != null && !visible.containsKey(name)) visible.put(name, new Port(name, type));
            }
            var roots = new ArrayList<Port>(observed.size() + 1);
            roots.add(target);
            roots.addAll(observed);
            var replay = StructuredRandom.thread(new Block(List.copyOf(visible.values()), replayForward, roots),
                    rng, entry, region::freshGradientValue);
            // Publish only the derivative. The local successor is discarded;
            // only the forward program advances session state.
            var start = replay.inputs().getLast();
            cuts.add(start);
            actuals.add(start);
            if (!observed.isEmpty()) {
                var prefix = new Block(cuts, replay.steps(), roots);
                var recorded = StructuredAdjoints.recordedJacobian(prefix, observed, targets, publications, region::freshGradientValue);
                if (publishAdjoint(recorded, owner, firstEffect, entry)) return true;
            }
            // A collection region need not expose its interior masks as ONNX outputs.
            // Evaluate the typed primal from its entry cursor and let native autodiff
            // retain the visited branches' residuals, even at the original point.
            var prefix = new Block(cuts, replay.steps(), List.of(target));
            return publishAdjoint(StructuredAdjoints.jacobianAt(prefix, actuals, targets, publications,
                    region::freshGradientValue), owner, firstEffect, entry);
        }

        private List<Step> privateSamplePublications(Region owner, List<Step> forward) {
            List<Step> replay = forward;
            for (int i = 0; i < forward.size(); i++) {
                var step = forward.get(i);
                if (!StructuredOps.hasRandomUpdates(step)) continue;
                var operation = MaskObservation.operation(step);
                // The native recurrence slicer already privatizes cut Scan outputs
                // without ever substituting them for its internal carried values.
                if (operation instanceof Scan scan && scan.batched()) continue;
                List<Port> outputs = null;
                for (int j = 0; j < step.outputs().size(); j++) {
                    var port = step.outputs().get(j);
                    if (!evaluation.containsKey(port.name())) continue;
                    var producer = owner.producers.get(port.name());
                    if (!(operation instanceof Kernel) || producer == null || !numericSample(producer)
                            || !owner.gradientBoundaries.contains(producer)) return null;
                    if (outputs == null) outputs = new ArrayList<>(step.outputs());
                    // Consumers use the supplied numerical coordinate. The private
                    // draw remains available to advance the local successor if a
                    // later effect needs it, and can otherwise be sliced away.
                    outputs.set(j, new Port(region.freshGradientValue(), port.type()));
                }
                if (outputs != null) {
                    var kernel = (Kernel) operation;
                    if (replay == forward) replay = new ArrayList<>(forward);
                    replay.set(i, new Kernel(kernel.inputs(), outputs, kernel.graph(), kernel.dimensions(), kernel.stateNames()));
                }
            }
            return replay;
        }

        /**
         * A packed stochastic map records its own primal, including its ragged layout.
         * Do not turn it into a replay loop just because a dense consumer has its own tape.
         * Only prefer the packed schedule when the remaining cone has native plans.
         */
        private boolean hasPackedMapReplay(String target) {
            var pending = new ArrayDeque<String>();
            var visited = new HashSet<String>();
            pending.add(target);
            boolean map = false;
            while (!pending.isEmpty()) {
                var name = pending.removeLast();
                if (isCut(name) || !visited.add(name)) continue;
                var source = originalSource(name);
                if (source == null) {
                    if (initializer(name) == null) return false;
                    continue;
                }
                var node = source.node();
                if (source.owner() != region) return false;
                var step = importedInstructions.get(node);
                if (node.getDomain().isEmpty() && step instanceof Builtin builtin
                        && (builtin.kind() == Kind.SEQUENCE_AT || builtin.kind() == Kind.CONCAT_FROM_SEQUENCE)) {
                    if (!(region.typeHint(name) instanceof ValueType.Tensor tensor) || tensor.descriptor().hasLogicalFormat()
                            || !tensor.descriptor().dataType().isFloating()) return false;
                    var column = originalSource(builtin.inputs().getFirst());
                    if (column == null || column.owner() != region || !randomMap(column.node()) || scopedMap(column.node()))
                        return false;
                    map = true;
                    pending.addAll(column.dependencies());
                    pending.addAll(builtin.inputs().subList(1, builtin.inputs().size()));
                } else if (step instanceof Builtin builtin && builtin.kind() == Kind.SPLIT_TO_SEQUENCE
                        && region.typeHint(name) instanceof ValueType.Sequence sequence
                        && sequence.element() instanceof ValueType.Tensor) {
                    pending.addAll(builtin.inputs());
                } else if (retainedRandom.get(node) instanceof OnnxImport.NativeDropout
                        || retainedRandom.get(node) instanceof OnnxImport.NativeSampling) {
                    var tape = randomTape(node);
                    if (tape == null || tape.result() == null) return false;
                    pending.addAll(source.dependencies());
                } else {
                    // Fused tensor intermediates need not have lexical publications.
                    if (hostOnly(region.typeHint(name))) return false;
                    var retained = retainedInvocations.get(node);
                    if (retained != null && retained.operation() instanceof OnnxImport.LiteralPlan) continue;
                    var plan = preparedInvocation(node, false);
                    if (plan == null) {
                        plan = checkedInvocations.get(node);
                        if (plan == null || !plan.outputs().equals(source.outputs())
                                || plan.outputs().stream().anyMatch(this::isCut)) return false;
                    }
                    for (var input : plan.inputs()) if (!input.isEmpty()) pending.add(input);
                }
            }
            return map;
        }

        private boolean nativeInitializerCut(String name) {
            for (var scope = region; scope != null; scope = scope.parent) {
                if (scope.initializers.containsKey(name)) return scope.gradientInitializers.contains(name);
                if (scope.producers.containsKey(name) || scope.inputs.stream().anyMatch(port -> port.name().equals(name)))
                    break;
            }
            return true;
        }

        private boolean needsGeometryRebind(List<Port> cuts, List<Port> actuals) {
            if (changed.isEmpty()) return false;
            var ranks = new HashSet<String>();
            var shapes = new HashSet<String>();
            for (int i = 0; i < cuts.size(); i++) {
                var cut = cuts.get(i);
                var expected = replayShape(cut.type());
                var actual = replayShape(actuals.get(i).type());
                if (expected == null || actual == null || expected.equals(actual)) continue;
                shapes.add(cut.name());
                if (expected.isRanked() != actual.isRanked()
                        || expected.isRanked() && expected.rank() != actual.rank()) ranks.add(cut.name());
            }
            if (shapes.isEmpty() && !foldedGeometryOperands) return false;
            Set<String> rebound = foldedGeometryOperands ? new HashSet<>(changed) : Set.of();
            // Typed kernels may have folded extents, normalized axes, or inferred result ranks.
            // Choose the retained native plan only when altered geometry can invalidate them.
            for (var source : slice(List.of(signature.target()), name -> false, this::originalSource, false)) {
                var invocation = retainedInvocations.get(source.node());
                if (invocation == null) invocation = checkedInvocations.get(source.node());
                if (invocation != null && invalidatesGeometry(invocation, ranks, shapes, rebound)) return true;
                boolean rank = false, shape = false, replaced = false;
                for (String dependency : source.dependencies()) {
                    rank |= ranks.contains(dependency);
                    shape |= shapes.contains(dependency);
                    replaced |= foldedGeometryOperands && rebound.contains(dependency);
                }
                if (shape && source.owner().scopedStages.containsKey(source.node())) return true;
                if (shape || replaced) for (String output : source.outputs()) if (!output.isEmpty() && !isCut(output)) {
                    if (rank) ranks.add(output);
                    if (shape) shapes.add(output);
                    if (replaced) rebound.add(output);
                }
            }
            return false;
        }

        private boolean invalidatesGeometry(OnnxImport.NativeInvocation invocation, Set<String> ranks,
                                            Set<String> shapes, Set<String> rebound) {
            var operands = invocation.inputs();
            var data = operands.getFirst();
            var last = operands.getLast();
            return switch (invocation.operation()) {
                case OnnxReduction.Plan plan -> plan.rankSensitive() && ranks.contains(data)
                        || plan.runtimeAxes() && shapes.contains(operands.get(1))
                        || plan.foldedAxes() && rebound.contains(operands.get(1));
                case OnnxShapeOps.Query ignored -> shapes.contains(data);
                case OnnxShapeOps.Reshape plan -> shapes.contains(data) || shapes.contains(last)
                        || plan.foldedRequest() && rebound.contains(last);
                case OnnxIndexing.Gather plan -> shapes.contains(data) || shapes.contains(last)
                        || plan.foldedIndices() && rebound.contains(last);
                case OnnxShapeOps.LegacySlice ignored -> shapes.contains(data);
                case OnnxShapeOps.LegacyReshape ignored -> shapes.contains(data);
                case OnnxShapeOps.Flatten ignored -> shapes.contains(data);
                case OnnxShapeOps.Transpose ignored -> shapes.contains(data);
                case OnnxShapeOps.Slice plan -> {
                    if (shapes.contains(data)) yield true;
                    boolean affected = false;
                    for (int i = 1; i < operands.size(); i++) {
                        var name = operands.get(i);
                        if (!name.isEmpty() && (shapes.contains(name) || plan.foldedParameter(i) && rebound.contains(name))) {
                            affected = true;
                            break;
                        }
                    }
                    yield affected;
                }
                case OnnxShapeOps.Singleton plan -> shapes.contains(data) || shapes.contains(last)
                        || plan.foldedAxes() && rebound.contains(last);
                case OnnxPadding.Plan plan -> shapes.contains(data)
                        || changedPaddingGeometry(operands, 1, shapes, rebound, plan)
                        || changedPaddingGeometry(operands, 3, shapes, rebound, plan);
                case OnnxImport.ExpandPlan plan -> shapes.contains(data) || shapes.contains(last)
                        || plan.folded() && rebound.contains(last);
                case OnnxImport.TilePlan plan -> shapes.contains(data) || shapes.contains(operands.get(1))
                        || shapes.contains(last) || plan.folded() && (rebound.contains(operands.get(1)) || rebound.contains(last));
                case OnnxImport.ConcatPlan ignored -> operands.stream().anyMatch(shapes::contains);
                case OnnxShapeOps.Split plan -> shapes.contains(data) || shapes.contains(last)
                        || plan.foldedLengths() && rebound.contains(last);
                case OnnxIndexing.Indexed ignored -> operands.stream().anyMatch(shapes::contains);
                case OnnxImport.OneHotPlan plan -> shapes.contains(data) || shapes.contains(operands.get(1))
                        || plan.foldedDepth() && rebound.contains(operands.get(1));
                case OnnxImport.RangePlan ignored -> operands.stream().anyMatch(name -> shapes.contains(name) || rebound.contains(name));
                case OnnxDynamicOps.Compress _, OnnxDynamicOps.NonZero _ -> operands.stream().anyMatch(shapes::contains);
                case OnnxImport.TopKPlan plan -> operands.stream().anyMatch(shapes::contains)
                        || plan.foldedK() && rebound.contains(last);
                case OnnxImport.UniquePlan ignored -> shapes.contains(data);
                case OnnxImport.CenterCropPlan plan -> shapes.contains(data) || shapes.contains(last)
                        || plan.foldedRequest() && rebound.contains(last);
                case OnnxImport.FillPlan plan -> shapes.contains(data) || plan.foldedShape() && rebound.contains(data);
                case OnnxActivations.Plan _, OnnxImport.GemmPlan _ -> operands.stream().anyMatch(shapes::contains);
                case OnnxAxisNormalization.Plan _, OnnxChannelNormalization.InstancePlan _, OnnxChannelNormalization.GroupPlan _,
                        OnnxBatchNormalization.Plan _ -> operands.stream().anyMatch(shapes::contains);
                case OnnxShapeTransforms.Plan _, OnnxImport.ReversePlan _ -> operands.stream().anyMatch(shapes::contains);
                case OnnxImport.EinsumPlan _, OnnxImport.TriluPlan _, OnnxCol2Im.Plan _ ->
                        operands.stream().anyMatch(shapes::contains);
                case OnnxRecurrent.Plan _, OnnxLoss.Plan _, OnnxCausalConvolution.Plan _ ->
                        operands.stream().anyMatch(shapes::contains);
                case OnnxAttention.Plan _, OnnxTransformer.Plan _, OnnxFlexAttention.PlainPlan _ ->
                        operands.stream().anyMatch(shapes::contains);
                case OnnxImport.PreparedFlex _ -> operands.stream().anyMatch(name -> shapes.contains(name) || rebound.contains(name));
                case OnnxTensorScatter.Plan _ -> operands.stream().anyMatch(shapes::contains);
                case OnnxQuantized.Plan _, OnnxImport.CompositionPlan _ -> operands.stream().anyMatch(shapes::contains);
                case OnnxImport.PrefixPlan plan -> shapes.contains(data) || shapes.contains(last)
                        || plan.foldedAxis() && rebound.contains(last);
                case OnnxImport.SoftmaxPlan ignored -> shapes.contains(data);
                case OnnxSpatial.ConvPlan _, OnnxSpatial.PoolPlan _, OnnxTransposedConvolution.Plan _ ->
                        operands.stream().anyMatch(shapes::contains);
                case OnnxGradientRouting.SignalPlan ignored -> operands.stream().anyMatch(name -> shapes.contains(name) || rebound.contains(name));
                case OnnxResize.Plan plan -> operands.stream().anyMatch(shapes::contains)
                        || plan.scaleIndex() < operands.size() && rebound.contains(operands.get(plan.scaleIndex()))
                        || plan.modern() && operands.size() > 3 && rebound.contains(operands.get(3));
                case OnnxOrdering.AxisExtremePlan _, OnnxOrdering.HardmaxPlan _ -> shapes.contains(data);
                case OnnxGridImage.AffineGridPlan ignored -> operands.stream().anyMatch(shapes::contains)
                        || rebound.contains(operands.get(1));
                case OnnxGridImage.GridSamplePlan _, OnnxRoiImage.Plan _, OnnxDeformableConvolution.Plan _ ->
                        operands.stream().anyMatch(shapes::contains);
                case OnnxExtraPooling.LpPlan ignored -> shapes.contains(data);
                case OnnxExtraPooling.UnpoolPlan plan -> operands.stream().anyMatch(shapes::contains)
                        || plan.geometry().explicitShape() && rebound.contains(last);
                case OnnxImport.InferenceDropoutPlan plan -> plan.mask() && shapes.contains(data);
                default -> false;
            };
        }

        private static boolean changedPaddingGeometry(List<String> operands, int index, Set<String> shapes,
                                                       Set<String> rebound, OnnxPadding.Plan plan) {
            if (index >= operands.size()) return false;
            var name = operands.get(index);
            return !name.isEmpty() && (shapes.contains(name) || plan.foldedParameter(index) && rebound.contains(name));
        }

        private static Shape replayShape(ValueType type) {
            return switch (type) {
                case ValueType.Tensor tensor -> tensor.descriptor().shape();
                case ValueType.Text text -> text.shape();
                default -> null;
            };
        }

        private boolean pureTypedJacobian(List<Step> forward, Port target, List<Port> cuts, List<Port> actuals,
                                          List<Integer> targets, List<String> results) {
            Optional<Block> objective;
            if (region.parent == null) objective = Optional.of(new Block(cuts, forward, List.of(target)));
            else {
                var lexical = new ArrayDeque<Block>();
                for (var scope = region; scope != null; scope = scope.parent)
                    lexical.push(new Block(scope.inputs, scope.steps, List.of()));
                objective = StructuredOps.lexicalPrefix(List.copyOf(lexical), cuts, target, region::freshGradientValue);
            }
            return publishAdjoint(objective.flatMap(block -> StructuredAdjoints.jacobianAt(
                    block, actuals, targets, results, region::freshGradientValue)), region, null, null);
        }

        private boolean publishMaskJacobian(List<Step> forward, Port target, List<Port> cuts,
                                            List<Integer> targets, List<String> results) {
            var pending = new ArrayDeque<String>();
            var visited = Collections.newSetFromMap(new IdentityHashMap<NodeProto, Boolean>());
            var candidates = new IdentityHashMap<Step, MaskObservation>();
            var sampleCuts = new ArrayList<Port>();
            for (var previous : region.observedRegions.values()) candidates.put(previous.published(), previous);
            pending.add(target.name());
            while (!pending.isEmpty()) {
                var name = pending.removeLast();
                if (isCut(name)) continue;
                var producer = region.producers.get(name);
                if (producer == null || !visited.add(producer)) continue;
                if (numericSample(producer) && region.gradientBoundaries.contains(producer)) {
                    sampleCuts.add(region.port(name));
                    continue;
                }
                var site = region.controlStages.get(producer);
                var operation = MaskObservation.operation(site);
                if ((operation instanceof Loop || operation instanceof Scan)
                        && region.deferredEffects.containsKey(producer) && !region.observedRegions.containsKey(site))
                    candidates.put(site, new MaskObservation(site, null, site));
                pending.addAll(references(producer));
            }
            List<Step> observed = forward;
            var additions = new LinkedHashMap<Integer, MaskObservation>();
            int copied = 0;
            for (int i = 0; i < forward.size(); i++) {
                var candidate = candidates.get(forward.get(i));
                if (candidate == null) continue;
                var masks = candidate.masks() == null
                        ? MaskPlan.record(candidate.original(), region.values::get, region::freshGradientValue) : candidate.masks();
                if (masks.forward() == MaskObservation.operation(candidate.published())) continue;
                if (observed == forward) observed = new ArrayList<>(forward.size());
                observed.addAll(forward.subList(copied, i));
                for (var init : masks.initializers().apply(masks.forward()))
                    if (!region.values.containsKey(init.outputs().getFirst().name())) observed.add(init);
                observed.add(candidate.atSite(masks.forward()));
                copied = i + 1;
                additions.put(i, new MaskObservation(candidate.original(), masks, candidate.published()));
            }
            if (observed != forward) observed.addAll(forward.subList(copied, forward.size()));
            if (!sampleCuts.isEmpty()) {
                cuts = new ArrayList<>(cuts);
                cuts.addAll(sampleCuts);
            }
            var adjoint = StructuredAdjoints.jacobianFromLoopMasks(new Block(cuts, observed, List.of(target)),
                    targets, results, region::freshGradientValue);
            if (adjoint.isEmpty()) return false;
            // Publish only histories used by an admitted same-point Jacobian.
            // Keep the original stages for local primals at replacement points.
            if (!additions.isEmpty()) {
                var used = new HashSet<String>();
                for (var input : adjoint.orElseThrow().inputs()) used.add(input.name());
                for (var addition : additions.sequencedEntrySet().reversed()) {
                    int i = addition.getKey();
                    var candidate = addition.getValue();
                    var published = candidate.published().outputs();
                    var originals = new HashSet<>(candidate.original().outputs());
                    for (var port : published) if (!originals.contains(port)) used.add(port.name());
                    var operation = candidate.masks().retain().apply(used);
                    var retained = candidate.atSite(operation);
                    if (retained.outputs().size() == published.size()) continue;
                    region.observedRegions.put(candidate.original(), new MaskObservation(candidate.original(), candidate.masks(), retained));
                    region.steps.set(i, retained);
                    for (var init : candidate.masks().initializers().apply(operation)) {
                        var port = init.outputs().getFirst();
                        if (region.values.putIfAbsent(port.name(), port.type()) == null) region.steps.add(i++, init);
                    }
                    for (var port : retained.outputs())
                        if (!originals.contains(port)) region.values.put(port.name(), port.type());
                }
            }
            return publishAdjoint(adjoint, region, null, null);
        }

        private boolean publishAdjoint(Optional<Block> nativeAdjoint, Region owner, Step firstEffect, String entry) {
            if (nativeAdjoint.isEmpty()) return false;
            var steps = nativeAdjoint.orElseThrow().steps();
            require((replayedNodes += steps.size()) <= Onnx.MAX_NODES, "Structured Gradient exceeds the ONNX replay size limit");
            if (firstEffect != null) {
                owner.publishEffectStart(firstEffect, entry);
                var type = owner.type(entry);
                for (var scope = region; scope != owner; scope = scope.parent) scope.values.put(entry, type);
            }
            steps.forEach(region::add);
            return true;
        }

        private boolean unshadowed(Region owner, List<String> cuts) {
            if (owner == region) return true;
            for (var scope = region; scope != owner; scope = scope.parent) {
                for (var name : cuts)
                    if (scope.producers.containsKey(name) || scope.initializers.containsKey(name)
                            || scope.inputs.stream().anyMatch(port -> port.name().equals(name))) return false;
            }
            return true;
        }

        private List<Step> typedPrefix(Region owner, String result) {
            if (evaluation.containsKey(result)) return List.of();
            List<Step> steps = owner.steps;
            int end = steps.size();
            while (end > 0 && steps.get(end - 1).outputs().stream().noneMatch(port -> port.name().equals(result))) end--;
            return steps.subList(0, end);
        }

        private List<String> cutOutputs(List<String> outputs) {
            return outputs.stream().anyMatch(this::isCut)
                    ? outputs.stream().map(name -> isCut(name) ? region.freshGradientValue() : name).toList() : outputs;
        }

        private String sequencePack(String name) {
            var sequence = sequences.get(name);
            if (sequence == null) return null;
            var packed = sequence.packed();
            if (bindings.putIfAbsent(packed, packed) == null) {
                region.add(CollectionAdjoints.packSequence(value(name), sequence.type(), packed));
                if (active.contains(name)) active.add(packed);
            }
            return packed;
        }

        private void replay(Set<String> roots, Map<String, String> values,
                            java.util.function.Function<String, ? extends GradientSource> resolve) {
            var order = slice(roots, name -> values.containsKey(name) || !changed.contains(name) && region.values.containsKey(name), resolve, true);
            for (GradientSource source : order) {
                var names = new LinkedHashMap<String, String>();
                for (var name : source.dependencies()) {
                    String actual = values.getOrDefault(name, name);
                    ensure(actual);
                    names.put(name, actual);
                }
                var publications = source.outputs();
                var outputs = publications.stream().map(name -> name.isEmpty() ? name : region.freshGradientValue()).toList();
                int firstStep = region.steps.size();
                switch (source) {
                    case NativeValueSource nativeValue -> {
                        chargeReplayNode();
                        var arguments = nativeValue.arguments().stream()
                                .map(name -> region.port(names.getOrDefault(name, name))).toList();
                        region.add(nativeValue.plan().lower(arguments, outputs));
                    }
                    case NativeTensorSource nativeTensor -> {
                        var invocation = copyInvocation(nativeTensor.invocation(), names, outputs);
                        var live = new LinkedHashSet<>(outputs);
                        live.remove("");
                        region.kernel(OnnxImport.TensorSchedule.nativeOnly(invocation), live, Map.of(), Map.of(), null);
                    }
                    case WireSource wire -> rebindFixedDependency(wire, names, outputs);
                }
                for (int i = firstStep; i < region.steps.size(); i++)
                    require(!StructuredOps.hasRandomUpdates(region.steps.get(i)),
                            "Gradient cannot replay a fixed dependency that advances RNG: " + source.description());
                for (int i = 0; i < outputs.size(); i++) if (!outputs.get(i).isEmpty() && !isCut(publications.get(i)))
                    values.put(publications.get(i), outputs.get(i));
            }
        }

        private void rebindFixedDependency(WireSource source, Map<String, String> names, List<String> outputs) {
            var original = source.node();
            if (importedInstructions.get(original) instanceof ValueConstant literal) {
                chargeReplayNode();
                region.add(new ValueConstant(new Port(outputs.getFirst(), literal.outputs().getFirst().type()),
                        literal.text(), literal.stateNames()));
                return;
            }
            var first = original.getOutputCount() == 0 ? "" : original.getOutput(0);
            var fixed = source.owner().replayable(original, first);
            if ((fixed != null && replayFixedValue(source, fixed, names, outputs))
                    || replayFixedClassifier(source, names, outputs)
                    || replayFixedKernel(source, names, outputs)
                    || replayImportedKernel(source, names, outputs)
                    || replayFixedRegion(source, names, outputs)) return;
            throw new IllegalArgumentException("Gradient cannot rebind the imported " + source.description()
                    + " for fixed outputs " + source.outputs());
        }

        private boolean replayFixedRegion(WireSource source, Map<String, String> names, List<String> outputs) {
            var owner = source.owner();
            var node = source.node();
            var group = owner.scopedStages.get(node);
            if (group != null) return replayFixedGroup(source, group, names, outputs);
            var operation = owner.controlStages.get(node);
            if (operation == null && owner.mapStages.containsKey(node)) operation = owner.mapStages.get(node).primal();
            return operation != null && publishFixedStep(source, operation, names, outputs);
        }

        private boolean replayFixedKernel(WireSource source, Map<String, String> names, List<String> outputs) {
            var stage = source.owner().denseStages.get(source.node());
            if (stage == null || stage.outputs().size() != stage.operation().outputs().size()) return false;
            // A captured kernel can be specialized directly only if it still sees
            // every affected dependency, including operands that could have folded.
            if (stage.hiddenValues().stream().anyMatch(name -> isCut(name) || changed.contains(name))) return false;
            return publishFixedStep(source, stage.operation(), names, outputs);
        }

        private boolean publishFixedStep(WireSource source, Step operation, Map<String, String> names, List<String> outputs) {
            var rebound = rebindFixed(operation, source.owner(), names, outputs.contains("")
                    ? outputs.stream().filter(name -> !name.isEmpty()).toList() : outputs);
            if (rebound.isEmpty()) return false;
            chargeReplayRegion(source.node());
            region.add(rebound.orElseThrow());
            return true;
        }

        private boolean replayFixedGroup(WireSource source, ScopedStage stage, Map<String, String> names, List<String> outputs) {
            var group = stage.steps();
            var owner = source.owner();
            var ports = new HashMap<String, Port>();
            Function<String, Port> formal = name -> names.containsKey(name) || ports.containsKey(name) ? owner.port(name) : null;
            Function<String, Port> actual = name -> {
                var renamed = names.get(name);
                return renamed == null ? ports.get(name) : region.port(renamed);
            };
            var rebound = new ArrayList<Step>(group.size());
            for (var operation : group) {
                var results = operation == group.getLast() ? outputs
                        : operation.outputs().stream().map(_ -> region.freshGradientValue()).toList();
                var next = StructuredValueReplay.rebindExact(operation, formal, actual, results, region::freshGradientValue)
                        .orElse(null);
                if (next == null) return replayScopedGroup(source, stage, names, outputs);
                rebound.add(next);
                for (int i = 0; i < results.size(); i++)
                    ports.put(operation.outputs().get(i).name(), next.outputs().get(i));
            }
            return publishFixedGroup(stage, rebound);
        }

        private boolean replayScopedGroup(WireSource source, ScopedStage stage, Map<String, String> names, List<String> outputs) {
            var owner = source.owner();
            Function<String, Port> formal = name -> names.containsKey(name) ? owner.port(name) : null;
            Function<String, Port> actual = name -> names.containsKey(name) ? region.port(names.get(name)) : null;
            var inputs = stage.operands().stream().map(actual).toList();
            var rebound = new ArrayList<Step>(stage.steps().size());
            var selection = StructuredValueReplay.rebindExact(stage.steps().getFirst(), formal, actual,
                    List.of(region.freshGradientValue()), region::freshGradientValue).orElseThrow();
            var selected = selection.outputs().getFirst();
            rebound.add(selection);
            try {
                var last = stage.steps().getLast();
                var result = stage.plan().lower(inputs, outputs.getFirst(), last instanceof Annotated,
                        _ -> region.freshGradientValue(), rebound::add, (name, input) -> {
                    var phase = stage.phases().get(name);
                    var body = replayModifierBlock(phase.selection().whenTrue(),
                            capture -> capture.equals(phase.input()) ? owner.port(capture) : formal.apply(capture),
                            capture -> capture.equals(phase.input()) ? input : actual.apply(capture));
                    require(body != null, "Modifier has no portable native specialization");
                    phase.contract().check(input, body.outputs().getFirst());
                    var passthrough = new Block(List.of(), List.of(), List.of(input));
                    var branch = StructuredOps.conditional(selected, body, passthrough, List.of(region.freshGradientValue()));
                    rebound.add(branch);
                    return branch.outputs().getFirst();
                });
                if (last instanceof Annotated annotation)
                    result = new Annotated(result, annotation.descriptions(), List.of());
                rebound.add(result);
            } catch (IllegalArgumentException | IllegalStateException | IndexOutOfBoundsException | ArithmeticException incompatible) {
                // Preserve wire specialization for unportable geometry, opaque kernels or unsupported lexical instructions.
                return false;
            }
            return publishFixedGroup(stage, rebound);
        }

        private Block replayModifierBlock(Block block, Function<String, Port> outerFormal, Function<String, Port> outerActual) {
            var localFormal = new HashMap<String, Port>();
            var localActual = new HashMap<String, Port>();
            Function<String, Port> formal = name -> localFormal.containsKey(name) ? localFormal.get(name) : outerFormal.apply(name);
            Function<String, Port> actual = name -> localActual.containsKey(name) ? localActual.get(name) : outerActual.apply(name);
            var steps = new ArrayList<Step>(block.steps().size());
            for (var step : block.steps()) {
                var names = step.outputs().stream().map(_ -> region.freshGradientValue()).toList();
                var next = StructuredValueReplay.rebindExact(step, formal, actual, names, region::freshGradientValue).orElse(null);
                if (next == null) {
                    if (step instanceof Builtin identity && identity.kind() == Kind.IDENTITY) {
                        var input = actual.apply(identity.inputs().getFirst());
                        if (input != null) next = OnnxFlexAttention.identity(input, names.getFirst());
                    } else if (step instanceof Kernel kernel && modifierKernels.containsKey(kernel)) {
                        next = replayModifierKernel(kernel, modifierKernels.get(kernel), actual, names);
                    } else next = StructuredValueReplay.rebindRegion(step, formal, actual, names, region::freshGradientValue).orElse(null);
                }
                if (next == null) return null;
                steps.add(next);
                for (int i = 0; i < names.size(); i++) {
                    var original = step.outputs().get(i);
                    localFormal.put(original.name(), original);
                    localActual.put(original.name(), next.outputs().get(i));
                }
            }
            var output = actual.apply(block.outputs().getFirst().name());
            if (output == null) return null;
            var quantization = new ArrayList<GraphAnnotations.Quantization>(block.quantization().size());
            for (var binding : block.quantization()) {
                var target = actual.apply(binding.tensor());
                if (target == null) return null;
                var parameters = new HashMap<String, String>(binding.parameters().size());
                for (var entry : binding.parameters().entrySet()) {
                    var parameter = actual.apply(entry.getValue());
                    if (parameter == null) return null;
                    parameters.put(entry.getKey(), parameter.name());
                }
                quantization.add(new GraphAnnotations.Quantization(target.name(), parameters));
            }
            return new Block(List.of(), steps, List.of(output), block.description(), quantization);
        }

        private Step replayModifierKernel(Kernel kernel, OnnxImport.TensorSchedule schedule,
                                          Function<String, Port> point, List<String> outputs) {
            var inputs = new ArrayList<ValueInfoProto>(kernel.inputs().size());
            var nativeInputs = new HashMap<String, TensorDescriptor>();
            var observed = new HashMap<Dimension, Dimension>();
            for (var name : kernel.inputs()) {
                var actual = point.apply(name);
                if (actual == null || !(actual.type() instanceof ValueType.Tensor tensor)) return null;
                inputs.add(ValueInfoProto.newBuilder().setName(name).build());
                nativeInputs.put(name, Region.fragmentInput(tensor.descriptor(), observed));
            }
            var results = kernel.outputs().stream().map(port -> ValueInfoProto.newBuilder().setName(port.name()).build()).toList();
            var source = new OnnxImport.TensorSource("flex_modifier_replay", schedule, inputs, results,
                    List.of(), List.of(), List.of(), nativeInputs, null, Map.of(), null, false);
            var model = OnnxImport.tensorKernel(source, Map.of(), ir, List.of(), external, null);
            var program = model.program();
            // The plan must not allocate state or add a new effect; unchanged state reads use the original slots above.
            if (!model.state().schema().entries().isEmpty()) return null;
            var ports = new ArrayList<Port>(outputs.size());
            var forward = program.inference().graph();
            for (int i = 0; i < outputs.size(); i++)
                ports.add(new Port(outputs.get(i), new ValueType.Tensor(
                        forward.graph().value(forward.forwardOutputs().get(i)).descriptor())));
            return new Kernel(program.inputNames().stream().map(name -> point.apply(name).name()).toList(), ports,
                    program.inference(), program.dimensions(), Map.of());
        }

        private boolean publishFixedGroup(ScopedStage stage, List<Step> rebound) {
            require((replayedNodes += stage.wireSize() + rebound.size() - 1) <= Onnx.MAX_NODES,
                    "Structured Gradient exceeds the ONNX replay size limit");
            rebound.forEach(region::add);
            return true;
        }

        private Optional<Step> rebindFixed(Step operation, Region owner, Map<String, String> names, List<String> outputs) {
            var generated = new LinkedHashMap<String, Step>();
            Function<String, Port> original = name -> names.containsKey(name) || owner.generatedKernels.containsKey(name)
                    ? owner.port(name) : null;
            Function<String, Port> point = name -> {
                var actual = names.get(name);
                if (actual != null) return region.port(actual);
                var helper = owner.generatedKernels.get(name);
                if (helper == null || !names.keySet().containsAll(helper.inputs())) return null;
                var rebound = generated.computeIfAbsent(name, ignored -> StructuredValueReplay.rebindRegion(helper, original,
                        input -> region.port(names.get(input)), List.of(region.freshGradientValue()), region::freshGradientValue)
                        .orElse(null));
                return rebound == null ? null : rebound.outputs().getFirst();
            };
            var rebound = StructuredValueReplay.rebindRegion(operation, original, point, outputs, region::freshGradientValue);
            if (rebound.isPresent()) for (var helper : generated.values()) {
                chargeReplayNode();
                region.add(helper);
            }
            return rebound;
        }

        private boolean replayFixedClassifier(WireSource source, Map<String, String> names, List<String> outputs) {
            var stage = source.owner().classifierStages.get(source.node());
            if (stage == null) return false;
            var ordinal = region.freshGradientValue();
            var primal = rebindFixed(stage.primal(), source.owner(), names, List.of(ordinal, outputs.getLast()));
            Port ordinalPort;
            if (primal.isPresent()) {
                var kernel = primal.orElseThrow();
                chargeReplayNode();
                region.add(kernel);
                ordinalPort = kernel.outputs().getFirst();
            } else {
                var plan = retainedInvocations.get(source.node());
                if (plan == null) return false;
                var results = List.of(ordinal, outputs.getLast());
                var kernel = copyInvocation(plan, names, results);
                chargeReplayNode();
                region.kernel(OnnxImport.TensorSchedule.nativeOnly(kernel), new LinkedHashSet<>(results), Map.of(), Map.of(), null);
                ordinalPort = region.port(ordinal);
            }
            var labels = StructuredValueReplay.rebind(stage.labels(), List.of(ordinalPort), List.of(outputs.getFirst())).orElseThrow();
            chargeReplayNode();
            region.add(labels);
            return true;
        }

        private void chargeReplayRegion(NodeProto node) {
            chargeReplayNode();
            for (var body : OnnxImport.subgraphs(node))
                for (var child : body.getNodeList()) chargeReplayRegion(child);
        }

        private boolean replayImportedKernel(WireSource source, Map<String, String> names, List<String> outputs) {
            var plan = replayInvocation(source.node(), name -> region.typeHint(names.get(name)), false);
            if (plan == null) return false;
            var publications = new HashMap<String, String>();
            for (int i = 0; i < outputs.size(); i++) publications.put(source.outputs().get(i), outputs.get(i));
            var slots = plan.outputs().stream().map(publications::get).toList();
            var live = new LinkedHashSet<>(slots);
            live.remove("");
            var rebound = copyInvocation(plan, names, slots);
            region.kernel(OnnxImport.TensorSchedule.nativeOnly(rebound), live, Map.of(), Map.of(), null);
            return true;
        }

        private boolean replayFixedValue(WireSource source, Step fixed, Map<String, String> names, List<String> outputs) {
            var inputs = fixed instanceof Builtin builtin ? builtin.inputs() : ((ValueOperation) fixed).inputs();
            // Some ONNX encodings build a synthetic operand or fold a named input.
            // A native instruction can stand alone only if the replacement supplies
            // its actual ports and no replaced value has disappeared into its parameters.
            if (!names.keySet().containsAll(inputs) || source.dependencies().stream()
                    .anyMatch(name -> changed.contains(name) && !inputs.contains(name))) return false;
            var arguments = inputs.stream().map(name -> region.port(names.get(name))).toList();
            var named = outputs.stream().filter(name -> !name.isEmpty()).toList();
            var rebound = StructuredValueReplay.rebind(fixed, source.owner()::port, arguments, named);
            if (rebound.isEmpty()) rebound = StructuredValueReplay.rebindExact(fixed, source.owner()::port,
                    name -> region.port(names.get(name)), named, region::freshGradientValue);
            if (rebound.isEmpty()) return false;
            chargeReplayNode();
            var step = rebound.orElseThrow();
            if (step instanceof ValueOperation image && image.kind() == ValueKind.VALUE_GRID_SAMPLE && semantics.get(source.node()).opset() < 20)
                step = OnnxNativeGridSample.rankFour(image);
            region.add(step);
            return true;
        }

        private boolean isCut(String name) {
            return evaluation.containsKey(name) || bindings.containsKey(name) || nativeIndices.containsKey(name);
        }

        private void bind(String name) {
            if (nativeIndices.containsKey(name) || nativeLiterals.containsKey(name)) return;
            if (bindings.containsKey(name)) return;
            if (!evaluation.containsKey(name)) {
                for (var owner = region; owner != null; owner = owner.parent) {
                    var literal = owner.initializers.get(name);
                    if (literal instanceof TensorProto tensor && !OnnxValueTypes.specialDtype(tensor.getDataType())) {
                        var decoded = retainedLiterals.getOrDefault(owner.graph, Map.of()).get(name);
                        if (decoded != null) nativeLiterals.put(name, decoded);
                        else region.initializers.putIfAbsent(name, tensor);
                        return; // Immutable literals remain constants; model defaults are ordinary bindings.
                    }
                    if (literal != null || owner.producers.containsKey(name)
                            || owner.inputs.stream().anyMatch(port -> port.name().equals(name))) break;
                }
            }
            var actual = value(name);
            require(region.type(actual) instanceof ValueType.Tensor, "Structured value reached a dense Gradient input: " + name);
            bindings.put(name, actual);
        }

        private OnnxImport.RandomTape randomTape(WireSource source) {
            return source.owner() == region ? randomTape(source.node()) : null;
        }

        private OnnxImport.RandomTape randomTape(NodeProto node) {
            var tape = region.randomTapes.get(node);
            return tape != null && (region.values.containsKey(tape.entry()) || region.deferredEffects.containsKey(node)) ? tape : null;
        }

        private String chainEntry(NodeProto node) {
            var map = region.mapStages.get(node);
            if (map != null) return region.mapRandomStart(node, map.primal());
            var entry = randomTape(node).entry();
            var deferred = region.deferredEffects.get(node);
            return deferred == null ? entry : region.publishEffectStart(deferred, entry);
        }

        private int nativeEffectPrefix(List<NodeProto> chain, List<WireSource> target) {
            if (chain.isEmpty()) return 0;
            int required = 0;
            for (int i = 0; i < chain.size(); i++) {
                var node = chain.get(i);
                if (scopedMap(node) || controlNode(node) && (!tensorControl(node, region)
                        || OnnxImport.subgraphs(node).stream().anyMatch(OnnxGraphAnnotations::requiresScope))) required = i + 1;
            }
            var targetNodes = Collections.newSetFromMap(new IdentityHashMap<NodeProto, Boolean>());
            for (var source : target) if (!fixedNativeEffect(source)) targetNodes.add(source.node());
            int prefix = 0;
            while (prefix < chain.size()) {
                var node = chain.get(prefix);
                var effect = lexicalEffect(node);
                if (prefix < required)
                    require(effect != null && !targetNodes.contains(node),
                            "Gradient needs a differentiated replay before scoped RNG predecessor " + chain.get(required - 1).getOpType());
                else if (effect == null || targetNodes.contains(node) || !canBindEffect(effect, node)) break;
                prefix++;
            }
            return prefix;
        }

        private boolean canBindEffect(Step effect, NodeProto node) {
            var dependencies = effectReferences(effect, node);
            if (controlNode(node) && effect instanceof Kernel
                    && references(node).stream().anyMatch(name -> changed.contains(name) && !dependencies.contains(name)))
                return false; // A named input may have been folded away in the first kernel.
            for (var name : dependencies) if (changed.contains(name)) {
                var actual = evaluation.get(name);
                var formal = region.typeHint(name);
                if (formal == null || actual == null || !formal.equals(region.typeHint(actual))) return false;
            }
            return true;
        }

        private Set<String> effectReferences(Step effect, NodeProto node) {
            return effect instanceof Kernel kernel ? new LinkedHashSet<>(kernel.inputs()) : references(node);
        }

        private boolean scopedMap(NodeProto node) {
            var stage = region.mapStages.get(node);
            if (stage == null) return false;
            var body = OnnxImport.subgraphs(node).getFirst();
            var captures = OnnxImport.freeNames(body);
            return stage.primal() instanceof Annotated || OnnxGraphAnnotations.requiresScope(body)
                    || captures.stream().anyMatch(name -> hostOnly(region.typeHint(name)))
                    || typedMap(node).row().isEmpty();
        }

        private OnnxGradientRouting.MapRegion typedMap(NodeProto node) {
            return typedMaps.computeIfAbsent(node, ignored -> {
                var stage = region.mapStages.get(node);
                if (stage == null) return null;
                var map = (SequenceMap) (stage.primal() instanceof Annotated annotated ? annotated.operation() : stage.primal());
                var body = stage.random()
                        ? StructuredRandom.thread(map.body(), rng, region.freshGradientValue(), region::freshGradientValue)
                        : map.body();
                var row = StructuredAdjoints.sequenceMapRow(map, body, stage.random(), region::typeHint);
                return new OnnxGradientRouting.MapRegion(map, row, stage.random());
            });
        }

        private String replayStateName(Region scope) {
            if (scope == region) return region.freshGradientValue();
            while (true) {
                var name = region.freshGradientValue();
                boolean available = true;
                for (var ancestor = region.parent; ancestor != null; ancestor = ancestor.parent) {
                    if (!ancestor.reservedNames().add(name)) {
                        available = false;
                        break;
                    }
                    if (ancestor == scope) break;
                }
                if (available) return name;
            }
        }

        private Step lexicalEffect(NodeProto node) {
            var map = region.mapStages.get(node);
            return map != null ? map.primal() : region.deferredEffects.get(node);
        }

        private String replayNativeEffects(List<NodeProto> prefix, String cursor) {
            var evaluated = new HashMap<>(evaluation);
            for (var node : prefix) {
                var effect = lexicalEffect(node);
                orderedMaps.remove(node);
                var references = effectReferences(effect, node);
                replay(references, evaluated, this::source);
                var captures = new HashMap<String, Port>();
                for (var name : references) {
                    String actual = evaluated.getOrDefault(name, name);
                    ensure(actual);
                    captures.put(name, region.port(actual));
                }
                var replayed = replayNativeEffect(effect, cursor, captures);
                chargeReplayNode();
                for (var step : replayed.steps()) region.add(step);
                cursor = replayed.outputs().getLast().name();
                for (int i = 0; i < effect.outputs().size(); i++) {
                    String name = effect.outputs().get(i).name();
                    if (isCut(name)) continue;
                    String replacement = replayed.outputs().get(i).name();
                    evaluated.put(name, replacement);
                    evaluation.put(name, replacement);
                }
            }
            return cursor;
        }

        private Block replayNativeEffect(Step effect, String cursor, Map<String, Port> captures) {
            if (captures.entrySet().stream().anyMatch(entry -> !region.type(entry.getKey()).equals(entry.getValue().type()))) {
                var formals = new HashMap<String, Port>(captures.size() + 1);
                captures.keySet().forEach(name -> formals.put(name, region.port(name)));
                var start = region.port(cursor);
                formals.put(cursor, start);
                var point = new HashMap<>(captures);
                point.put(cursor, start);
                // Thread at the original descriptors. The cursor is then an ordinary
                // operand while inferring the changed data shapes and successor.
                var explicit = StructuredRandom.threadEffect(effect, rng, cursor, formals, region::freshGradientValue);
                var steps = new ArrayList<Step>(explicit.steps().size());
                for (var step : explicit.steps()) {
                    var names = step.outputs().stream().map(Port::name).toList();
                    var rebound = StructuredValueReplay.rebindRegion(step, formals::get, point::get, names,
                            region::freshGradientValue).orElse(null);
                    if (rebound == null) break;
                    steps.add(rebound);
                    for (int i = 0; i < names.size(); i++) {
                        formals.put(names.get(i), step.outputs().get(i));
                        point.put(names.get(i), rebound.outputs().get(i));
                    }
                }
                if (steps.size() == explicit.steps().size())
                    return new Block(List.of(), steps, explicit.outputs().stream().map(port -> point.get(port.name())).toList());
            }
            return StructuredRandom.threadEffect(effect, rng, cursor, captures, region::freshGradientValue);
        }

        private boolean fixedNativeEffect(WireSource source) {
            // These publications can affect a numerical objective without having a
            // cotangent of their own. Replay the native step, not a differentiated tape.
            return source.owner() == region && region.controlStages.containsKey(source.node())
                    && region.deferredEffects.containsKey(source.node())
                    && source.outputs().stream().noneMatch(name -> !name.isEmpty() && carriesFloat(region.typeHint(name)));
        }

        private List<NodeProto> randomChain(List<WireSource> target) {
            if (changed.isEmpty()) return List.of();
            var needed = Collections.newSetFromMap(new IdentityHashMap<NodeProto, Boolean>());
            for (var source : target) {
                var tape = randomTape(source);
                if (tape != null && (tape.result() != null || region.controlTapes.containsKey(source.node()) || fixedNativeEffect(source))
                        || source.owner() == region && randomMap(source.node()))
                    needed.add(source.node());
            }
            if (needed.isEmpty()) return List.of();
            var affected = new HashSet<String>();
            evaluation.forEach((formal, actual) -> {
                if (!formal.equals(actual)) affected.add(formal);
            });
            var chain = new ArrayList<NodeProto>();
            NodeProto unsupported = null;
            for (var node : region.graph.getNodeList()) {
                if (node == anchor) break;
                boolean different = references(node).stream().anyMatch(affected::contains);
                var map = region.mapStages.get(node);
                boolean effect = map != null ? map.random()
                        : directRandom(node) && region.randomTapes.containsKey(node) ? randomTape(node) != null : stochastic(node);
                if (unsupported == null && effect && (different || !chain.isEmpty())) {
                    if (map != null || randomTape(node) != null) {
                        if (map != null && !scopedMap(node)) orderedMaps.add(node);
                        chain.add(node);
                        different = true;
                    } else unsupported = node;
                }
                if (different) for (var output : node.getOutputList())
                    if (!output.isEmpty() && !isCut(output)) affected.add(output);
                if (needed.remove(node)) {
                    if (unsupported != null) throw new IllegalArgumentException(
                            "Gradient needs a replay of the RNG predecessor " + unsupported.getOpType() + " before " + node.getOpType());
                    if (needed.isEmpty()) {
                        changed.addAll(affected);
                        return chain;
                    }
                }
            }
            return List.of();
        }

        private boolean randomMap(NodeProto node) {
            var map = region.mapStages.get(node);
            return map != null && map.random();
        }

        private boolean dense(WireSource source) {
            var node = source.node();
            if ((directRandom(node) || region.controlTapes.containsKey(node)) && randomTape(source) != null) return true;
            // Fixed random values must be bound to their existing publications. An active
            // candidate may be a no-op after translation; the derivative kernel checks its effects.
            if (stochastic(node) && node.getOutputList().stream().noneMatch(active::contains)) return false;
            if (node.getOpType().equals("Identity"))
                return !hostOnly(source.owner().typeHint(node.getInput(0)));
            if (controlNode(node)) return tensorControl(node, source.owner());
            return !isStructured(node, source.owner());
        }

        private List<GradientSource> slice(Iterable<String> roots, java.util.function.Predicate<String> stop) {
            return slice(roots, stop, this::source, true);
        }

        private <S extends GradientSource> List<S> slice(Iterable<String> roots, java.util.function.Predicate<String> stop,
                                                         java.util.function.Function<String, S> resolve, boolean checkClosure) {
            var result = new ArrayList<S>();
            var visited = Collections.newSetFromMap(new IdentityHashMap<>());
            var todo = new ArrayDeque<GradientVisit<S>>();
            for (var name : roots) todo.push(new GradientVisit<>(name, null));
            while (!todo.isEmpty()) {
                var visit = todo.pop();
                var name = visit.name();
                if (visit.source() != null) {
                    result.add(visit.source());
                    continue;
                }
                if (isCut(name) || stop.test(name)) continue;
                var source = resolve.apply(name);
                if (source == null) {
                    if (checkClosure) require(initializer(name) != null, "Gradient target depends on an input not named in xs or zs: " + name);
                } else if (visited.add(source.identity())) {
                    todo.push(new GradientVisit<>(name, source));
                    for (var ref : source.dependencies()) todo.push(new GradientVisit<>(ref, null));
                }
            }
            return result;
        }

        private GradientSource source(String name) {
            if (sources.containsKey(name)) return sources.get(name);
            var original = originalSource(name);
            var result = original == null ? null : routing(original.owner(), original.node(), name);
            sources.put(name, result);
            return result;
        }

        private WireSource originalSource(String name) {
            for (var owner = region; owner != null; owner = owner.parent) {
                var node = owner.producers.get(name);
                if (node != null) return new WireSource(owner, node);
                if (owner.inputs.stream().anyMatch(port -> port.name().equals(name)) || owner.initializers.containsKey(name)) break;
            }
            return null;
        }

        private GradientSource routing(Region owner, NodeProto node, String output) {
            var graph = routingGraph(owner);
            if (controlNode(node) && !stochastic(node)
                    && OnnxPackedSequenceGradient.projectTypedControl(node, output, graph, this::sequencePack, packed))
                return sources.get(output);
            var typed = graph.typedStep(node);
            if (typed instanceof ValueOperation value && routeMap(value, output, graph)) return sources.get(output);
            var parsedCollection = typed instanceof Builtin builtin ? builtin : null;
            if (parsedCollection != null) {
                if (OnnxPackedSequenceGradient.projectAppendHistory(parsedCollection, output, graph, this::sequencePack, packed))
                    return sources.get(output);
                var editedCut = OnnxRuntimeSequenceGradient.editedCut(parsedCollection, graph, sequences::containsKey);
                if (editedCut != null) return editedSequence(output, graph, editedCut);
            }
            if (parsedCollection != null && OnnxSequenceGradient.rewrite(parsedCollection, output, graph))
                return sources.get(output);
            if (parsedCollection != null) {
                var route = SplitSequenceAdjoints.projectAddresses(parsedCollection, graph::typedProducer, this::splitEvaluationPoint,
                        region::freshGradientValue).orElse(null);
                if (route != null) return splitProjection(output, graph, route);
                if (OnnxRuntimeSequenceGradient.rewrite(parsedCollection, output, graph, this::sequencePack)) return sources.get(output);
            }
            if (OnnxPackedSequenceGradient.rewrite(node, output, graph, this::sequencePack, packed))
                return sources.get(output);
            var compiled = importedKernel(owner, node);
            if (compiled != null) return registerSource(compiled);
            if (parsedCollection == null || parsedCollection.kind() != Kind.OPTIONAL_GET_ELEMENT)
                return new WireSource(owner, node);
            var collection = parsedCollection.inputs().getFirst();
            if (isCut(collection)) return new WireSource(owner, node);
            var input = graph.typedProducer(collection) instanceof Builtin maker && maker.kind() == Kind.OPTIONAL
                    && !maker.inputs().isEmpty() ? maker.inputs().getFirst()
                    : owner.typeHint(collection) instanceof ValueType.Tensor ? collection : null;
            if (input != null && owner.typeHint(input) instanceof ValueType.Tensor) {
                graph.splice(List.of(input), List.of(output), operands -> operands);
                return sources.get(output);
            }
            return new WireSource(owner, node);
        }

        private boolean routeMap(ValueOperation operation, String output, OnnxGradientRouting graph) {
            if (operation.kind() != ValueKind.MAP_PACK && operation.kind() != ValueKind.ML_DICT_VECTORIZER
                    && operation.kind() != ValueKind.ML_CAST_MAP) return false;
            var source = CollectionAdjoints.mapSource(operation.inputs().getFirst(), graph::typedProducer);
            var cut = maps.get(source);
            if (cut != null && operation.kind() == ValueKind.MAP_PACK) {
                graph.splice(List.of(cut.packed()), List.of(output), operands -> operands);
                return true;
            }
            if (cut != null && operation.outputs().getFirst().type() instanceof ValueType.Tensor result
                    && result.descriptor().dataType().isFloating()) {
                var projection = StructuredAdjoints.projectMap(region.port(value(cut.formal())), region.port(cut.packed()),
                        operation, region::freshGradientValue);
                var inputs = new ArrayList<>(List.of(cut.packed()));
                projection.indices().ifPresent(indices -> {
                    region.add(indices);
                    var name = indices.outputs().getFirst().name();
                    bindings.put(name, name);
                    inputs.add(name);
                });
                graph.splice(inputs, List.of(output), args -> List.of(projection.evaluate(
                        name -> name.equals(cut.packed()) ? args.getFirst() : args.getLast())));
                return true;
            }
            var zip = CollectionAdjoints.zipMapProjection(operation, graph::typedProducer).orElse(null);
            if (zip == null || !(graph.type(zip.scores()) instanceof ValueType.Tensor)
                    || !(graph.type(zip.position()) instanceof ValueType.Tensor)) return false;
            // Keep selection and vocabulary checks at the evaluation point; a
            // tensor gather/scatter need not trap on the same invalid key or index.
            graph.validate(output);
            var columns = switch (zip.columns()) {
                case CollectionAdjoints.ScatterColumns sparse -> sparse.columns();
                case CollectionAdjoints.GatherColumns ordered -> ordered.columns();
            };
            graph.splice(List.of(zip.scores(), zip.position(), graph.bindIndices(columns)), List.of(output),
                    args -> List.of(StructuredAdjoints.projectZipMap(args.getFirst(), args.get(1), args.get(2),
                            zip.columns(), zip.leadingAxis())));
            return true;
        }

        private NativeTensorSource importedKernel(Region owner, NodeProto node) {
            if (stringClassifier(node)) return null;
            if (node.getOutputList().stream().noneMatch(name -> !name.isEmpty() && !isCut(name))) return null;
            var plan = retainedNative(owner, node);
            if (plan == null || plan.outputs().stream().noneMatch(name -> !name.isEmpty() && !isCut(name))) return null;
            var dependencies = new LinkedHashSet<>(plan.inputs());
            dependencies.remove("");
            boolean discrete = plan.operation() instanceof OnnxImport.CastPlan cast ? cast.discrete() : discrete(node);
            return new NativeTensorSource(owner, plan, dependencies, discrete);
        }

        private OnnxImport.NativeInvocation retainedNative(Region owner, NodeProto node) {
            var plan = replayInvocation(node, null, false);
            if (plan == null) plan = stableKernelPlan(owner, node);
            return plan != null ? plan : stableControlPlan(owner, node);
        }

        private OnnxImport.NativeInvocation replayInvocation(NodeProto node, Function<String, ValueType> point, boolean nested) {
            // String classifiers publish an ordinal here; the text label is a separate native step.
            if (stringClassifier(node)) return null;
            var prepared = preparedInvocation(node, nested);
            if (prepared != null) return prepared;
            var plan = retainedInvocations.get(node);
            // Prefer a binding to the first kernel's buffer to materializing a second literal.
            var expression = closeImportedExpression(node, point, nested);
            return expression != null ? expression : plan;
        }

        private OnnxImport.NativeInvocation preparedInvocation(NodeProto node, boolean nested) {
            if (stringClassifier(node)) return null;
            var plan = retainedInvocations.get(node);
            if (plan != null && !(plan.operation() instanceof OnnxImport.LiteralPlan)) return plan;
            if (importedInstructions.get(node) instanceof Builtin identity && identity.kind() == Kind.IDENTITY
                    && identity.outputs().getFirst().type() instanceof ValueType.Tensor) {
                boolean alias = semantics.get(node).alias();
                if (alias || node.getDomain().isEmpty() && node.getOpType().equals("Identity")) {
                    OnnxGradientRouting.NativePlan retained = alias ? new OnnxImport.AliasPlan()
                            : (operands, _) -> List.of(operands.getFirst().contiguous());
                    return new OnnxImport.NativeInvocation(identity.inputs(), node.getOutputList(), retained);
                }
            }
            return retainedRandom.get(node) instanceof OnnxImport.PreparedControl control && !control.stochastic()
                    && control.admits(changed, nested)
                    ? control.replay(node.getOutputList(), null) : null;
        }

        private OnnxImport.NativeInvocation stableKernelPlan(Region owner, NodeProto node) {
            var stage = owner.denseStages.get(node);
            var operation = stage == null ? null : stage.operation();
            if (operation instanceof Annotated annotation) operation = annotation.operation();
            if (!(operation instanceof Kernel kernel) || stochastic(node)
                    || stage.hiddenValues().stream().anyMatch(this::isCut)) return null;
            var outputs = stage.outputs();
            if (outputs.size() != kernel.outputs().size()
                    && (kernel.outputs().stream().anyMatch(port -> !outputs.contains(port) && isCut(port.name()))
                        || !sharesValidationCone(kernel, outputs))) return null;
            for (var name : kernel.inputs())
                if (changed.contains(name) && !hasSameConcreteType(owner, name)) return null;
            // This retains dimension checks that a detached expression cannot represent.
            return closeDenseRow(owner, node, List.of(kernel), outputs, false);
        }

        private boolean sharesValidationCone(Kernel kernel, List<Port> outputs) {
            var state = kernel.graph();
            var captured = state.graph();
            var roots = captured.forwardOutputs();
            int publicCount = kernel.outputs().size();
            var graph = captured.graph();
            var reachable = new BitSet(graph.values().size());
            for (var port : outputs) reachable.set(roots.get(kernel.outputs().indexOf(port)).value());
            for (var node : graph.nodes().reversed()) {
                if (node.outputs().stream().noneMatch(id -> reachable.get(id.value()))) continue;
                for (var input : node.inputs()) reachable.set(input.value());
            }
            // A sibling may have independent checks. Do not pull them into a lazy
            // selection unless its validation roots and the kernel's data ports are shared.
            for (int i = publicCount; i < roots.size(); i++) if (!reachable.get(roots.get(i).value())) return false;
            var stored = new BitSet(graph.inputs().size());
            for (var binding : state.bindings()) stored.set(binding.inputIndex());
            for (int i = stored.nextClearBit(0); i < graph.inputs().size(); i = stored.nextClearBit(i + 1))
                if (!reachable.get(graph.inputs().get(i).value())) return false;
            return true;
        }

        private OnnxImport.NativeInvocation stableControlPlan(Region owner, NodeProto node) {
            var operation = owner.controlStages.get(node);
            if (operation == null || stochastic(node)) return null;
            var body = operation instanceof Annotated annotation ? annotation.operation() : operation;
            var predicate = body instanceof If branch ? owner.generatedKernels.get(branch.condition()) : null;
            return closeDenseRow(owner, node, predicate == null ? List.of(operation) : List.of(predicate, operation),
                    operation.outputs(), true);
        }

        private boolean hasSameConcreteType(Region owner, String name) {
            var replacement = evaluation.get(name);
            return replacement != null && owner.typeHint(name) instanceof ValueType.Tensor formal
                    && formal.descriptor().shape().isFullyStatic() && formal.equals(region.typeHint(replacement));
        }

        private OnnxImport.NativeInvocation closeDenseRow(Region owner, NodeProto node, List<Step> steps,
                                                         List<Port> outputs, boolean control) {
            var row = StructuredAdjoints.denseRow(new Block(List.of(), steps, outputs), List.of()).orElse(null);
            if (row == null) return null;
            if (control) for (var name : references(node)) {
                if (isCut(name) && !row.captures().contains(name)) return null;
                // A differing capture needs a parameterized plan, not an exact closure.
                if (changed.contains(name) && !hasSameConcreteType(owner, name)) return null;
            }
            var arguments = new ArrayList<>(row.captures());
            arguments.addAll(routingGraph(owner).replayState(node, row));
            return new OnnxImport.NativeInvocation(List.copyOf(arguments), outputs.stream().map(Port::name).toList(),
                    (inputs, _) -> TensorExpressions.inline(
                            row.bind(inputs.stream().map(Tensor::descriptor).toList()), inputs));
        }

        private OnnxImport.NativeInvocation closeImportedExpression(NodeProto node,
                Function<String, ValueType> point, boolean nested) {
            var capture = retainedExpressions.get(node);
            if (capture == null || stochastic(node) || nested && !capture.unpinned()) return null;
            var owner = capture.scope();
            var expressions = capture.expressions();
            var outputs = node.getOutputList().stream().filter(name -> !name.isEmpty()).toList();
            if (outputs.isEmpty() || !nested && outputs.stream().allMatch(this::isCut)) return null;
            var roots = outputs.stream().map(expressions::get).toList();
            if (roots.stream().anyMatch(java.util.Objects::isNull)) return null;
            var dependencies = references(node);
            var boundaries = new IdentityHashMap<Tensor, String>(dependencies.size());
            var replacements = new IdentityHashMap<Tensor, Tensor>(dependencies.size());
            boolean reinfer = false;
            for (var name : dependencies) {
                var input = expressions.get(name);
                if (input == null || boundaries.put(input, name) != null) return null;
                if (!nested && !changed.contains(name)) continue;
                var replacement = evaluation.get(name);
                var actual = point != null ? point.apply(name) : replacement == null ? null : region.typeHint(replacement);
                if (!(actual instanceof ValueType.Tensor tensor)) return null;
                var expected = nested ? null : owner.typeHint(name);
                if (nested && !tensor.descriptor().shape().isFullyStatic()) return null;
                if ((expected == null ? new ValueType.Tensor(input.descriptor()) : expected).equals(actual)) continue;
                // Only specialize known concrete replacements. Generic shape declarations and
                // embedded ONNX geometry still use their original specialization path.
                if (!owner.rebindableControls.contains(node) || !tensor.descriptor().shape().isFullyStatic()
                        || !input.descriptor().hasSameElementType(tensor.descriptor())) return null;
                replacements.put(input, Tensor.input(tensor.descriptor()));
                reinfer = true;
            }
            var visited = Collections.newSetFromMap(new IdentityHashMap<Tensor, Boolean>());
            var used = new HashSet<String>();
            var leaves = new ArrayList<Tensor>();
            var stored = new ArrayList<StateEntry>();
            var pending = new ArrayDeque<>(roots);
            while (!pending.isEmpty()) {
                var value = pending.pop();
                if (!visited.add(value)) continue;
                var input = boundaries.get(value);
                if (input != null) used.add(input);
                else {
                    var origin = value.provenance().orElse(null);
                    if (origin != null) origin.producer().inputs().forEach(pending::push);
                    else {
                        var buffer = owner.importedBuffers.get(value);
                        if (buffer == null || !payloads.containsKey(buffer.name())) return null;
                        leaves.add(value);
                        stored.add(buffer);
                    }
                }
            }
            // A literal or a descriptor folded into a native operation is not
            // a data coordinate of this expression, even if its wire input was named.
            if (nested ? used.size() != dependencies.size()
                    : dependencies.stream().anyMatch(name -> changed.contains(name) && !used.contains(name))) return null;
            var externals = new LinkedHashSet<String>();
            var formals = new ArrayList<Tensor>(used.size());
            for (var name : dependencies) if (used.contains(name)) {
                externals.add(name);
                var input = expressions.get(name);
                var formal = replacements.computeIfAbsent(input, value -> Tensor.input(value.descriptor()));
                formals.add(formal);
            }
            for (var leaf : leaves) {
                var formal = Tensor.input(leaf.descriptor());
                formals.add(formal);
                replacements.put(leaf, formal);
            }
            final FunctionBody body;
            if (reinfer) {
                try {
                    body = FunctionBody.recomputing(formals, TensorExpressions.reinfer(roots, replacements));
                } catch (IllegalArgumentException | IllegalStateException | IndexOutOfBoundsException | ArithmeticException incompatible) {
                    return null;
                }
            } else body = FunctionBody.recomputing(formals, TensorExpressions.substitute(roots, replacements));
            externals.addAll(readBuffers(stored));
            return new OnnxImport.NativeInvocation(List.copyOf(externals), outputs, (args, decoder) ->
                    TensorExpressions.inline(body, args));
        }

        private Map<String, Port> splitEvaluationPoint(Set<String> dependencies) {
            var points = new HashMap<>(evaluation);
            replay(dependencies, points, this::originalSource);
            var actuals = new HashMap<String, Port>();
            for (var name : dependencies) actuals.put(name, replayedPort(name, points));
            return actuals;
        }

        private GradientSource splitProjection(String output, OnnxGradientRouting graph,
                                               SplitSequenceAdjoints.AddressProjection route) {
            var steps = route.steps();
            require((replayedNodes += steps.size()) <= Onnx.MAX_NODES, "Structured Gradient exceeds the ONNX replay size limit");
            for (var step : steps) region.add(step);
            var index = steps.getLast().outputs().getFirst().name();
            bindings.put(index, index);
            graph.splice(List.of(route.source(), index), List.of(output),
                    operands -> List.of(SequenceAdjoints.projectAddresses(operands.getFirst(), operands.getLast())));
            return sources.get(output);
        }

        private GradientSource editedSequence(String output, OnnxGradientRouting graph, OnnxRuntimeSequenceGradient.EditedCut route) {
            var indices = new LinkedHashSet<String>();
            for (var edit : route.edits()) if (!edit.position().isEmpty()) indices.add(edit.position());
            indices.add(route.position());
            var values = new HashMap<>(evaluation);
            replay(indices, values, this::originalSource);
            var edits = route.edits().stream().map(edit -> new SequenceAdjoints.Edit(
                    edit.inserted() == null ? Kind.SEQUENCE_ERASE : Kind.SEQUENCE_INSERT,
                    edit.position().isEmpty() ? Optional.empty() : Optional.of(replayedPort(edit.position(), values)))).toList();
            var selection = SequenceAdjoints.selectEdited(region.port(value(route.base())), edits,
                    replayedPort(route.position(), values), region::freshGradientValue);
            require((replayedNodes += selection.steps().size()) <= Onnx.MAX_NODES, "Structured Gradient exceeds the ONNX replay size limit");
            for (var step : selection.steps()) region.add(step);
            for (var port : List.of(selection.origin(), selection.coordinates(), selection.shape()))
                bindings.put(port.name(), port.name());
            selection.original().ifPresent(port -> bindings.put(port.name(), port.name()));
            OnnxRuntimeSequenceGradient.projectEdited(route, selection, sequencePack(route.base()), output, graph);
            return sources.get(output);
        }

        private Port replayedPort(String name, Map<String, String> values) {
            var actual = values.getOrDefault(name, name);
            ensure(actual);
            return region.port(actual);
        }

        private <S extends GradientSource> S registerSource(S source) {
            for (var name : source.outputs()) if (!name.isEmpty()) sources.put(name, source);
            return source;
        }

        private OnnxGradientRouting routingGraph(Region owner) {
            return new OnnxGradientRouting() {
                @Override public NodeProto producer(String name) {
                    var resolved = isCut(name) ? null : source(name);
                    return resolved instanceof WireSource wire ? wire.node() : null;
                }
                @Override public OnnxImport.NativeInvocation nativeProducer(String name) {
                    var resolved = isCut(name) ? null : source(name);
                    return resolved instanceof NativeTensorSource nativeTensor ? nativeTensor.invocation() : null;
                }
                @Override public ValueType type(String name) {
                    var replacement = evaluation.get(name);
                    if (replacement != null) return region.typeHint(replacement);
                    var lexical = owner.typeHint(name);
                    return lexical == null && bindings.containsKey(name) ? region.typeHint(name) : lexical;
                }
                @Override public ValueType stableType(String name) {
                    return !changed.contains(name) || isCut(name) ? type(name) : null;
                }
                @Override public OptionalLong scalarIndex(String name) {
                    var values = literalIndices(name, 0);
                    return values == null ? OptionalLong.empty() : OptionalLong.of(values[0]);
                }
                @Override public long[] vectorIndex(String name) { return literalIndices(name, 1); }
                @Override public void validate(String name) { validations.add(name); }
                @Override public String fresh() { return region.freshGradientValue(); }
                @Override public String bindIndices(long[] indices) {
                    var name = fresh();
                    require(indices.length <= Onnx.MAX_WEIGHT_BYTES / Long.BYTES, "Gradient coordinate vector exceeds the ONNX weight limit");
                    chargeReplayNode();
                    nativeIndices.put(name, indices);
                    return name;
                }
                @Override public void spliceRegion(List<String> inputs, List<String> outputs, boolean discrete,
                                                   OnnxGradientRouting.NativePlan plan) {
                    chargeReplayNode();
                    var invocation = new OnnxImport.NativeInvocation(List.copyOf(inputs), List.copyOf(outputs), plan);
                    var dependencies = new LinkedHashSet<>(inputs);
                    dependencies.remove("");
                    registerSource(new NativeTensorSource(owner, invocation, dependencies, discrete));
                }
                @Override public void chargeNested() { chargeReplayNode(); }
                @Override public void spliceValues(List<String> arguments, List<String> outputs, boolean discrete,
                                                   OnnxGradientRouting.NativeValuePlan plan) {
                    chargeReplayNode();
                    var dependencies = new LinkedHashSet<>(arguments);
                    dependencies.remove("");
                    registerSource(new NativeValueSource(owner, List.copyOf(arguments), List.copyOf(outputs), dependencies, discrete, plan));
                }
                @Override public OnnxImport.NativeInvocation preparedInvocation(NodeProto node) {
                    return GradientImport.this.preparedInvocation(node, true);
                }
                @Override public OnnxImport.NativeInvocation retainedInvocation(NodeProto node,
                        Function<String, ValueType> nestedPoint) {
                    var plan = replayInvocation(node, nestedPoint, nestedPoint != null);
                    // Packed nested regions carry their own renamed declarations.
                    return plan != null || nestedPoint == null ? plan : checkedInvocations.get(node);
                }
                @Override public OnnxImport.NativeInvocation retainedMember(NodeProto node) {
                    return retainedNative(owner, node);
                }
                @Override public OnnxImport.NativeLiteral retainedLiteral(NodeProto node) {
                    var invocation = retainedInvocations.get(node);
                    return invocation != null && invocation.operation() instanceof OnnxImport.LiteralPlan literal ? literal.literal() : null;
                }
                @Override public NestedOrigin nestedOrigin(Block block) {
                    return nestedOrigins.getOrDefault(block, NestedOrigin.EMPTY);
                }
                @Override public OnnxImport.NativeInvocation rebindInvocation(OnnxImport.NativeInvocation invocation,
                                                                       Map<String, String> names, List<String> outputs) {
                    return copyInvocation(invocation, names, outputs);
                }
                @Override public MapRegion sequenceMap(NodeProto node) {
                    return owner == region ? typedMap(node) : null;
                }
                @Override public Step typedStep(NodeProto node) {
                    if (node.getOutputCount() == 0) return null;
                    var imported = importedInstructions.get(node);
                    if (imported != null) return imported;
                    for (var lexical = owner; lexical != null; lexical = lexical.parent) {
                        var step = lexical.replayable(node, node.getOutput(0));
                        if (step != null) return step;
                    }
                    return null;
                }
                @Override public String predicateInput(If branch) {
                    return unnormalizedPredicates.getOrDefault(branch, branch.condition());
                }
                @Override public List<String> replayState(NodeProto node, StructuredAdjoints.DenseRow row) {
                    var lexical = owner;
                    while (lexical.parent != null && !lexical.controlStages.containsKey(node) && !lexical.mapStages.containsKey(node))
                        lexical = lexical.parent;
                    var forward = lexical;
                    var map = forward.mapStages.get(node);
                    var stage = map == null ? forward.controlStages.get(node) : map.primal();
                    var load = row.readState(() -> replayStateName(stage == null ? region : forward)).orElse(null);
                    if (load == null) return List.of();
                    var key = load.graph().schema().entries().stream()
                            .map(entry -> load.stateNames().getOrDefault(entry.name(), entry.name())).toList();
                    var reads = region.replayStateReads.computeIfAbsent(node, ignored -> new HashMap<>());
                    var read = reads.computeIfAbsent(key, ignored -> {
                        if (stage == null) {
                            // A nested packed instruction captures read-only tensor slots.
                            // Only RNG can mutate within a region, and a DenseRow cannot bind it here.
                            region.add(load);
                            return load;
                        }
                        int position = forward.steps.indexOf(stage);
                        require(position >= 0, "Replay state must be read in its forward scope");
                        forward.steps.add(position, load);
                        // Child regions inherit a snapshot of the parent's type table.
                        // Make the late lexical publication visible along the replay path.
                        for (var scope = region; ; scope = scope.parent) {
                            for (var port : load.outputs()) scope.values.put(port.name(), port.type());
                            if (scope == forward) break;
                        }
                        return load;
                    });
                    var names = read.outputs().stream().map(Port::name).toList();
                    for (var name : names) bindings.put(name, name);
                    return names;
                }
                @Override public MapReplay mapReplay(NodeProto node, OnnxPackedSequenceOps.TypedRow typed) {
                    if (owner != region) return null;
                    var stage = region.mapStages.get(node);
                    if (stage == null) return null;
                    if (!stage.random()) return new MapReplay(null, false, List.of());
                    if (orderedMaps.contains(node)) return new MapReplay(null, true, List.of());
                    String start = region.mapRandomStart(node, stage.primal());
                    bindings.put(start, start);
                    var recorded = stage.primal() instanceof SequenceMap primal
                            && references(node).stream().noneMatch(changed::contains)
                            && OnnxImport.subgraphs(node).stream().noneMatch(OnnxGraphAnnotations::requiresScope)
                            ? region.recordMapPrimal(node, primal, stage.localState(), typed) : List.<String>of();
                    for (var name : recorded) bindings.put(name, name);
                    return new MapReplay(start, false, recorded);
                }
            };
        }

        private long[] literalIndices(String name, int rank) {
            if (name.isEmpty() || isCut(name)) return null;
            TensorProto tensor = initializer(name) instanceof TensorProto literal ? literal : null;
            if (tensor == null) {
                if (!(source(name) instanceof WireSource wire)) return null;
                var node = wire.node();
                if (!node.getDomain().isEmpty() || !node.getOpType().equals("Constant") || node.getAttributeCount() != 1)
                    return null;
                var attribute = node.getAttribute(0);
                if (rank == 0 && attribute.getName().equals("value_int") && attribute.hasI())
                    return new long[]{attribute.getI()};
                if (rank == 1 && attribute.getName().equals("value_ints") && attribute.getType() == AttributeType.INTS)
                    return attribute.getIntsList().stream().mapToLong(Long::longValue).toArray();
                if (attribute.getName().equals("value") && attribute.hasT()) tensor = attribute.getT();
            }
            if (tensor == null || tensor.getDimsCount() != rank) return null;
            long count = rank == 0 ? 1 : tensor.getDims(0);
            if (count < 0 || count > Onnx.MAX_NODES) return null;
            var type = tensor.getDataType() == OnnxTensor.INT32.number ? OnnxTensor.INT32
                    : tensor.getDataType() == OnnxTensor.INT64.number ? OnnxTensor.INT64 : null;
            if (type == null) return null;
            int length = (int) count * (type == OnnxTensor.INT32 ? Integer.BYTES : Long.BYTES);
            var bytes = ByteBuffer.wrap(type.literal(tensor, length, external).data(length)).order(ByteOrder.nativeOrder());
            var result = new long[(int) count];
            for (int i = 0; i < count; i++) result[i] = type == OnnxTensor.INT32 ? bytes.getInt() : bytes.getLong();
            return result;
        }

        private void bindGuardedCuts(String target, List<Port> cuts, List<Port> actuals) {
            var pending = new ArrayDeque<String>();
            var visited = new HashSet<String>();
            pending.push(target);
            while (!pending.isEmpty()) {
                var name = pending.pop();
                if (evaluation.containsKey(name) || !visited.add(name)) continue;
                var guard = region.guarded.get(name);
                if (guard != null) {
                    // This is the value selected by the enclosing invocation, not
                    // the initializer payload; a caller override stays visible.
                    var port = guard.outputs().getFirst();
                    cuts.add(port);
                    actuals.add(port);
                } else {
                    var producer = region.producers.get(name);
                    if (producer != null) references(producer).forEach(pending::push);
                }
            }
        }

        private Object initializer(String name) {
            for (var owner = region; owner != null; owner = owner.parent) {
                var literal = owner.initializers.get(name);
                if (literal != null) return literal;
                var guarded = owner.guarded.get(name);
                if (guarded != null) return guarded;
                if (owner.inputs.stream().anyMatch(port -> port.name().equals(name))) break;
            }
            return null;
        }

        private String value(String name) {
            String actual = evaluation.getOrDefault(name, name);
            ensure(actual);
            return actual;
        }

        private ValueType type(String name) {
            ensure(name);
            return region.type(name);
        }

        private void ensure(String name) {
            if (region.values.containsKey(name)) return;
            var literal = initializer(name);
            if (literal instanceof TensorProto || literal instanceof SparseTensorProto) region.initializers.putIfAbsent(name, literal);
            region.materialize(name);
        }
    }

    private OnnxImport.NativeInvocation copyInvocation(OnnxImport.NativeInvocation original, Map<String, String> names,
                                                       List<String> outputs) {
        chargeReplayNode();
        var inputs = original.inputs().stream().map(name -> names.getOrDefault(name, name)).toList();
        return new OnnxImport.NativeInvocation(inputs, outputs, original.operation());
    }

    private void chargeReplayNode() {
        require(++replayedNodes <= Onnx.MAX_NODES, "Structured Gradient exceeds the ONNX replay size limit");
    }

    private boolean discrete(GradientSource source) {
        if (source instanceof NativeValueSource nativeValue) return nativeValue.discrete();
        if (source instanceof NativeTensorSource nativeTensor) return nativeTensor.discrete();
        return discrete(((WireSource) source).node());
    }

    private static boolean discrete(NodeProto node) {
        if (OnnxSequenceAdjointOps.matches(node) && (node.getOpType().equals("SequenceAddresses")
                || node.getOpType().equals("SequenceLayout"))) return true;
        if (!node.getDomain().isEmpty()) return false;
        if (directRandom(node)) return !node.getOpType().equals("Dropout");
        return switch (node.getOpType()) {
            case "Shape", "Size", "NonZero", "NonMaxSuppression", "ArgMin", "ArgMax", "SequenceLength", "OptionalHasElement",
                    "Equal", "Less", "LessOrEqual", "Greater", "GreaterOrEqual", "IsNaN", "IsInf", "BitCast" -> true;
            case "Cast" -> node.getAttributeList().stream().filter(attr -> attr.getName().equals("to")).anyMatch(attr ->
                    attr.getI() != OnnxTensor.FLOAT16.number && attr.getI() != OnnxTensor.BFLOAT16.number
                            && attr.getI() != OnnxTensor.FLOAT32.number && attr.getI() != OnnxTensor.FLOAT64.number);
            default -> false;
        };
    }

    private static boolean carriesFloat(ValueType value) {
        if (value == null) return true; // Unpublished intermediates in a tensor kernel have no host descriptor.
        return switch (value) {
            case ValueType.Tensor tensor -> tensor.descriptor().dataType().isFloating() && !tensor.descriptor().hasLogicalFormat();
            case ValueType.Sparse sparse -> sparse.descriptor().dataType().isFloating();
            case ValueType.Sequence sequence -> carriesFloat(sequence.element());
            case ValueType.OptionalValue optional -> carriesFloat(optional.element());
            case ValueType.Associative map -> carriesFloat(map.element());
            default -> false;
        };
    }

    private static boolean controlNode(NodeProto node) {
        return node.getDomain().isEmpty() && switch (node.getOpType()) {
            case "If", "Loop", "Scan" -> true;
            default -> false;
        };
    }

    private static boolean tensorControl(NodeProto node, Region region) {
        return OnnxImport.subgraphs(node).stream().noneMatch(OnnxStructuredImport::usesStructuredValues)
                && references(node).stream().noneMatch(name -> hostOnly(region.typeHint(name)))
                && node.getOutputList().stream().noneMatch(name -> hostOnly(region.typeHint(name)));
    }

    private boolean portableControlGeometry(NodeProto node) {
        boolean loop = node.getOpType().equals("Loop");
        if (!loop && !node.getOpType().equals("If")) return false;
        for (var body : OnnxImport.subgraphs(node)) {
            // Ranked non-control annotations are constraints on a fresh decode.
            if (body.getInputList().stream().skip(loop ? 2 : 0).anyMatch(OnnxStructuredImport::rankedAnnotation)
                    || body.getOutputList().stream().skip(loop ? 1 : 0).anyMatch(OnnxStructuredImport::rankedAnnotation)
                    || body.getValueInfoList().stream().anyMatch(OnnxStructuredImport::rankedAnnotation)) return false;
            for (var child : body.getNodeList()) {
                if (semantics.get(child).alias()) continue;
                if (!child.getDomain().isEmpty()) return false;
                boolean portable = switch (child.getOpType()) {
                    case "If", "Loop" -> portableControlGeometry(child);
                    case "Add", "Sub", "Mul", "Div", "Equal", "Less", "Greater", "And", "Or" ->
                            semantics.get(child).opset() >= 7;
                    case "Constant", "Identity", "Neg", "Sqrt", "Exp", "Log", "Reciprocal", "Abs",
                            "Relu", "Sigmoid", "Tanh", "Not", "RandomUniform", "RandomNormal",
                            "RandomUniformLike", "RandomNormalLike", "Conv", "ConvTranspose", "MaxPool", "AveragePool" -> true;
                    // Inactive Dropout may fold a named mask to a descriptor-sized fill.
                    case "Dropout" -> child.getOutputCount() == 1 || child.getOutput(1).isEmpty();
                    default -> false;
                };
                if (!portable) return false;
            }
        }
        return true;
    }

    private static boolean rankedAnnotation(ValueInfoProto value) {
        return value.getType().hasTensorType() && value.getType().getTensorType().hasShape();
    }

    private boolean scan8(NodeProto node) {
        return node.getOpType().equals("Scan") && node.getDomain().isEmpty() && semantics.get(node).opset() == 8;
    }

    private static boolean numericSample(NodeProto node) {
        return directRandom(node) && !node.getOpType().equals("Dropout");
    }

    private static List<ValueType> scan8Formals(NodeProto node, AttributeProto scanCount, Region region) {
        int operands = node.getInputCount() - 1;
        require(scanCount != null && scanCount.getType() == AttributeType.INT && scanCount.hasI()
                        && scanCount.getI() >= 1 && scanCount.getI() <= operands,
                "Scan-8 needs a positive INT num_scan_inputs within its operand count");
        int carries = operands - (int) scanCount.getI();
        var types = new ArrayList<ValueType>(operands);
        for (int i = 0; i < operands; i++) {
            var name = node.getInput(i + 1);
            require(!name.isEmpty(), "Scan-8 requires named state/stream inputs");
            var type = region.type(name);
            var shape = OnnxValueTypes.shape(type);
            int axes = i < carries ? 1 : 2;
            if (shape.isRanked()) {
                require(shape.rank() >= axes, "Scan-8 operand has too few axes: " + name);
                var member = Shape.ofDimensions(shape.dimensions().subList(axes, shape.rank()).toArray(Dimension[]::new));
                type = OnnxValueTypes.withShape(type, member);
            }
            types.add(type);
        }
        return types;
    }

    private static ValueType scan8Formal(ValueInfoProto info, ValueType inferred, Map<DynamicDimension, Dimension> bindings) {
        if (!info.hasType()) return inferred;
        var declared = OnnxValueTypes.read(info.getType());
        require(declared.accepts(inferred), "Scan-8 body input annotation differs for " + info.getName());
        var annotation = OnnxValueTypes.shape(declared);
        var operand = OnnxValueTypes.shape(inferred);
        if (!annotation.isRanked()) return inferred;
        if (!operand.isRanked()) return declared;
        Dimension[] members = null;
        for (int axis = 0; axis < annotation.rank(); axis++) {
            var given = annotation.dimension(axis);
            var known = operand.dimension(axis);
            if (given instanceof DynamicDimension symbol && known.isStatic()) {
                var previous = bindings.putIfAbsent(symbol, known);
                require(previous == null || previous.equals(known), "Scan-8 body input annotation differs for " + info.getName());
            }
            if (!given.isStatic() && (known.isStatic() || given instanceof ExpressionDimension && known instanceof DynamicDimension)) {
                if (members == null) members = annotation.dimensions().toArray(Dimension[]::new);
                members[axis] = known;
            }
        }
        return members == null ? declared : OnnxValueTypes.withShape(declared, Shape.ofDimensions(members));
    }

    private static ValueType bindScan8Dimensions(ValueType type, Map<DynamicDimension, Dimension> bindings) {
        var shape = OnnxValueTypes.shape(type);
        if (!shape.isRanked()) return type;
        Dimension[] members = null;
        for (int axis = 0; axis < shape.rank(); axis++) {
            if (!(shape.dimension(axis) instanceof DynamicDimension symbol)) continue;
            var known = bindings.get(symbol);
            if (known == null) continue;
            if (members == null) members = shape.dimensions().toArray(Dimension[]::new);
            members[axis] = known;
        }
        return members == null ? type : OnnxValueTypes.withShape(type, Shape.ofDimensions(members));
    }

    private static boolean directRandom(NodeProto node) {
        return node.getDomain().isEmpty() && switch (node.getOpType()) {
            case "Dropout", "RandomUniform", "RandomUniformLike", "RandomNormal", "RandomNormalLike",
                    "Bernoulli", "Multinomial" -> true;
            default -> false;
        };
    }

    static boolean stochastic(NodeProto node) {
        return directRandom(node) || OnnxImport.subgraphs(node).stream().flatMap(graph -> graph.getNodeList().stream())
                .anyMatch(OnnxStructuredImport::stochastic);
    }

    private static StoredValue.Text storedText(TensorProto tensor) {
        var type = new ValueType.Text(OnnxValueLiterals.shape(tensor));
        return new StoredValue.Text(type, OnnxValueLiterals.strings(tensor));
    }

    private StoredValue.Sparse storedSparse(SparseTensorProto tensor) {
        var layout = OnnxSparse.read(tensor);
        var indices = canonicalBytes(OnnxValueLiterals.flatIndices(layout, tensor.getIndices(), external), Long.BYTES);
        charge(indices.size());
        var values = tensor.getValues();
        var packed = Shape.of(layout.count());
        if (layout.type() instanceof ValueType.SparseSpecial special && special.tensor() instanceof ValueType.Text)
            return new StoredValue.Sparse(layout.type(), indices, StoredValue.Bytes.of(MemorySegment.NULL),
                    OnnxValueLiterals.strings(values));
        StoredValue.Bytes data;
        if (layout.type() instanceof ValueType.Sparse numeric) {
            var descriptor = numeric.descriptor().withShape(packed);
            int length = Onnx.tensorBytes(descriptor);
            require(length <= Onnx.MAX_WEIGHT_BYTES, "Initializer exceeds the ONNX weight limit: " + values.getName());
            var format = OnnxTensor.of(descriptor);
            data = canonicalBytes(format.literal(values, length, external).data(length), format.width);
        } else {
            var complex = (ValueType.Complex) ((ValueType.SparseSpecial) layout.type()).tensor();
            var storage = OnnxValueLiterals.complexStorage(new ValueType.Complex(complex.precision(), packed));
            data = canonicalBytes(OnnxValueLiterals.complexBytes(values, storage, external), OnnxTensor.of(storage).width);
        }
        charge(data.size());
        return new StoredValue.Sparse(layout.type(), indices, data, List.of());
    }

    private static StoredValue.Bytes canonicalBytes(byte[] payload, int laneWidth) {
        if (ByteOrder.nativeOrder() == ByteOrder.BIG_ENDIAN) {
            for (int lane = 0; lane < payload.length; lane += laneWidth) {
                for (int lo = lane, hi = lane + laneWidth - 1; lo < hi; lo++, hi--) {
                    byte swap = payload[lo];
                    payload[lo] = payload[hi];
                    payload[hi] = swap;
                }
            }
        }
        return StoredValue.Bytes.of(MemorySegment.ofArray(payload));
    }

    private String saveBuffer(TensorDescriptor descriptor, byte[] bytes) {
        charge(bytes.length);
        var name = prefix + "structured/literal/" + entries.size();
        entries.add(new StateEntry(name, StateRole.BUFFER, descriptor));
        payloads.put(name, MemorySegment.ofArray(bytes));
        return name;
    }

    private void charge(long bytes) {
        savedBytes = Math.addExact(savedBytes, bytes);
        require(savedBytes <= Onnx.MAX_TOTAL_WEIGHT_BYTES, "Structured ONNX state exceeds the total weight limit");
    }

    private Step step(NodeProto node, Region region) {
        var context = semantics.get(node);
        long opset = context.opset();
        require(node.getUnknownFields().asMap().isEmpty(), "Unsupported structured ONNX node fields");
        var inputs = node.getInputList();
        if (OnnxFlexAttention.needsScope(node)) return region.flexAttention(node, opset);
        if (valueIdentity(node)) {
            require(opset == OnnxMapAdjointOps.VERSION, "Unsupported ValueIdentity opset: " + opset);
            arity(node, 1, 1);
            require(node.getOutputCount() == 1 && !node.getInput(0).isEmpty() && !node.getOutput(0).isEmpty(),
                    "ValueIdentity requires one named input and output");
            OnnxMl.attributes(node.getOpType(), node, Map.of());
            return new Builtin(Kind.IDENTITY, inputs, List.of(new Port(node.getOutput(0), region.type(node.getInput(0)))), 0, false);
        }
        if (!context.alias() && node.getOpType().equals("Constant")) return constant(node, opset, region.annotation(node.getOutputCount() == 1 ? node.getOutput(0) : ""));
        if (!context.alias() && (OnnxMapAdjointOps.matches(node) || OnnxSequenceAdjointOps.matches(node) || isTypedOperator(node))) {
            var types = inputs.stream().map(name -> name.isEmpty() ? null : region.type(name)).toList();
            var outputs = new HashMap<String, ValueType>();
            for (var name : node.getOutputList()) {
                var annotation = region.annotation(name);
                if (annotation != null) outputs.put(name, annotation);
            }
            if (OnnxMapAdjointOps.matches(node)) return OnnxMapAdjointOps.read(node, opset, types, outputs);
            if (OnnxSequenceAdjointOps.matches(node)) return OnnxSequenceAdjointOps.read(node, opset, types, outputs);
            if (OnnxTextAndMaps.matches(node, opset, types) || (node.getDomain().isEmpty() && TEXT_OPS.contains(node.getOpType()))
                    || (node.getDomain().equals("ai.onnx.ml") && MAP_OPS.contains(node.getOpType())))
                return OnnxTextAndMaps.read(node, opset, types, outputs);
            if (OnnxComplexOps.matches(node, opset, types)) return OnnxComplexOps.read(node, opset, types, outputs);
            if (OnnxNativeIndexing.matches(node, opset, types)) return OnnxNativeIndexing.read(node, opset, types, outputs);
            if (OnnxNativeConversions.matches(node, opset, types)) return OnnxNativeConversions.read(node, opset, types, outputs);
            if (OnnxNativeUpdates.matches(node, opset, types)) return OnnxNativeUpdates.read(node, opset, types, outputs);
            if (OnnxNativeUnique.matches(node, opset, types)) return OnnxNativeUnique.read(node, opset, types, outputs);
            if (OnnxNativeResize.matches(node, opset, types)) return OnnxNativeResize.read(node, opset, types, outputs);
            if (OnnxNativeGridSample.matches(node, types)) return OnnxNativeGridSample.read(node, opset, types, outputs);
            throw new IllegalArgumentException("This operator does not accept these ONNX value types");
        }
        var attrs = new Attributes(node);
        return switch (node.getOpType()) {
            case "ImageDecoder" -> {
                require(!context.alias() && node.getDomain().isEmpty() && opset >= 20
                                && inputs.size() == 1 && !inputs.getFirst().isEmpty() && node.getOutputCount() == 1,
                        "ImageDecoder requires one input and one output in opset 20+");
                String format = attrs.string("pixel_format", "RGB");
                var channels = switch (format) {
                    case "RGB" -> StructuredOps.PixelFormat.RGB;
                    case "BGR" -> StructuredOps.PixelFormat.BGR;
                    case "Grayscale" -> StructuredOps.PixelFormat.GRAYSCALE;
                    default -> throw new IllegalArgumentException("Unknown ImageDecoder pixel format: " + format);
                };
                attrs.done();
                yield StructuredOps.decodeImage(node.getOutput(0), region.port(inputs.getFirst()), channels);
            }
            case "If" -> {
                require(inputs.size() == 1 && !inputs.getFirst().isEmpty(), "If needs one condition");
                var first = region(attrs.graph("then_branch"), region, region.loopBody);
                var second = region(attrs.graph("else_branch"), region, region.loopBody);
                attrs.done();
                var conditional = StructuredOps.conditional(region.predicate(inputs.getFirst()), first, second, node.getOutputList());
                if (!conditional.condition().equals(inputs.getFirst()))
                    unnormalizedPredicates.put(conditional, inputs.getFirst());
                for (var output : conditional.outputs()) requireVersion(output.type(), opset, "If");
                yield conditional;
            }
            case "Loop" -> {
                var body = region(attrs.graph("body"), region, true);
                attrs.done();
                var carried = inputs.subList(Math.min(2, inputs.size()), inputs.size());
                var initial = carried.stream().map(region::port).toList();
                var loop = StructuredOps.loop(argument(inputs, 0).map(region::port), argument(inputs, 1).map(region::port),
                        initial, body, node.getOutputList());
                var outputs = new ArrayList<Port>(loop.outputs().size());
                for (int i = 0; i < loop.outputs().size(); i++) {
                    var port = loop.outputs().get(i);
                    var type = port.type();
                    requireVersion(type, opset, "Loop");
                    var annotated = region.annotation(port.name());
                    // Older structured imports permit a bare final publication of a present optional carry.
                    if (i < carried.size() && type instanceof ValueType.OptionalValue optional && annotated != null
                            && !(annotated instanceof ValueType.OptionalValue)) type = optional.element();
                    outputs.add(new Port(port.name(), region.annotated(port.name(), type)));
                }
                yield new Loop(loop.tripCount(), loop.condition(), loop.initial(), body, outputs);
            }
            case "Scan" -> {
                var graph = attrs.graph("body");
                var formals = opset == 8 ? scan8Formals(node, attrs.values.get("num_scan_inputs"), region) : List.<ValueType>of();
                var body = region(graph, region, false, null, null, formals);
                var annotations = new HashMap<String, ValueType>();
                for (var name : node.getOutputList()) {
                    var annotation = region.annotation(name);
                    if (annotation != null) annotations.put(name, annotation);
                }
                yield OnnxNativeScan.read(node, opset, attrs.values, body, region.values, annotations);
            }
            case "SequenceMap" -> {
                require(opset >= 17, "SequenceMap requires opset 17");
                var body = region(attrs.graph("body"), region, region.loopBody);
                attrs.done();
                var operands = inputs.stream().map(region::port).toList();
                var mapped = StructuredOps.sequenceMap(operands, body, node.getOutputList());
                for (var operand : operands) tensorElement(operand.type() instanceof ValueType.Sequence sequence
                        ? sequence.element() : operand.type());
                for (var output : body.outputs()) tensorElement(output.type());
                yield mapped;
            }
            default -> builtin(node, region, attrs, context);
        };
    }

    private ValueConstant constant(NodeProto node, long opset, ValueType annotation) {
        require(node.getInputCount() == 0 && node.getOutputCount() == 1 && node.getAttributeCount() == 1,
                "Structured Constant needs one value attribute and one output");
        var attr = node.getAttribute(0);
        require(attr.getUnknownFields().asMap().isEmpty() && !attr.hasRefAttrName(), "Unsupported Constant fields");
        var name = node.getOutput(0);
        if (attr.hasT() && attr.getName().equals("value") && attr.getType() == AttributeType.TENSOR)
            return OnnxValueLiterals.tensor(name, attr.getT(), external, this::saveBuffer);
        if (attr.hasSparseTensor() && attr.getName().equals("sparse_value") && attr.getType() == AttributeType.SPARSE_TENSOR) {
            require(opset >= 11, "Sparse Constant requires opset 11");
            var sparse = attr.getSparseTensor();
            return annotation instanceof ValueType.SparseTensor || !OnnxValueTypes.specialDtype(sparse.getValues().getDataType())
                    ? OnnxValueLiterals.sparse(name, sparse, external, this::saveBuffer)
                    : OnnxValueLiterals.denseSpecialSparse(name, sparse, external, this::saveBuffer);
        }
        return OnnxValueLiterals.textConstant(name, attr, opset);
    }

    private static Optional<String> argument(List<String> inputs, int at) {
        return at >= inputs.size() || inputs.get(at).isEmpty() ? Optional.empty() : Optional.of(inputs.get(at));
    }

    private static Builtin builtin(NodeProto node, Region region, Attributes attrs, OnnxLocalFunctions.Node context) {
        var kind = node.getOpType().equals("Identity") || context.alias() ? Kind.IDENTITY : BUILTINS.get(node.getOpType());
        var inputs = node.getInputList().stream().filter(name -> !name.isEmpty()).toList();
        long opset = context.opset();
        require(node.getOutputCount() == 1, "Expected exactly one output");
        int min = switch (kind) {
            case IDENTITY -> 1;
            case OPTIONAL, OPTIONAL_HAS_ELEMENT, OPTIONAL_GET_ELEMENT -> 15;
            default -> 11;
        };
        boolean extended = extendedBuiltin(node);
        if (extended) require(opset == OnnxMapAdjointOps.VERSION, "Unsupported Synaptik " + node.getOpType() + " opset: " + opset);
        else require(context.alias() || opset >= min, node.getOpType() + " requires opset " + min);
        String result = node.getOutput(0);
        var first = argument(inputs, 0).map(region::port);
        var operation = switch (kind) {
            case DEFAULT_INPUT, STATE_VALUE -> throw new AssertionError("Not an ONNX operation");
            case IDENTITY -> {
                arity(node, 1, 1);
                var type = first.orElseThrow().type();
                if (!context.alias()) requireVersion(type, opset, "Identity");
                yield new Builtin(kind, inputs, List.of(new Port(result, type)), 0, false);
            }
            case SEQUENCE_EMPTY -> {
                arity(node, 0, 0);
                if (extended) {
                    var type = attrs.type("type");
                    require(type != null, "Synaptik SequenceEmpty requires its element type");
                    yield StructuredOps.sequenceEmpty(result, OnnxValueTypes.read(type));
                }
                yield StructuredOps.sequenceEmpty(result, OnnxValueTypes.readTensor(
                        attrs.integer("dtype", OnnxTensor.FLOAT32.number), Shape.unranked()));
            }
            case SEQUENCE_CONSTRUCT -> {
                arity(node, 1, Onnx.MAX_NODES);
                var members = inputs.stream().map(region::port).toList();
                if (!extended) for (var member : members) tensorElement(member.type());
                yield StructuredOps.sequence(result, members);
            }
            case SEQUENCE_INSERT -> {
                arity(node, 2, 3);
                var value = region.port(inputs.get(1));
                if (!extended) tensorElement(value.type());
                yield StructuredOps.sequenceInsert(result, first.orElseThrow(), value, argument(inputs, 2).map(region::port));
            }
            case SEQUENCE_ERASE -> {
                arity(node, 1, 2);
                yield StructuredOps.sequenceErase(result, first.orElseThrow(), argument(inputs, 1).map(region::port));
            }
            case SEQUENCE_AT -> {
                arity(node, 2, 2);
                var source = first.orElseThrow();
                yield StructuredOps.sequenceAt(result, source, region.port(inputs.get(1)));
            }
            case SEQUENCE_LENGTH -> {
                arity(node, 1, 1);
                yield StructuredOps.sequenceLength(result, first.orElseThrow());
            }
            case OPTIONAL -> {
                arity(node, 0, 1);
                var declared = attrs.type("type");
                if (first.isEmpty()) {
                    require(declared != null, "An absent Optional needs its element type");
                    yield StructuredOps.absent(result, OnnxValueTypes.read(declared));
                }
                var value = first.orElseThrow();
                if (declared != null) require(OnnxValueTypes.read(declared).accepts(value.type()), "Optional type differs from input");
                yield StructuredOps.optional(result, value);
            }
            case OPTIONAL_HAS_ELEMENT, OPTIONAL_GET_ELEMENT -> {
                arity(node, kind == Kind.OPTIONAL_HAS_ELEMENT ? 0 : 1, 1);
                require(extended || first.isEmpty() || first.orElseThrow().type() instanceof ValueType.OptionalValue || opset >= 18,
                        "Optional inspection of a bare value requires opset 18");
                yield kind == Kind.OPTIONAL_HAS_ELEMENT ? StructuredOps.hasElement(result, first)
                        : StructuredOps.getElement(result, first.orElseThrow());
            }
            case CONCAT_FROM_SEQUENCE -> {
                var geometry = sequenceGeometry(node, attrs, false);
                var source = first.orElseThrow();
                tensorElement(sequence(source.type()).element());
                yield StructuredOps.concatenate(result, source, geometry.axis(), geometry.flag());
            }
            case SPLIT_TO_SEQUENCE -> {
                var geometry = sequenceGeometry(node, attrs, true);
                var source = first.orElseThrow();
                tensorElement(source.type());
                yield StructuredOps.split(result, source, argument(inputs, 1).map(region::port), geometry.axis(), geometry.flag());
            }
        };
        attrs.done();
        // An intermediate's collection extent can narrow in an enclosing region's declaration;
        // only the publication checks it, not each producer of the sequence.
        return operation;
    }

    record SequenceGeometry(int axis, boolean flag) {}

    static SequenceGeometry sequenceGeometry(NodeProto node, boolean split) {
        var attributes = new Attributes(node);
        var geometry = sequenceGeometry(node, attributes, split);
        attributes.done();
        return geometry;
    }

    private static SequenceGeometry sequenceGeometry(NodeProto node, Attributes attributes, boolean split) {
        arity(node, 1, split ? 2 : 1);
        if (split) return new SequenceGeometry(attributes.integer("axis", 0), attributes.flag("keepdims", 1));
        return new SequenceGeometry(attributes.integer("axis", null), attributes.flag("new_axis", 0));
    }

    private static void requireVersion(ValueType type, long opset, String op) {
        int before = switch (type) {
            case ValueType.Tensor ignored -> 1;
            case ValueType.Text ignored -> 1;
            case ValueType.Complex ignored -> 1;
            case ValueType.Associative ignored -> 1;
            case ValueType.SparseTensor ignored -> 1;
            case ValueType.Sequence ignored -> op.equals("Identity") ? 14 : 13;
            case ValueType.OptionalValue ignored -> 16;
        };
        require(opset >= before, op + " with " + type + " requires opset " + before);
    }

    private static void arity(NodeProto node, int min, int max) {
        var inputs = node.getInputList();
        require(inputs.size() >= min && inputs.size() <= max, node.getOpType() + " input arity differs");
        for (int i = 0; i < inputs.size(); i++) if (inputs.get(i).isEmpty())
            require(i >= min && i == inputs.size() - 1, "Missing required input of " + node.getOpType());
    }

    private static ValueType.Tensor tensor(ValueType type) {
        require(type instanceof ValueType.Tensor, "Expected a tensor, got " + type);
        return (ValueType.Tensor) type;
    }

    private static ValueType tensorElement(ValueType type) {
        require(type instanceof ValueType.Tensor || type instanceof ValueType.Text || type instanceof ValueType.Complex,
                "Expected a tensor element, got " + type);
        return type;
    }

    private static ValueType.Sequence sequence(ValueType type) {
        require(type instanceof ValueType.Sequence, "Expected a sequence, got " + type);
        return (ValueType.Sequence) type;
    }

    private static final class Attributes {
        final Map<String, AttributeProto> values = new HashMap<>();

        Attributes(NodeProto node) {
            for (var a : node.getAttributeList())
                require(!a.getName().isEmpty() && !a.hasRefAttrName() && a.getUnknownFields().asMap().isEmpty()
                        && values.putIfAbsent(a.getName(), a) == null, "Invalid structured attribute: " + a.getName());
        }

        GraphProto graph(String name) {
            var a = values.remove(name);
            require(a != null && a.getType() == AttributeType.GRAPH && a.hasG(), "Expected graph attribute " + name);
            return a.getG();
        }

        TypeProto type(String name) {
            var a = values.remove(name);
            if (a == null) return null;
            require(a.getType() == AttributeType.TYPE_PROTO && a.hasTp(), "Expected type attribute " + name);
            return a.getTp();
        }

        int integer(String name, Integer fallback) {
            var a = values.remove(name);
            if (a == null && fallback != null) return fallback;
            require(a != null && a.getType() == AttributeType.INT && a.hasI(), "Expected integer attribute " + name);
            return Math.toIntExact(a.getI());
        }

        String string(String name, String fallback) {
            var a = values.remove(name);
            if (a == null) return fallback;
            require(a.getType() == AttributeType.STRING && a.hasS() && a.getS().isValidUtf8(),
                    "Expected UTF-8 string attribute " + name);
            return a.getS().toStringUtf8();
        }

        boolean flag(String name, int fallback) {
            int value = integer(name, fallback);
            require(value == 0 || value == 1, name + " must be zero or one");
            return value == 1;
        }

        void done() { require(values.isEmpty(), "Unsupported attributes: " + values.keySet()); }
    }
}
