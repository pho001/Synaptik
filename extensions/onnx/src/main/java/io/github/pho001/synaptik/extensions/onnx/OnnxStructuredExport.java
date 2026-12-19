package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.CollectionAdjoints;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StoredValue;
import io.github.pho001.synaptik.artifact.StructuredGraph.*;
import io.github.pho001.synaptik.artifact.StructuredOps;
import io.github.pho001.synaptik.artifact.ValueImageOps;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.DeviceConfigurationProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.StringStringEntryProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.state.StateSnapshot;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

/** Emits saved native operations; no original NodeProto or model data is retained by the artifact. */
final class OnnxStructuredExport {
    private final Set<String> taken;
    private final List<OnnxExport.Initializer> weights = new ArrayList<>();
    private final List<TensorProto> rootLiterals = new ArrayList<>();
    private final StateSnapshot state;
    private final GraphProto.Builder root;
    private final int opset;
    private int initializerCount;
    private long weightBytes;
    private int nodes;
    private int next;
    private boolean ml;
    private boolean synaptikOps;

    private OnnxStructuredExport(StateSnapshot state, GraphProto.Builder root, int opset, Set<String> taken) {
        this.state = state;
        this.taken = taken;
        this.root = root;
        this.opset = opset;
    }

    static OnnxExport.Prepared prepare(ModelArtifact artifact) {
        var program = artifact.program();
        var block = program.structuredInference().orElseThrow().root();
        int opset = minimumOpset(block);
        var emission = emitRoot(artifact, name(program), block, opset, new HashSet<>(),
                program.inputNames(), program.outputNames(), Set.of(), Set.of());
        var model = model(program, emission, opset).build();
        require(model.getSerializedSize() <= Onnx.MAX_BYTES, "ONNX graph exceeds the 16 MiB limit");
        return new OnnxExport.Prepared(model, emission.weights(), emission.bytes(),
                OnnxExport.fitsEmbedded(model, emission.weights(), emission.bytes()));
    }

    static String name(ModelProgram program) {
        return program.metadata().map(source -> source.graphName()).filter(graph -> !graph.isEmpty()).orElse("synaptik");
    }

    static ModelProto.Builder model(ModelProgram program, Emission emission, int opset) {
        var source = program.metadata().orElse(null);
        var graph = emission.graph();
        if (source != null) {
            if (!source.graphDocument().isEmpty()) graph.setDocString(source.graphDocument());
            source.graphProperties().forEach((k, v) -> graph.addMetadataProps(StringStringEntryProto.newBuilder().setKey(k).setValue(v)));
        }
        var configurations = program.annotations().map(value -> value.configurations()).orElse(List.of());
        int ir = OnnxExport.irVersion(opset);
        if (!configurations.isEmpty()) ir = Math.max(ir, 11);
        var model = ModelProto.newBuilder().setIrVersion(ir)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(opset)).setGraph(graph);
        if (emission.ml()) model.addOpsetImport(OperatorSetIdProto.newBuilder().setDomain("ai.onnx.ml").setVersion(4));
        if (emission.synaptikOps()) model.addOpsetImport(OperatorSetIdProto.newBuilder()
                .setDomain(OnnxMapAdjointOps.DOMAIN).setVersion(OnnxMapAdjointOps.VERSION));
        OnnxExport.describeModel(model, source);
        configurations.forEach(config -> model.addConfiguration(
                DeviceConfigurationProto.newBuilder().setName(config.name()).setNumDevices(config.devices()).addAllDevice(config.names())));
        return model;
    }

    record Slot(String name, ValueType type) {}

    record Emission(GraphProto.Builder graph, List<OnnxExport.Initializer> weights, long bytes, boolean ml, boolean synaptikOps,
                    Map<String, Slot> slots, Set<String> boundNames) {}

    static Emission emitRoot(ModelArtifact artifact, String name, Block block, int opset, Set<String> reserved,
                             List<String> inputs, List<String> outputs, Set<String> inheritedState, Set<String> inheritedInputs) {
        var graph = GraphProto.newBuilder().setName(name);
        block.description().ifPresent(description -> OnnxGraphAnnotations.describeRegion(graph, description));
        var writer = new OnnxStructuredExport(artifact.state(), graph, opset, reserved);
        reserved.addAll(inputs);
        reserved.addAll(outputs);
        var defaults = new HashMap<Integer, Port>();
        var bindings = new HashMap<String, String>();
        var privatePorts = new HashMap<String, Port>();
        var boundNames = new HashSet<String>();
        var slots = new LinkedHashMap<String, Slot>();
        for (var step : block.steps()) {
            if (step instanceof Builtin input && bound(input)) {
                var port = input.outputs().getFirst();
                reserved.add(port.name());
                boundNames.add(port.name());
                bindings.put(input.inputs().getFirst(), port.name());
                if (input.kind() == Kind.DEFAULT_INPUT) defaults.put(input.axis(), port);
                else privatePorts.put(port.name(), port);
            } else if (step instanceof StoredInput input) {
                var port = input.output();
                reserved.add(port.name());
                boundNames.add(port.name());
                if (input.position() >= 0) defaults.put(input.position(), port);
                if (inheritedState.contains(port.name())) continue;
                slots.put(input.stateName(), new Slot(port.name(), input.storageType()));
                var value = artifact.storedValues().get(input.stateName());
                switch (value) {
                    case StoredValue.Text text -> writer.addInline(graph, OnnxStoredValueExport.text(port.name(), text));
                    case StoredValue.Sparse sparse -> {
                        require(++writer.initializerCount <= Onnx.MAX_NODES, "Too many ONNX constants after conversion");
                        OnnxStoredValueExport.sparse(graph, port.name(), sparse, writer::weight);
                        if (input.position() < 0 && !outputs.contains(port.name()))
                            graph.addValueInfo(OnnxValueTypes.port(port.name(), port.type()));
                    }
                }
            }
        }
        for (var step : block.steps()) if (step instanceof ValueConstant literal) {
            String saved = bindings.get(literal.output().name());
            var type = literal.output().type();
            if (saved == null || inheritedState.contains(saved)) continue;
            if (type instanceof ValueType.Tensor || type instanceof ValueType.Complex)
                slots.put(literal.stateNames().getFirst(), new Slot(saved, type));
            var port = privatePorts.get(saved);
            if (port != null && type instanceof ValueType.SparseTensor && !outputs.contains(saved))
                graph.addValueInfo(OnnxValueTypes.port(saved, port.type()));
        }
        writer.emit(block, graph, Map.of(), Map.of(), inputs, outputs, bindings, inheritedState);
        if (!defaults.isEmpty()) {
            var ports = new ValueInfoProto[graph.getInputCount() + defaults.size()];
            defaults.forEach((index, port) -> ports[index] = OnnxValueTypes.port(port.name(), port.type()));
            for (int i = 0, required = 0; i < ports.length; i++) {
                if (ports[i] == null) ports[i] = graph.getInput(required++);
            }
            graph.clearInput();
            for (var port : ports) if (!inheritedInputs.contains(port.getName())) graph.addInput(port);
        } else if (!inheritedInputs.isEmpty()) {
            var ports = graph.getInputList().stream().filter(port -> !inheritedInputs.contains(port.getName())).toList();
            graph.clearInput().addAllInput(ports);
        }
        graph.addAllInitializer(writer.rootLiterals);
        return new Emission(graph, List.copyOf(writer.weights), writer.weightBytes, writer.ml, writer.synaptikOps, slots, boundNames);
    }

    static boolean bound(Builtin builtin) {
        return builtin.kind() == Kind.DEFAULT_INPUT || builtin.kind() == Kind.STATE_VALUE;
    }

    static int minimumOpset(Block block) {
        return minimumOpset(block, Map.of());
    }

    private static int minimumOpset(Block block, Map<String, ValueType> outer) {
        var types = new HashMap<>(outer);
        int version = 18;
        for (var port : block.inputs()) {
            types.put(port.name(), port.type());
            version = Math.max(version, minimumOpset(port.type()));
        }
        for (var port : block.outputs()) version = Math.max(version, minimumOpset(port.type()));
        for (var declared : block.steps()) {
            var step = declared instanceof Annotated annotation ? annotation.operation() : declared;
            for (var port : step.outputs()) version = Math.max(version, minimumOpset(port.type()));
            int required = switch (step) {
                case Kernel kernel -> OnnxExport.minimumOpset(declared instanceof Annotated annotated
                        ? annotated.descriptions().exportGraph().orElse(kernel.graph().graph().graph())
                        : kernel.graph().graph().graph());
                case If branch -> Math.max(minimumOpset(branch.whenTrue(), types), minimumOpset(branch.whenFalse(), types));
                case Loop loop -> minimumOpset(loop.body(), types);
                case Scan scan -> minimumOpset(scan.body(), types);
                case SequenceMap map -> minimumOpset(map.body(), types);
                case Builtin op when op.kind() == Kind.OPTIONAL_HAS_ELEMENT || op.kind() == Kind.OPTIONAL_GET_ELEMENT -> {
                    var type = op.inputs().isEmpty() ? null : types.get(op.inputs().getFirst());
                    if (type instanceof ValueType.OptionalValue optional) type = optional.element();
                    yield type == null || historicalOptionalMember(type) ? 18 : 28;
                }
                case Builtin op when op.kind() == Kind.SPLIT_TO_SEQUENCE
                        && ((ValueType.Sequence) op.outputs().getFirst().type()).element() instanceof ValueType.Tensor tensor
                        && OnnxValueTypes.dtype(tensor) == OnnxTensor.BFLOAT16.number -> 24;
                case Builtin ignored -> 18;
                case ValueConstant ignored -> 18;
                case StoredInput input -> minimumOpset(input.storageType());
                case ValueOperation op -> minimumOpset(op, types);
                case Annotated ignored -> throw new AssertionError("Nested instruction annotations");
            };
            version = Math.max(version, required);
            for (var port : step.outputs()) types.put(port.name(), port.type());
        }
        return version;
    }

    private static int minimumOpset(ValueType type) {
        return switch (type) {
            case ValueType.Tensor tensor -> {
                var descriptor = tensor.descriptor();
                if (descriptor.encodedDataType().isPresent()) yield OnnxNumericFormats.castOpset(descriptor.encodedDataType().orElseThrow());
                var narrow = descriptor.narrowInteger().orElse(null);
                yield narrow == null || narrow.bitWidth() > 4 ? 18 : narrow.bitWidth() == 2 ? 25 : 21;
            }
            case ValueType.Sequence seq -> tensorValue(seq.element()) && !historicalTensorValue(seq.element()) ? 28 : minimumOpset(seq.element());
            case ValueType.OptionalValue optional -> historicalOptionalMember(optional.element()) ? 18 : 28;
            case ValueType.Associative map -> minimumOpset(map.element());
            case ValueType.Sparse sparse -> minimumOpset(new ValueType.Tensor(sparse.descriptor()));
            case ValueType.SparseSpecial sparse -> minimumOpset(sparse.tensor());
            case ValueType.Text ignored -> 18;
            case ValueType.Complex ignored -> 18;
        };
    }

    private static boolean tensorValue(ValueType type) {
        return type instanceof ValueType.Tensor || type instanceof ValueType.Text || type instanceof ValueType.Complex;
    }

    private static boolean historicalTensorValue(ValueType type) {
        return tensorValue(type) && OnnxValueTypes.dtype(type) <= OnnxValueTypes.COMPLEX128;
    }

    private static ValueType optionalMemberTensor(ValueType member) {
        return member instanceof ValueType.Sequence sequence ? sequence.element() : member;
    }

    private static boolean historicalOptionalMember(ValueType member) {
        return historicalTensorValue(optionalMemberTensor(member));
    }

    private static boolean packedSix(ValueType type) {
        return type instanceof ValueType.Tensor tensor
                && OnnxNumericFormats.packedSix(tensor.descriptor().encodedDataType().orElse(null));
    }

    private static boolean historicalSequence(ValueType type) {
        return type instanceof ValueType.Sequence sequence && historicalTensorValue(sequence.element());
    }

    private static boolean typedControlValue(ValueType type) {
        if (type instanceof ValueType.OptionalValue optional && optional.element() instanceof ValueType.Sequence sequence) {
            var element = sequence.element();
            return tensorValue(element) && OnnxValueTypes.dtype(element) <= OnnxTensor.BFLOAT16.number;
        }
        if (type instanceof ValueType.OptionalValue optional) type = optional.element();
        else if (type instanceof ValueType.Sequence sequence) type = sequence.element();
        return tensorValue(type) && !packedSix(type);
    }

    private NodeProto.Builder identity(String source, String target, ValueType type) {
        if (type instanceof ValueType.Tensor tensor)
            return OnnxExport.alias(source, target, tensor.descriptor());
        if (type instanceof ValueType.Sequence sequence && !historicalSequence(type)
                && opset >= 28 && tensorValue(sequence.element()))
            return NodeProto.newBuilder().setOpType("OptionalGetElement").addInput(source).addOutput(target);
        if (tensorValue(type) || historicalSequence(type)
                || type instanceof ValueType.OptionalValue optional && historicalOptionalMember(optional.element()))
            return NodeProto.newBuilder().setOpType("Identity").addInput(source).addOutput(target);
        return NodeProto.newBuilder().setDomain(OnnxMapAdjointOps.DOMAIN).setOpType("ValueIdentity")
                .addInput(source).addOutput(target);
    }

    private void emit(Block block, GraphProto.Builder graph, Map<String, String> outer, Map<String, ValueType> outerTypes,
                      List<String> inputs, List<String> outputs, Map<String, String> boundNames, Set<String> captures) {
        emit(block, graph, outer, outerTypes, inputs, outputs, boundNames, captures, false);
    }

    private void emit(Block block, GraphProto.Builder graph, Map<String, String> outer, Map<String, ValueType> outerTypes,
                      List<String> inputs, List<String> outputs, Map<String, String> boundNames, Set<String> captures,
                      boolean inline) {
        var names = new HashMap<>(outer);
        var types = new HashMap<>(outerTypes);
        var local = new HashSet<String>();
        var destinations = new HashMap<String, String>();
        if (outputs != null) for (int i = 0; i < outputs.size(); i++)
            destinations.putIfAbsent(block.outputs().get(i).name(), outputs.get(i));
        for (int index = 0; index < block.inputs().size(); index++) {
            var port = block.inputs().get(index);
            var name = inputs == null ? fresh() : inputs.get(index);
            names.put(port.name(), name);
            types.put(port.name(), port.type());
            local.add(name);
            if (!inline) graph.addInput(OnnxValueTypes.port(name, port.type()));
        }
        for (var declared : block.steps()) {
            var annotation = declared instanceof Annotated a ? a : null;
            var step = annotation == null ? declared : annotation.operation();
            for (var port : step.outputs()) types.put(port.name(), port.type());
            if (step instanceof Builtin input && bound(input)) {
                var name = input.outputs().getFirst().name();
                names.put(name, name);
                local.add(name);
                continue;
            }
            if (step instanceof StoredInput input) {
                var name = input.output().name();
                names.put(name, name);
                local.add(name);
                continue;
            }
            if (step instanceof ValueConstant literal) {
                String defaultName = boundNames.get(literal.output().name());
                if (defaultName != null) {
                    if (!captures.contains(defaultName)) emitConstant(graph, literal, defaultName, true);
                    continue;
                }
            }
            var written = step.outputs().stream().map(port -> {
                var target = destinations.get(port.name());
                return target == null || local.contains(target) ? fresh() : target;
            }).toList();
            int first = graph.getNodeCount();
            switch (step) {
                case Kernel kernel -> emitKernel(graph, kernel, names, written, annotation);
                case Builtin builtin -> emitBuiltin(graph, builtin, names, types, written);
                case ValueConstant literal -> {
                    if (annotation == null) emitConstant(graph, literal, written.getFirst(), false);
                    else emitAnnotatedConstant(graph, literal, written.getFirst());
                }
                case StoredInput ignored -> throw new AssertionError("Stored input already handled");
                case ValueOperation op -> emitOperation(graph, op, names, types, written);
                case If branch -> {
                    for (var port : branch.outputs()) require(typedControlValue(port.type()),
                            graph.getName() + "/If output " + port.name() + " has no legal standard type: " + port.type());
                    add(graph, NodeProto.newBuilder().setOpType("If").addInput(names.get(branch.condition()))
                            .addAllOutput(written).addAttribute(region("then_branch", branch.whenTrue(), names, types))
                            .addAttribute(region("else_branch", branch.whenFalse(), names, types)));
                }
                case Loop loop -> {
                    for (int i = 0; i < loop.outputs().size(); i++) {
                        var port = loop.outputs().get(i);
                        validateStandardType(typedControlValue(port.type())
                                && (i < loop.initial().size() || !(port.type() instanceof ValueType.Sequence)), graph, "Loop output", port);
                    }
                    var node = NodeProto.newBuilder().setOpType("Loop").addInput(name(names, loop.tripCount()))
                            .addInput(name(names, loop.condition())).addAllOutput(written)
                            .addAttribute(region("body", loop.body(), names, types));
                    for (var initial : loop.initial()) node.addInput(names.get(initial));
                    add(graph, node);
                }
                case Scan scan -> emitScan(graph, scan, names, types, written);
                case SequenceMap map -> {
                    for (var port : map.body().inputs()) require(historicalTensorValue(port.type()),
                            graph.getName() + "/SequenceMap@17 body input " + port.name() + " has no legal standard type: " + port.type());
                    for (var port : map.body().outputs()) require(historicalTensorValue(port.type()),
                            graph.getName() + "/SequenceMap@17 body output " + port.name() + " has no legal standard type: " + port.type());
                    add(graph, NodeProto.newBuilder().setOpType("SequenceMap")
                            .addAllInput(map.inputs().stream().map(names::get).toList()).addAllOutput(written)
                            .addAttribute(region("body", map.body(), names, types)));
                }
                case Annotated ignored -> throw new AssertionError("Nested instruction annotations");
            }
            if (annotation != null && !(step instanceof Kernel)) {
                require(graph.getNodeCount() > first, "Annotated structured instruction has no ONNX node");
                var operands = annotation.ports().stream().map(port -> {
                    for (int i = 0; i < step.outputs().size(); i++)
                        if (step.outputs().get(i).name().equals(port)) return written.get(i);
                    return names.get(port);
                }).toArray(String[]::new);
                int last = graph.getNodeCount() - 1;
                OnnxGraphAnnotations.write(graph, first, last, annotation.descriptions().nodes().get(0), operands,
                        port -> identity(operands[port], fresh(), types.get(annotation.ports().get(port))));
                nodes += graph.getNodeCount() - last - 1;
                require(nodes <= Onnx.MAX_NODES, "ONNX graph exceeds the 10,000-node limit after conversion");
            }
            for (int i = 0; i < written.size(); i++) {
                names.put(step.outputs().get(i).name(), written.get(i));
                local.add(written.get(i));
            }
        }
        OnnxGraphAnnotations.writeQuantization(graph, block.quantization(), tensor -> {
            var mapped = names.get(tensor);
            require(mapped != null, "Unbound ONNX quantization tensor " + tensor);
            return mapped;
        });
        for (int index = 0; index < block.outputs().size(); index++) {
            var port = block.outputs().get(index);
            var name = names.get(port.name());
            var target = outputs == null ? (local.contains(name) ? name : fresh()) : outputs.get(index);
            if (!target.equals(name)) add(graph, identity(name, target, port.type()));
            if (!inline) graph.addOutput(OnnxValueTypes.port(target, port.type()));
        }
    }

    private static String name(Map<String, String> names, Optional<String> value) {
        return value.map(names::get).orElse("");
    }

    private AttributeProto region(String attribute, Block block, Map<String, String> outer, Map<String, ValueType> types) {
        var graph = GraphProto.newBuilder().setName(fresh());
        block.description().ifPresent(description -> OnnxGraphAnnotations.describeRegion(graph, description));
        emit(block, graph, outer, types, null, null, Map.of(), Set.of());
        return AttributeProto.newBuilder().setName(attribute).setType(AttributeType.GRAPH).setG(graph).build();
    }

    private void emitScan(GraphProto.Builder graph, Scan scan, Map<String, String> names, Map<String, ValueType> types,
                          List<String> outputs) {
        if (scan.batched()) {
            var operands = new LinkedHashSet<>(scan.inputs());
            scan.lengths().ifPresent(operands::add);
            var lowered = StructuredOps.lowerBatchedScan(scan, operands.stream().map(name -> new Port(name, types.get(name))).toList(),
                    this::fresh);
            emit(lowered, graph, names, types, operands.stream().map(names::get).toList(), outputs, Map.of(), Set.of(), true);
            return;
        }
        for (var port : scan.outputs()) validateStandardType(!(port.type() instanceof ValueType.Sequence),
                graph, "Scan output", port);
        for (var port : scan.body().inputs()) validateStandardType(tensorValue(port.type()) && !packedSix(port.type()),
                graph, "Scan body input", port);
        for (var port : scan.body().outputs()) validateStandardType(tensorValue(port.type()) && !packedSix(port.type()),
                graph, "Scan body output", port);
        var inputs = scan.inputs().stream().map(names::get).toList();
        var inner = region("body", scan.body(), names, types).getG();
        add(graph, OnnxNativeScan.modern(inputs, outputs, inner, scan.inputAxes().size(), scan.inputAxes(), scan.reverseInputs(),
                scan.outputAxes(), scan.reverseOutputs()));
    }

    private static int minimumOpset(ValueOperation step, Map<String, ValueType> types) {
        return switch (step.kind()) {
            case TEXT_CONCAT, TEXT_SPLIT, TEXT_REGEX_FULL_MATCH, TEXT_EQUAL, TEXT_NORMALIZER,
                 ML_ZIP_MAP, ML_DICT_VECTORIZER, ML_CAST_MAP, ML_CATEGORY_MAPPER, ML_LABEL_ENCODER, ML_TEXT_ONE_HOT_ENCODER ->
                    OnnxTextAndMaps.minimumOpset(step);
            case VALUE_SLICE, VALUE_GATHER_ELEMENTS, VALUE_GATHER_ND, VALUE_TILE, VALUE_COMPRESS, VALUE_REVERSE_SEQUENCE,
                 VALUE_DEPTH_TO_SPACE, VALUE_SPACE_TO_DEPTH -> OnnxNativeIndexing.minimumOpset(step);
            case VALUE_CAST, VALUE_CAST_LIKE, VALUE_BITCAST, ML_TEXT_FEATURE_EXTRACTOR, TEXT_TF_IDF ->
                    OnnxNativeConversions.minimumOpset(step, types.get(step.inputs().getFirst()));
            case VALUE_SPLIT, VALUE_PAD, VALUE_SCATTER_ELEMENTS, VALUE_SCATTER_ND, VALUE_TRILU, VALUE_ONE_HOT ->
                    OnnxNativeUpdates.minimumOpset(step);
            case VALUE_UNIQUE -> 11;
            case VALUE_RESIZE -> OnnxNativeResize.minimumOpset(step);
            case VALUE_GRID_SAMPLE -> 22;
            case MAP_PACK, MAP_PROJECTION_INDICES, MAP_UNPACK_GRADIENT,
                 SEQUENCE_PACK, SEQUENCE_ADDRESSES, SEQUENCE_UNPACK_GRADIENT, SEQUENCE_LAYOUT -> 1;
            case IMAGE_DECODE -> 20;
            default -> OnnxComplexOps.minimumOpset(step);
        };
    }

    private void emitOperation(GraphProto.Builder graph, ValueOperation step, Map<String, String> names,
                               Map<String, ValueType> types, List<String> output) {
        var input = step.inputs().stream().map(names::get).toList();
        if ((step.kind() == ValueKind.SEQUENCE_PACK || step.kind() == ValueKind.SEQUENCE_LAYOUT)
                && types.get(step.inputs().getFirst()) instanceof ValueType.Sequence sequence
                && sequence.element() instanceof ValueType.Sequence)
            throw new IllegalArgumentException("ONNX sequence layout cannot represent a sequence of sequences: " + step.inputs().getFirst());
        if (!input.isEmpty() && types.get(step.inputs().getFirst()) instanceof ValueType.Sequence sequence
                && historicalSequence(sequence)) {
            var fragment = switch (step.kind()) {
                case SEQUENCE_LAYOUT -> CollectionAdjoints.sequenceLayoutRegion(sequence);
                case SEQUENCE_PACK -> CollectionAdjoints.packSequenceRegion(sequence);
                case SEQUENCE_ADDRESSES -> CollectionAdjoints.sequenceAddressesRegion(sequence);
                case SEQUENCE_UNPACK_GRADIENT -> {
                    var dense = (ValueType.Tensor) types.get(step.inputs().get(1));
                    var member = ((ValueType.Sequence) step.outputs().getFirst().type()).element();
                    yield CollectionAdjoints.unpackSequenceRegion(sequence, dense, OnnxValueTypes.shape(member));
                }
                default -> null;
            };
            if (fragment != null) {
                emit(fragment, graph, Map.of(), Map.of(), input, output, Map.of(), Set.of(), true);
                return;
            }
        }
        if (step.kind() == ValueKind.VALUE_RESIZE) {
            if (OnnxNativeResize.requiresLegacyDecomposition(step)) {
                var ports = step.inputs().stream().map(name -> new Port(fresh(), types.get(name))).toList();
                var fragment = ValueImageOps.legacyNearestResizeRegion(step, ports, this::fresh);
                emit(fragment, graph, Map.of(), Map.of(), input, output, Map.of(), Set.of(), true);
            } else add(graph, OnnxNativeResize.write(step, input, output));
            return;
        }
        if (step.kind() == ValueKind.VALUE_DEPTH_TO_SPACE || step.kind() == ValueKind.VALUE_SPACE_TO_DEPTH) {
            OnnxNativeIndexing.emitPacking(step, input.getFirst(), output, this::fresh, init -> addInline(graph, init), node -> add(graph, node));
            return;
        }
        var node = switch (step.kind()) {
            case TEXT_CONCAT, TEXT_SPLIT, TEXT_REGEX_FULL_MATCH, TEXT_EQUAL, TEXT_NORMALIZER,
                 ML_ZIP_MAP, ML_DICT_VECTORIZER, ML_CAST_MAP, ML_CATEGORY_MAPPER, ML_LABEL_ENCODER, ML_TEXT_ONE_HOT_ENCODER ->
                    OnnxTextAndMaps.write(step, input, output, this::fresh, prefix -> add(graph, prefix));
            case VALUE_SLICE, VALUE_GATHER_ELEMENTS, VALUE_GATHER_ND, VALUE_TILE, VALUE_COMPRESS, VALUE_REVERSE_SEQUENCE ->
                    OnnxNativeIndexing.write(step, input, output, this::fresh, init -> addInline(graph, init));
            case VALUE_CAST, VALUE_CAST_LIKE, VALUE_BITCAST, ML_TEXT_FEATURE_EXTRACTOR, TEXT_TF_IDF ->
                    OnnxNativeConversions.write(step, types.get(step.inputs().getFirst()), input, output);
            case VALUE_SPLIT, VALUE_PAD, VALUE_SCATTER_ELEMENTS, VALUE_SCATTER_ND, VALUE_TRILU, VALUE_ONE_HOT ->
                    OnnxNativeUpdates.write(step, input, output, this::fresh, init -> addInline(graph, init));
            case VALUE_UNIQUE -> OnnxNativeUnique.write(step, input, output);
            case VALUE_GRID_SAMPLE -> OnnxNativeGridSample.write(step, input, output);
            case MAP_PACK, MAP_PROJECTION_INDICES, MAP_UNPACK_GRADIENT -> OnnxMapAdjointOps.write(step, input, output);
            case SEQUENCE_PACK, SEQUENCE_ADDRESSES, SEQUENCE_UNPACK_GRADIENT, SEQUENCE_LAYOUT ->
                    OnnxSequenceAdjointOps.write(step, input, output);
            case IMAGE_DECODE -> NodeProto.newBuilder().setOpType("ImageDecoder").addAllInput(input).addAllOutput(output)
                    .addAttribute(AttributeProto.newBuilder().setName("pixel_format").setType(AttributeType.STRING)
                            .setS(com.google.protobuf.ByteString.copyFromUtf8(step.text().getFirst())));
            default -> OnnxComplexOps.write(step, input, output, this::fresh, init -> addInline(graph, init));
        };
        add(graph, node);
    }

    private void emitAnnotatedConstant(GraphProto.Builder graph, ValueConstant literal, String name) {
        var attr = AttributeProto.newBuilder();
        if (literal.output().type() instanceof ValueType.SparseTensor) {
            attr.setName("sparse_value").setType(AttributeType.SPARSE_TENSOR)
                    .setSparseTensor(OnnxValueLiterals.exportSparse(literal, state, "", true));
            graph.addValueInfo(OnnxValueTypes.port(name, literal.output().type()));
        } else attr.setName("value").setType(AttributeType.TENSOR)
                .setT(OnnxValueLiterals.exportTensor(literal, state, "", true));
        add(graph, NodeProto.newBuilder().setOpType("Constant").addOutput(name).addAttribute(attr));
    }

    private void emitConstant(GraphProto.Builder graph, ValueConstant literal, String name, boolean defaultInput) {
        var type = literal.output().type();
        require(++initializerCount <= Onnx.MAX_NODES, "Too many ONNX constants after conversion");
        switch (type) {
            case ValueType.Tensor tensor -> {
                require(defaultInput, "Dense structured literals must initialize a public input");
                var descriptor = tensor.descriptor();
                var format = OnnxTensor.of(descriptor);
                var initializer = TensorProto.newBuilder().setName(name).setDataType(format.number);
                for (long extent : descriptor.shape().toLongArray()) initializer.addDims(extent);
                root.addInitializer(initializer);
                weight(new OnnxExport.Initializer(format, state.data(literal.stateNames().getFirst())));
            }
            case ValueType.SparseTensor ignored -> {
                if (graph == root) {
                    int index = root.getSparseInitializerCount();
                    root.addSparseInitializer(OnnxValueLiterals.exportSparse(literal, state, name, false));
                    var indices = literal.stateNames().getFirst();
                    if (literal.stateNames().size() == 2) {
                        var values = literal.stateNames().get(1);
                        weight(new OnnxExport.Initializer(OnnxTensor.of(state.schema().entry(values).descriptor()), state.data(values), index, false));
                    }
                    weight(new OnnxExport.Initializer(OnnxTensor.INT64, state.data(indices), index, true));
                } else graph.addSparseInitializer(OnnxValueLiterals.exportSparse(literal, state, name, true));
                if (!defaultInput) graph.addValueInfo(OnnxValueTypes.port(name, type));
            }
            case ValueType.Complex complex -> {
                var data = literal.stateNames().getFirst();
                var initializer = graph == root ? name : fresh();
                root.addInitializer(OnnxValueLiterals.exportTensor(literal, state, initializer, false));
                weight(new OnnxExport.Initializer(OnnxTensor.of(OnnxValueLiterals.complexStorage(complex)), state.data(data)));
                if (graph != root) add(graph, NodeProto.newBuilder().setOpType("Identity").addInput(initializer).addOutput(name));
            }
            case ValueType.Text ignored -> {
                if (defaultInput) rootLiterals.add(OnnxValueLiterals.exportTensor(literal, state, name, true).build());
                else add(graph, NodeProto.newBuilder().setOpType("Constant").addOutput(name)
                        .addAttribute(AttributeProto.newBuilder().setName("value").setType(AttributeType.TENSOR)
                                .setT(OnnxValueLiterals.exportTensor(literal, state, "", true))));
            }
            default -> throw new IllegalArgumentException("Unsupported ONNX constant type " + type);
        }
    }

    private void addInline(GraphProto.Builder graph, TensorProto initializer) {
        require(++initializerCount <= Onnx.MAX_NODES, "Too many ONNX constants after conversion");
        if (graph == root) rootLiterals.add(initializer);
        else graph.addInitializer(initializer);
    }

    private void weight(OnnxExport.Initializer weight) {
        weights.add(weight);
        weightBytes = Math.addExact(weightBytes, weight.wireLength());
        require(weightBytes <= Onnx.MAX_TOTAL_WEIGHT_BYTES, "ONNX external weights exceed the byte limit");
    }

    private void emitBuiltin(GraphProto.Builder graph, Builtin step, Map<String, String> names, Map<String, ValueType> types,
                             List<String> written) {
        var output = step.outputs().getFirst();
        if (step.kind() == Kind.IDENTITY) {
            add(graph, identity(names.get(step.inputs().getFirst()), written.getFirst(), output.type()));
            return;
        }
        var node = NodeProto.newBuilder().addAllInput(step.inputs().stream().map(names::get).toList()).addAllOutput(written);
        var op = switch (step.kind()) {
            case DEFAULT_INPUT, STATE_VALUE -> throw new AssertionError("Root storage already handled");
            case IDENTITY -> throw new AssertionError("Identity emitted using its logical type");
            case SEQUENCE_EMPTY -> {
                var type = (ValueType.Sequence) step.outputs().getFirst().type();
                if (historicalSequence(type)) node.addAttribute(integer("dtype", OnnxValueTypes.dtype(type.element())));
                else node.setDomain(OnnxMapAdjointOps.DOMAIN)
                        .addAttribute(AttributeProto.newBuilder().setName("type").setType(AttributeType.TYPE_PROTO)
                                .setTp(OnnxValueTypes.write(type.element())));
                yield "SequenceEmpty";
            }
            case SEQUENCE_CONSTRUCT, SEQUENCE_INSERT, SEQUENCE_ERASE -> {
                var kind = switch (step.kind()) {
                    case SEQUENCE_CONSTRUCT -> "SequenceConstruct";
                    case SEQUENCE_INSERT -> "SequenceInsert";
                    default -> "SequenceErase";
                };
                if (!historicalSequence(output.type())) node.setDomain(OnnxMapAdjointOps.DOMAIN);
                yield kind;
            }
            case SEQUENCE_AT -> {
                // Only tensor sequences belong to the standard ONNX SequenceAt schema.
                if (!historicalTensorValue(output.type())) node.setDomain(OnnxMapAdjointOps.DOMAIN);
                yield "SequenceAt";
            }
            case SEQUENCE_LENGTH -> {
                if (!historicalSequence(types.get(step.inputs().getFirst()))) node.setDomain(OnnxMapAdjointOps.DOMAIN);
                yield "SequenceLength";
            }
            case OPTIONAL -> {
                var port = step.outputs().getFirst();
                var member = ((ValueType.OptionalValue) port.type()).element();
                if (!tensorValue(optionalMemberTensor(member))) node.setDomain(OnnxMapAdjointOps.DOMAIN);
                if (step.inputs().isEmpty()) {
                    node.addAttribute(AttributeProto.newBuilder().setName("type").setType(AttributeType.TYPE_PROTO)
                            .setTp(OnnxValueTypes.write(member)));
                }
                yield "Optional";
            }
            case OPTIONAL_HAS_ELEMENT, OPTIONAL_GET_ELEMENT -> {
                String kind = step.kind() == Kind.OPTIONAL_HAS_ELEMENT ? "OptionalHasElement" : "OptionalGetElement";
                if (!step.inputs().isEmpty()) {
                    var input = types.get(step.inputs().getFirst());
                    var element = input instanceof ValueType.OptionalValue optional ? optional.element() : input;
                    if (!tensorValue(optionalMemberTensor(element))) node.setDomain(OnnxMapAdjointOps.DOMAIN);
                }
                yield kind;
            }
            case CONCAT_FROM_SEQUENCE -> {
                requireSequenceInput(graph, "ConcatFromSequence@11", step, types);
                node.addAttribute(integer("axis", step.axis())).addAttribute(integer("new_axis", step.flag() ? 1 : 0));
                yield "ConcatFromSequence";
            }
            case SPLIT_TO_SEQUENCE -> {
                var type = ((ValueType.Sequence) output.type()).element();
                validateStandardType(historicalTensorValue(type)
                                || opset >= 24 && tensorValue(type) && OnnxValueTypes.dtype(type) == OnnxTensor.BFLOAT16.number,
                        graph, opset >= 24 ? "SplitToSequence@24" : "SplitToSequence@11", output);
                node.addAttribute(integer("axis", step.axis())).addAttribute(integer("keepdims", step.flag() ? 1 : 0));
                yield "SplitToSequence";
            }
        };
        add(graph, node.setOpType(op));
    }

    private static void validateStandardType(boolean allowed, GraphProto.Builder graph, String kind, Port port) {
        validateStandardType(allowed, graph, kind, port.name(), port.type());
    }

    private static void validateStandardType(boolean allowed, GraphProto.Builder graph, String kind, String name, ValueType type) {
        if (!allowed) throw new IllegalArgumentException(graph.getName() + "/" + kind
                + " port " + name + " has no legal standard type: " + type);
    }

    private static void requireSequenceInput(GraphProto.Builder graph, String kind, Builtin step, Map<String, ValueType> types) {
        String name = step.inputs().getFirst();
        var type = types.get(name);
        validateStandardType(historicalSequence(type), graph, kind, name, type);
    }

    private void emitKernel(GraphProto.Builder graph, Kernel step, Map<String, String> names, List<String> written,
                            Annotated annotation) {
        require(!step.outputs().isEmpty() || step.graph().forwardOutputCount() != 0,
                "ONNX cannot preserve a state-only private RNG transition: " + graph.getName());
        var program = new ModelProgram(step.graph(), Optional.empty(), step.dimensions());
        if (annotation != null) program = program.withAnnotations(annotation.descriptions());
        var emitted = OnnxExport.prepareKernel(program, local -> state.data(step.stateNames().get(local)), opset);
        require(emitted.metadata().getOpsetImport(0).getVersion() == opset, "Tensor kernel requires a newer ONNX opset");
        var source = emitted.metadata().getGraph();
        var replacements = new HashMap<String, String>();
        for (int i = 0; i < step.inputs().size(); i++) replacements.put(source.getInput(i).getName(), names.get(step.inputs().get(i)));
        // A metadata-only kernel's validation publication is not a lexical output.
        for (int i = 0; i < step.outputs().size(); i++) replacements.put(source.getOutput(i).getName(), written.get(i));
        for (int i = 0; i < source.getInitializerCount(); i++) {
            var initializer = source.getInitializer(i);
            var renamed = initializer.toBuilder().setName(rename(initializer.getName(), replacements)).build();
            require(++initializerCount <= Onnx.MAX_NODES, "Too many ONNX initializers after conversion");
            // Only the leading state initializers have sidecar payloads. Generated shape
            // literals already contain their data and belong to the kernel's scope.
            if (i >= emitted.initializers().size()) {
                if (graph == root) rootLiterals.add(renamed);
                else graph.addInitializer(renamed);
                continue;
            }
            root.addInitializer(renamed);
            weight(emitted.initializers().get(i));
        }
        for (var node : source.getNodeList()) add(graph, rewrite(node, replacements));
        for (var info : source.getValueInfoList()) graph.addValueInfo(rewrite(info, replacements));
    }

    private NodeProto.Builder rewrite(NodeProto node, Map<String, String> names) {
        var result = node.toBuilder();
        for (int i = 0; i < node.getInputCount(); i++) result.setInput(i, rename(node.getInput(i), names));
        for (int i = 0; i < node.getOutputCount(); i++) result.setOutput(i, rename(node.getOutput(i), names));
        for (int i = 0; i < node.getDeviceConfigurationsCount(); i++) {
            var placement = result.getDeviceConfigurationsBuilder(i);
            for (int j = 0; j < placement.getShardingSpecCount(); j++) {
                var shard = placement.getShardingSpecBuilder(j);
                shard.setTensorName(rename(shard.getTensorName(), names));
            }
        }
        for (int i = 0; i < node.getAttributeCount(); i++) {
            var source = node.getAttribute(i);
            if (source.hasG()) result.setAttribute(i, source.toBuilder().setG(rewrite(source.getG(), names)));
            if (source.getGraphsCount() > 0) result.setAttribute(i, source.toBuilder().clearGraphs()
                    .addAllGraphs(source.getGraphsList().stream().map(g -> rewrite(g, names)).toList()));
        }
        return result;
    }

    private GraphProto rewrite(GraphProto source, Map<String, String> captures) {
        var names = new HashMap<>(captures);
        for (var input : source.getInputList()) names.put(input.getName(), fresh());
        for (var init : source.getInitializerList()) names.put(init.getName(), fresh());
        for (var node : source.getNodeList()) for (var raw : node.getOutputList()) if (!raw.isEmpty()) names.put(raw, fresh());
        var result = source.toBuilder().clearInput().clearOutput().clearValueInfo().clearInitializer().clearNode();
        for (var info : source.getInputList()) result.addInput(rewrite(info, names));
        for (var info : source.getOutputList()) result.addOutput(rewrite(info, names));
        for (var info : source.getValueInfoList()) result.addValueInfo(rewrite(info, names));
        for (var init : source.getInitializerList()) result.addInitializer(init.toBuilder().setName(rename(init.getName(), names)));
        for (var node : source.getNodeList()) add(result, rewrite(node, names));
        return result.build();
    }

    private ValueInfoProto rewrite(ValueInfoProto info, Map<String, String> names) {
        return info.toBuilder().setName(rename(info.getName(), names)).build();
    }

    private String rename(String name, Map<String, String> names) {
        return name.isEmpty() ? name : names.computeIfAbsent(name, ignored -> fresh());
    }

    private void add(GraphProto.Builder graph, NodeProto.Builder node) {
        require(++nodes <= Onnx.MAX_NODES, "ONNX graph exceeds the 10,000-node limit after conversion");
        if (node.getDomain().equals("ai.onnx.ml")) ml = true;
        if (node.getDomain().equals(OnnxMapAdjointOps.DOMAIN)) synaptikOps = true;
        graph.addNode(node);
    }

    private String fresh() {
        String name;
        do { name = "structured_" + next++; } while (!taken.add(name));
        return name;
    }

    private static AttributeProto integer(String name, int value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.INT).setI(value).build();
    }
}
