package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import com.google.protobuf.CodedOutputStream;
import com.google.protobuf.UnsafeByteOperations;
import io.github.pho001.synaptik.artifact.GraphAnnotations;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelMetadata;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.ModelProgram.InputDefault;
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
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorShapeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TypeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.graph.ir.GraphScanActivity;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.graph.specialization.ExtentEquivalence;
import io.github.pho001.synaptik.graph.specialization.GraphSpecializer;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.tensor.GraphRngState;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.CastValueConversions;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.DataTypePromotion;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.LinearOperation;
import io.github.pho001.synaptik.tensor.operation.NeuralOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.ReductionOperation;
import io.github.pho001.synaptik.tensor.operation.ScatterReduction;
import io.github.pho001.synaptik.tensor.operation.SpatialInference;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.ops.ConvolutionOps;
import io.github.pho001.synaptik.tensor.ops.EncodedOps;
import io.github.pho001.synaptik.tensor.ops.GridSampleOps;
import io.github.pho001.synaptik.tensor.ops.IndexOps;
import io.github.pho001.synaptik.tensor.ops.PoolingOps;
import io.github.pho001.synaptik.tensor.ops.RandomOps;
import io.github.pho001.synaptik.tensor.ops.ReductionOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.ops.ScalarOps;
import io.github.pho001.synaptik.tensor.ops.UnaryOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpression;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.ShapeReduction;
import io.github.pho001.synaptik.tensor.shape.ExpressionDimension;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.ArrayDeque;
import java.util.Arrays;
import java.util.BitSet;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.LinkedHashSet;
import java.util.ArrayList;
import java.util.Map;
import java.util.Set;
import java.util.function.BiFunction;
import java.util.function.Function;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

final class OnnxExport {
    private OnnxExport() {}

    record Initializer(OnnxTensor format, MemorySegment data, int sparse, boolean indices,
                       int training, int slot, boolean algorithm) {
        Initializer(OnnxTensor format, MemorySegment data) { this(format, data, -1, false, -1, -1, false); }
        Initializer(OnnxTensor format, MemorySegment data, int sparse, boolean indices) {
            this(format, data, sparse, indices, -1, -1, false);
        }

        static Initializer initialization(OnnxTensor format, MemorySegment data, int training, int slot) {
            return new Initializer(format, data, -1, false, training, slot, false);
        }

        static Initializer appended(OnnxTensor format, MemorySegment data, int slot) {
            return new Initializer(format, data, -1, false, -1, slot, false);
        }

        Initializer phase(int training, boolean algorithm, int dense) {
            return new Initializer(format, data, sparse, indices, training, sparse >= 0 ? -1 : slot < 0 ? dense : slot, algorithm);
        }

        private GraphProto graph(ModelProto model) {
            if (training < 0) return model.getGraph();
            var info = model.getTrainingInfo(training);
            return algorithm ? info.getAlgorithm() : info.getInitialization();
        }

        private TensorProto.Builder target(ModelProto.Builder model, int dense) {
            GraphProto.Builder graph;
            if (training < 0) graph = model.getGraphBuilder();
            else {
                var info = model.getTrainingInfoBuilder(training);
                graph = algorithm ? info.getAlgorithmBuilder() : info.getInitializationBuilder();
            }
            if (sparse < 0) return graph.getInitializerBuilder(slot < 0 ? dense : slot);
            var pair = graph.getSparseInitializerBuilder(sparse);
            return indices ? pair.getIndicesBuilder() : pair.getValuesBuilder();
        }

        private TensorProto target(ModelProto model, int dense) {
            var graph = graph(model);
            if (sparse < 0) return graph.getInitializer(slot < 0 ? dense : slot);
            var pair = graph.getSparseInitializer(sparse);
            return indices ? pair.getIndices() : pair.getValues();
        }

        boolean rootDense() { return training < 0 && sparse < 0 && slot < 0; }

        int wireLength() { return format.wireBytes(data.byteSize()); }

        ByteString embedded() {
            if (data.byteSize() == 0) return ByteString.EMPTY;
            if (format.needsTranscoding()) return UnsafeByteOperations.unsafeWrap(format.encode(data));
            if (ByteOrder.nativeOrder() == ByteOrder.BIG_ENDIAN && format.width > 1) {
                return UnsafeByteOperations.unsafeWrap(format.swapOrder(data.toArray(ValueLayout.JAVA_BYTE)));
            }
            // Snapshot storage is immutable and the buffer does not expose its backing array.
            return UnsafeByteOperations.unsafeWrap(data.asByteBuffer());
        }
    }

    record Prepared(ModelProto metadata, List<Initializer> initializers, long weightBytes, boolean fitsEmbedded) {
        ModelProto embedded() {
            require(fitsEmbedded, "ONNX file exceeds the 16 MiB limit for embedded data");
            if (initializers.isEmpty()) return metadata;
            var model = metadata.toBuilder();
            int dense = 0;
            for (var weight : initializers) {
                weight.target(model, dense).setRawData(weight.embedded());
                if (weight.rootDense()) dense++;
            }
            return model.build();
        }

        ModelProto external(String location, String checksum) {
            var model = metadata.toBuilder();
            long offset = 0;
            int dense = 0;
            for (var weight : initializers) {
                long length = weight.wireLength();
                var tensor = weight.target(model, dense);
                if (weight.rootDense()) dense++;
                if (length == 0) {
                    tensor.setRawData(ByteString.EMPTY);
                } else {
                    tensor.setDataLocation(TensorProto.DataLocation.EXTERNAL)
                            .addExternalData(externalData("location", location))
                            .addExternalData(externalData("offset", Long.toString(offset)))
                            .addExternalData(externalData("length", Long.toString(length)))
                            .addExternalData(externalData("checksum", checksum));
                    offset += length;
                }
            }
            return model.build();
        }
    }

    private static StringStringEntryProto.Builder externalData(String key, String value) {
        return StringStringEntryProto.newBuilder().setKey(key).setValue(value);
    }

    static boolean fitsEmbedded(ModelProto model, List<Initializer> initializers, long rawBytes) {
        if (rawBytes > Onnx.MAX_BYTES) return false;
        var root = new EmbeddedGrowth(model.getGraph());
        var initialization = new EmbeddedGrowth[model.getTrainingInfoCount()];
        var algorithms = new EmbeddedGrowth[model.getTrainingInfoCount()];
        int dense = 0;
        for (var weight : initializers) {
            int size = weight.target(model, dense).getSerializedSize();
            int length = weight.wireLength();
            int rawField = CodedOutputStream.computeTagSize(TensorProto.RAW_DATA_FIELD_NUMBER)
                    + CodedOutputStream.computeUInt32SizeNoTag(length) + length;
            var growth = root;
            if (weight.training() >= 0) {
                var phases = weight.algorithm() ? algorithms : initialization;
                int at = weight.training();
                if (phases[at] == null) phases[at] = new EmbeddedGrowth(weight.graph(model));
                growth = phases[at];
            }
            growth.add(weight.sparse(), fieldGrowth(size, rawField));
            if (weight.rootDense()) dense++;
        }
        long size = (long) model.getSerializedSize() + root.total();
        for (int i = 0; i < initialization.length; i++) {
            if (initialization[i] == null && algorithms[i] == null) continue;
            size += fieldGrowth(model.getTrainingInfo(i).getSerializedSize(),
                    (initialization[i] == null ? 0 : initialization[i].total())
                    + (algorithms[i] == null ? 0 : algorithms[i].total()));
        }
        return size <= Onnx.MAX_BYTES;
    }

    private static final class EmbeddedGrowth {
        private final GraphProto graph;
        private final int[] sparse;
        private int dense;

        EmbeddedGrowth(GraphProto graph) {
            this.graph = graph;
            sparse = graph.getSparseInitializerCount() == 0 ? null : new int[graph.getSparseInitializerCount()];
        }

        void add(int index, int bytes) {
            if (index < 0) dense += bytes;
            else sparse[index] += bytes;
        }

        int total() {
            int delta = dense;
            if (sparse != null) for (int i = 0; i < sparse.length; i++)
                delta += fieldGrowth(graph.getSparseInitializer(i).getSerializedSize(), sparse[i]);
            return fieldGrowth(graph.getSerializedSize(), delta);
        }
    }

    private static int fieldGrowth(int previous, int extra) {
        return extra + CodedOutputStream.computeUInt32SizeNoTag(previous + extra)
                - CodedOutputStream.computeUInt32SizeNoTag(previous);
    }

    static Prepared prepare(ModelArtifact artifact, Onnx.ExportOptions options) {
        if (options.inferenceOnly()) artifact = artifact.inferenceOnly();
        var program = artifact.program();
        boolean optimizerTraining = program.training().isPresent();
        boolean evaluation = program.evaluation().isPresent();
        if (optimizerTraining || evaluation) {
            String phases = optimizerTraining ? evaluation ? "frozen optimizer training and evaluation"
                    : "frozen optimizer training" : "evaluation";
            throw new IllegalArgumentException("ONNX cannot preserve " + phases
                    + "; explicitly select inference-only export to omit "
                    + (optimizerTraining && evaluation ? "these phases" : "this phase"));
        }

        Prepared export;
        boolean structured = program.structuredInference().isPresent();
        if (program.statefulTraining().isPresent()) {
            export = OnnxTrainingExport.prepare(artifact);
        } else {
            export = structured ? OnnxStructuredExport.prepare(artifact)
                    : prepareTensor(program, artifact.state()::data, 0, false);
        }
        if (structured) {
            var root = export.metadata().getGraph();
            validatePublicRanks(root, "input", root.getInputList());
            validatePublicRanks(root, "output", root.getOutputList());
        }
        validateDomains(export.metadata(), options);
        return export;
    }

    // The ONNX checker requires shape presence on direct tensor ports of the main
    // graph. Region ports and elements of sequences/optionals may stay unranked.
    private static void validatePublicRanks(GraphProto root, String direction, List<ValueInfoProto> ports) {
        for (var port : ports) {
            var type = port.getType();
            int dtype;
            if (type.hasTensorType() && !type.getTensorType().hasShape()) {
                dtype = type.getTensorType().getElemType();
            } else if (type.hasSparseTensorType() && !type.getSparseTensorType().hasShape()) {
                dtype = type.getSparseTensorType().getElemType();
            } else {
                continue;
            }
            throw new IllegalArgumentException("inference/" + root.getName() + "/" + direction + " '" + port.getName()
                    + "' (" + TensorProto.DataType.forNumber(dtype) + ") requires a declared rank");
        }
    }

    private record OperatorKey(String domain, String name, String overload) {}

    private static void validateDomains(ModelProto model, Onnx.ExportOptions options) {
        Set<OperatorKey> functions = model.getFunctionsCount() == 0 ? Set.of() : new HashSet<>();
        for (var function : model.getFunctionsList())
            functions.add(new OperatorKey(domain(function.getDomain()), function.getName(), function.getOverload()));
        var imports = opsets(model.getOpsetImportList());
        validateDomains(model.getGraph().getNodeList(), "inference/" + model.getGraph().getName(), imports, functions, options);
        for (int i = 0; i < model.getTrainingInfoCount(); i++) {
            var training = model.getTrainingInfo(i);
            if (training.hasInitialization())
                validateDomains(training.getInitialization().getNodeList(),
                        "TrainingInfo[" + i + "]/initialization/" + training.getInitialization().getName(),
                        imports, functions, options);
            if (training.hasAlgorithm())
                validateDomains(training.getAlgorithm().getNodeList(),
                        "TrainingInfo[" + i + "]/algorithm/" + training.getAlgorithm().getName(),
                        imports, functions, options);
        }
        for (var function : model.getFunctionsList()) {
            String path = "function/" + function.getDomain() + "::" + function.getName();
            var local = opsets(function.getOpsetImportList());
            validateDomains(function.getNodeList(), path, local, functions, options);
            for (var attribute : function.getAttributeProtoList())
                validateDomains(attribute, path + "/default", local, functions, options);
        }
    }

    private static Map<String, Long> opsets(List<OperatorSetIdProto> declarations) {
        var imports = new HashMap<String, Long>();
        for (var declaration : declarations) imports.put(domain(declaration.getDomain()), declaration.getVersion());
        return imports;
    }

    private static String domain(String name) {
        return name.equals("ai.onnx") ? "" : name;
    }

    private static void validateDomains(List<NodeProto> nodes, String path, Map<String, Long> imports,
                                        Set<OperatorKey> functions, Onnx.ExportOptions options) {
        for (int i = 0; i < nodes.size(); i++) {
            var node = nodes.get(i);
            var domain = domain(node.getDomain());
            Long version = imports.get(domain);
            if (version == null) {
                throw new IllegalArgumentException(path + "/node[" + i + "]: " + domain + "::" + node.getOpType()
                        + ": missing domain opset import");
            }
            if (!domain.isEmpty() && !domain.equals("ai.onnx.ml") && !domain.equals("ai.onnx.preview.training")
                    && (functions.isEmpty() || !functions.contains(new OperatorKey(domain, node.getOpType(), node.getOverload())))) {
                boolean synaptik = domain.equals(OnnxMapAdjointOps.DOMAIN);
                if (!synaptik || !options.allowSynaptikDomain() || version != OnnxMapAdjointOps.VERSION) {
                    String op = node.getOpType();
                    String signature = synaptik && op.equals("SequenceAt") ? " (input 0: seq(map))" : "";
                    String reason = synaptik && !options.allowSynaptikDomain()
                            ? "requires explicit permission to export the Synaptik domain" : "unsupported ONNX export domain or version";
                    throw new IllegalArgumentException(path + "/node[" + i + "]: " + domain + "::" + op
                            + "@" + version + signature + ": " + reason);
                }
            }
            for (var attribute : node.getAttributeList()) {
                if (attribute.hasG() || attribute.getGraphsCount() != 0)
                    validateDomains(attribute, path + "/node[" + i + "]/" + node.getOpType(), imports, functions, options);
            }
        }
    }

    private static void validateDomains(AttributeProto attribute, String path, Map<String, Long> imports,
                                        Set<OperatorKey> functions, Onnx.ExportOptions options) {
        String region = path + "/" + attribute.getName();
        if (attribute.hasG()) validateDomains(attribute.getG().getNodeList(), region, imports, functions, options);
        for (int i = 0; i < attribute.getGraphsCount(); i++)
            validateDomains(attribute.getGraphs(i).getNodeList(), region + "[" + i + "]", imports, functions, options);
    }

    static Prepared prepareKernel(ModelProgram program, Function<String, MemorySegment> state, int opset) {
        return prepareTensor(program, state, opset, true);
    }

    static Prepared prepareWithStateNames(ModelProgram program, Function<String, MemorySegment> payload,
                                          int opset, Map<String, String> stateNames) {
        return prepareTensor(program, payload, opset, false, stateNames);
    }

    private static Prepared prepareTensor(ModelProgram program, Function<String, MemorySegment> payload,
                                          int targetOpset, boolean kernel) {
        return prepareTensor(program, payload, targetOpset, kernel, null);
    }

    private static Prepared prepareTensor(ModelProgram program, Function<String, MemorySegment> payload,
                                          int targetOpset, boolean kernel, Map<String, String> stateNames) {
        var inference = program.inference();
        var captured = inference.graph();
        var placement = program.annotations().orElse(null);
        if (placement != null && placement.exportGraph().isPresent())
            captured = new CapturedGraph(
                    placement.exportGraph().orElseThrow(), captured.forwardOutputs(), captured.gradients());
        require(captured.gradients().isEmpty() && inference.forwardOutputCount() > 0,
                "Expected an inference graph with public outputs");
        require(inference.forwardOutputCount() <= Onnx.MAX_NODES, "ONNX graph exceeds the 10,000-output limit");
        boolean deferredShape = GraphSpecializer.requiresRuntime(captured)
                || captured.graph().nodes().stream().anyMatch(node ->
                        node.operation() instanceof GraphOperation.Primitive primitive
                                && primitive.operation() instanceof Operation.SliceByDescriptor);
        var shapeAnnotations = program.dimensions();
        // Descriptor equalities constrain future input shapes; they do not supply
        // the concrete bindings that native packages use to specialize a graph.
        if (!deferredShape && shapeAnnotations.keySet().stream().anyMatch(dimension -> equality(dimension) == null)) {
            captured = GraphSpecializer.specialize(captured, new ShapeBindings(shapeAnnotations));
            shapeAnnotations = Map.of();
        }
        var graph = captured.graph();
        require(graph.nodes().size() <= Onnx.MAX_NODES && graph.inputs().size() <= Onnx.MAX_NODES
                        && graph.outputs().size() <= Onnx.MAX_NODES,
                "ONNX graph exceeds the 10,000-entry limit");
        var metadata = program.metadata().orElse(null);
        var output = GraphProto.newBuilder().setName(metadata == null || metadata.graphName().isEmpty() ? "synaptik" : metadata.graphName());
        if (metadata != null) {
            if (!metadata.graphDocument().isEmpty()) output.setDocString(metadata.graphDocument());
            metadata.graphProperties().forEach((key, value) ->
                    output.addMetadataProps(StringStringEntryProto.newBuilder().setKey(key).setValue(value)));
        }
        var inputNames = program.inputNames();
        var outputNames = program.outputNames();
        var taken = new HashSet<>(inputNames);
        taken.addAll(outputNames);
        var defaults = program.inputDefaults();
        Map<String, InputDefault> defaultsByState = defaults.isEmpty() ? Map.of() : new HashMap<>();
        var inputOrder = defaults.isEmpty() ? null : new ValueInfoProto[inputNames.size() + defaults.size()];
        for (var input : defaults) {
            defaultsByState.put(input.stateName(), input);
            taken.add(input.name());
        }
        var names = new String[graph.values().size()];
        var stateInputs = new StateEntry[graph.inputs().size()];
        for (int i = 0; i < inference.bindings().size(); i++) {
            var binding = inference.bindings().get(i);
            var entry = inference.schema().entries().get(i);
            stateInputs[binding.inputIndex()] = entry;
            if (binding.updateIndex().isPresent())
                require(entry.role() == StateRole.RNG, "ONNX export cannot update model parameters or buffers");
            if (entry.role() == StateRole.RNG) names[graph.inputs().get(binding.inputIndex()).value()] = "";
        }
        int publicIndex = 0;
        int opset = Math.max(targetOpset, minimumOpset(graph));
        var forward = captured.forwardOutputs().subList(0, outputNames.size());
        var labels = OnnxAuthoring.stateLabels(program);
        var published = new HashMap<String, ValueId>();
        for (int i = 0; i < forward.size(); i++) published.put(outputNames.get(i), forward.get(i));
        var dimensionNames = dimensionNames(graph);
        var annotations = exportAnnotations(graph, stateInputs, shapeAnnotations, forward, dimensionNames);
        var initializers = new ArrayList<Initializer>();
        long totalBytes = 0;
        long hostBytes = 0;
        for (int i = 0; i < graph.inputs().size(); i++) {
            var id = graph.inputs().get(i);
            var descriptor = graph.value(id).descriptor();
            var state = stateInputs[i];
            if (state == null) {
                names[id.value()] = inputNames.get(publicIndex++);
                if (!kernel) {
                    require(descriptor.shape().isRanked(), "ONNX graph input " + names[id.value()] + " requires a declared rank");
                    require(descriptor.shape().dimensions().stream().allMatch(dim -> !(dim instanceof ExpressionDimension formula)
                                    || annotations.fixed().containsKey(dim)
                                    || anonymous(formula)),
                            "ONNX input " + names[id.value()] + " must have independent or fixed extents");
                }
                output.addInput(annotations.valueInfo(names[id.value()], descriptor));
            } else {
                // ONNX random operators own their streams; native inference RNG state is private.
                if (hiddenRng(names[id.value()])) continue;
                var format = OnnxTensor.of(descriptor);
                int length = Onnx.tensorBytes(descriptor);
                require(length <= Onnx.MAX_WEIGHT_BYTES, "Initializer " + state.name()
                        + " exceeds the " + Onnx.MAX_WEIGHT_BYTES + "-byte limit");
                totalBytes += format.wireBytes(length);
                hostBytes += length;
                require(hostBytes <= Onnx.MAX_TOTAL_WEIGHT_BYTES,
                        "Initializers exceed the " + Onnx.MAX_TOTAL_WEIGHT_BYTES + "-byte aggregate limit");
                var overridden = defaultsByState.get(state.name());
                var label = labels.get(state.name());
                String name = overridden != null ? overridden.name()
                        : id.equals(published.get(label)) ? label : unique(taken, label == null ? "state_" + i : label);
                if (stateNames != null) stateNames.put(state.name(), name);
                if (overridden != null) inputOrder[overridden.position()] = annotations.valueInfo(name, descriptor).build();
                names[id.value()] = name;
                var initializer = TensorProto.newBuilder().setName(name).setDataType(format.number);
                for (long dim : descriptor.shape().toLongArray()) initializer.addDims(dim);
                initializers.add(new Initializer(format, payload.apply(state.name())));
                output.addInitializer(initializer);
            }
        }
        taken.addAll(dimensionNames);
        if (inputOrder != null) {
            int requiredIndex = 0;
            for (int slot = 0; slot < inputOrder.length; slot++)
                if (inputOrder[slot] == null) inputOrder[slot] = output.getInput(requiredIndex++);
            output.clearInput().addAllInput(Arrays.asList(inputOrder));
        }
        var publicInputs = new HashSet<>(inputNames);
        defaults.forEach(input -> publicInputs.add(input.name()));
        for (int i = 0; i < outputNames.size(); i++) {
            var id = captured.forwardOutputs().get(i);
            String name = outputNames.get(i);
            require(!publicInputs.contains(name) || name.equals(names[id.value()]),
                    "Input and output name " + name + " refers to different graph values");
            if (names[id.value()] == null) names[id.value()] = name;
            var descriptor = graph.value(id).descriptor();
            require(kernel || descriptor.shape().isRanked(), "ONNX graph output " + name + " requires a declared rank");
            output.addOutput(annotations.valueInfo(name, descriptor));
        }
        emitNodes(graph, names, taken, output, opset, forward,
                placement == null ? Map.of() : placement.nodes());
        for (int i = 0; i < outputNames.size(); i++) {
            String source = names[captured.forwardOutputs().get(i).value()];
            require(!hiddenRng(source), "Private RNG cannot be an ONNX output");
            String target = outputNames.get(i);
            if (!source.equals(target)) {
                output.addNode(alias(source, target, graph.value(captured.forwardOutputs().get(i)).descriptor()));
            }
        }
        annotations.emitIntermediate(graph, names, taken, output);
        require(output.getNodeCount() <= Onnx.MAX_NODES && output.getInitializerCount() <= Onnx.MAX_NODES,
                "ONNX graph exceeds the 10,000-entry limit after conversion");
        int ir = irVersion(opset);
        if (metadata != null && !metadata.graphProperties().isEmpty()
                || placement != null && placement.nodes().values().stream().anyMatch(node -> !node.properties().isEmpty()))
            ir = Math.max(ir, 10);
        if (placement != null && !placement.configurations().isEmpty()) ir = Math.max(ir, 11);
        var modelBuilder = ModelProto.newBuilder().setIrVersion(ir)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(opset)).setGraph(output);
        if (placement != null) placement.configurations().forEach(config -> modelBuilder.addConfiguration(
                DeviceConfigurationProto.newBuilder().setName(config.name()).setNumDevices(config.devices()).addAllDevice(config.names())));
        describeModel(modelBuilder, metadata);
        var model = modelBuilder.build();
        require(model.getSerializedSize() <= Onnx.MAX_BYTES, "ONNX graph exceeds the 16 MiB limit");
        return new Prepared(model, List.copyOf(initializers), totalBytes, fitsEmbedded(model, initializers, totalBytes));
    }

    static int irVersion(int opset) {
        return opset >= 28 ? 14 : opset >= 25 ? 13 : opset >= 24 ? 12 : opset >= 23 ? 11
                : opset == Onnx.OPSET ? Onnx.IR : 10;
    }

    static void describeModel(ModelProto.Builder modelBuilder, ModelMetadata metadata) {
        if (metadata == null) {
            modelBuilder.setProducerName("Synaptik");
        } else {
            if (!metadata.producerName().isEmpty()) modelBuilder.setProducerName(metadata.producerName());
            if (!metadata.producerVersion().isEmpty()) modelBuilder.setProducerVersion(metadata.producerVersion());
            if (!metadata.sourceDomain().isEmpty()) modelBuilder.setDomain(metadata.sourceDomain());
            if (metadata.sourceVersion() != 0) modelBuilder.setModelVersion(metadata.sourceVersion());
            if (!metadata.document().isEmpty()) modelBuilder.setDocString(metadata.document());
            metadata.properties().forEach((key, value) ->
                    modelBuilder.addMetadataProps(StringStringEntryProto.newBuilder().setKey(key).setValue(value)));
        }
    }

    static NodeProto.Builder alias(String source, String target, TensorDescriptor descriptor) {
        var alias = NodeProto.newBuilder().addInput(source).addOutput(target);
        if (descriptor != null) {
            var format = OnnxTensor.of(descriptor);
            if (OnnxNumericFormats.packedSix(format.encodedDataType))
                return alias.setOpType("Cast").addAttribute(integer("to", format.number));
        }
        return alias.setOpType("Identity");
    }

    private static void emitNodes(Graph graph, String[] names, Set<String> taken, GraphProto.Builder output,
                                  int opset, List<ValueId> results) {
        emitNodes(graph, names, taken, output, opset, results, Map.of());
    }

    private static void emitNodes(Graph graph, String[] names, Set<String> taken, GraphProto.Builder output,
                                  int opset, List<ValueId> results, Map<Integer, GraphAnnotations.Node> descriptions) {
        emitNodes(graph, names, taken, output, opset, results, descriptions, null);
    }

    static void emitNodes(Graph graph, String[] names, Set<String> taken, GraphProto.Builder graphOutput,
                          int opset, List<ValueId> results, Map<Integer, GraphAnnotations.Node> descriptions,
                          ScanActivityExport activity) {
        var used = new HashSet<>(results);
        for (var node : graph.nodes()) used.addAll(node.inputs());
        var consumedRng = new BitSet();
        var booleanIndices = new BitSet();
        var opaqueRng = opaqueRng(graph);
        int[] firstNodes = descriptions.isEmpty() ? null : new int[graph.nodes().size()];
        int[] lastNodes = descriptions.isEmpty() ? null : new int[graph.nodes().size()];
        for (var description : descriptions.values())
            for (var placement : description.placements())
                for (var shard : placement.tensors()) used.add(new ValueId(shard.valueIndex()));
        for (var node : graph.nodes()) {
            var guard = activity == null ? null : activity.guard(node, names, used);
            var output = guard == null ? graphOutput : guard.whenPresent();
            int first = graphOutput.getNodeCount();
            boolean emitted = true;
            try {
                if (activity != null && activity.merge(graph, node, names)) continue;
                if (node.operation() instanceof GraphOperation.Primitive primitive) {
                    if (primitive.operation() instanceof Operation.Cast
                            && graph.value(node.inputs().getFirst()).descriptor().dataType() == DataType.BOOL)
                        booleanIndices.set(node.outputs().getFirst().value());
                    switch (primitive.operation()) {
                        case StructuredOperation.RngState seed -> {
                            var id = node.outputs().getFirst();
                            if (opaqueRng.get(id.value())) names[id.value()] = "";
                            else {
                                var literal = integers(output, taken, node, new long[]{seed.key(), seed.counter()});
                                publish(node, 0, literal, graph, names, output);
                            }
                            continue;
                        }
                        case StructuredOperation.DropoutWithMode dropout -> {
                            if (!hiddenRng(names[node.inputs().getLast().value()])) {
                                var formals = node.inputs().stream().map(id -> Tensor.input(graph.value(id).descriptor())).toList();
                                var result = RandomOps.dropoutWithModeComposition(formals.getFirst(), formals.get(1),
                                        formals.get(2), GraphRngState.fromTensor(formals.getLast()), dropout.seed());
                                explicitRandom(node, graph, names, taken, output, opset, used, formals,
                                        List.of(result.output(), result.mask(), result.nextState().tensor()));
                                continue;
                            }
                            consumeRng(node, consumedRng);
                            output.addNode(dropout(node, dropout, names, taken, used));
                            continue;
                        }
                        case StructuredOperation.Dropout dropout -> {
                            if (!hiddenRng(names[node.inputs().get(1).value()])) {
                                explicitDropout(node, dropout, graph, names, taken, output, opset, used);
                                continue;
                            }
                            consumeRng(node, consumedRng);
                            require(dropout.probability() != 0 || !used.contains(node.outputs().get(2)),
                                    "ONNX Dropout with zero ratio cannot advance the RNG used by a subsequent operation");
                            var proto = NodeProto.newBuilder().setOpType("Dropout")
                                    .addInput(names[node.inputs().getFirst().value()])
                                    .addInput(scalar(output, taken, "ratio", ScalarValue.float64(dropout.probability())))
                                    .addInput(scalar(output, taken, "training", ScalarValue.bool(true)));
                            output.addNode(dropoutOutputs(node, names, taken, used, proto));
                            continue;
                        }
                        case StructuredOperation.RandomDraw draw -> {
                            if (!hiddenRng(names[node.inputs().getLast().value()])) {
                                explicitDraw(node, graph, names, taken, output, opset, used,
                                        draw.shape(), draw.dataType(), draw.normal(), draw);
                                continue;
                            }
                            consumeRng(node, consumedRng);
                            var proto = random(node, graph, names, taken, output, draw.shape(), draw.dataType(),
                                    draw.normal(), draw.first(), draw.second(), draw.seed().orElse(null), draw.like());
                            output.addNode(proto);
                            continue;
                        }
                        case StructuredOperation.RandomUniform(var shape, var type) -> {
                            unitDraw(node, graph, names, taken, output, opset, used, consumedRng, shape, type, false);
                            continue;
                        }
                        case StructuredOperation.RandomNormal(var shape, var type) -> {
                            unitDraw(node, graph, names, taken, output, opset, used, consumedRng, shape, type, true);
                            continue;
                        }
                        default -> { }
                    }
                }
                int requiredOutputs = node.operation() instanceof GraphOperation.If conditional
                        ? conditional.whenTrue().results().size() : node.outputs().size();
                for (int i = 0; i < node.outputs().size(); i++) {
                    var id = node.outputs().get(i);
                    if (i >= requiredOutputs && !used.contains(id)) continue;
                    Onnx.checkTensorShape(graph.value(id).descriptor());
                    if (names[id.value()] == null) names[id.value()] = unique(taken, "value_" + id.value());
                }
                var proto = switch (node.operation()) {
                    case GraphOperation.Alias ignored ->
                            throw new IllegalArgumentException("Bind authored aliases before ONNX export");
                    case GraphOperation.If conditional -> conditional(node, conditional.whenTrue(), conditional.whenFalse(),
                            graph, names, taken, opset);
                    case GraphOperation.RuntimeIf conditional -> conditional(node, conditional.whenTrue(), conditional.whenFalse(),
                            graph, names, taken, opset);
                    case GraphOperation.Scan scan -> scan.lengthAware()
                            ? OnnxMaskedScanExport.emit(node, scan, graph, names, taken, output, opset, used)
                            : scan(node, scan, names, taken, output, opset, used);
                    case GraphOperation.While loop -> loop(node, loop, names, taken, output, opset);
                    case GraphOperation.RuntimeLoop loop -> {
                        runtimeLoop(node, loop, names, taken, output, opset);
                        yield null;
                    }
                    default -> {
                        require(node.inputs().stream().noneMatch(id -> hiddenRng(names[id.value()])),
                                "Private RNG cannot feed an ordinary ONNX operator");
                        yield convert(node, graph, names, taken, output, opset, booleanIndices);
                    }
                };
                if (proto != null) output.addNode(proto);
            } catch (IllegalArgumentException | IllegalStateException | ArithmeticException | IndexOutOfBoundsException failure) {
                emitted = false;
                throw new IllegalArgumentException("node #" + node.id().value() + " " + node.operation()
                        + ": " + failure.getMessage(), failure);
            } finally {
                if (guard != null) activity.finish(guard, graph, node, names, emitted);
                if (firstNodes != null) {
                    firstNodes[node.id().value()] = first;
                    lastNodes[node.id().value()] = graphOutput.getNodeCount() - 1;
                }
            }
        }
        for (var entry : descriptions.entrySet()) {
            int index = entry.getKey();
            int first = firstNodes[index], last = lastNodes[index];
            require(last >= first, "Annotated tensor instruction has no ONNX node");
            OnnxGraphAnnotations.write(graphOutput, first, last, entry.getValue(), names, value ->
                    alias(names[value], unique(taken, "annotated_" + value), graph.value(new ValueId(value)).descriptor()));
        }
    }

    // An empty assigned name denotes an erased RNG edge; null denotes an unassigned value.
    private static boolean hiddenRng(String name) { return "".equals(name); }

    // Keep the existing distribution-only wire path when an authored seed reaches a
    // draw without an exact writer, rather than erasing half of an otherwise explicit stream.
    private static BitSet opaqueRng(Graph graph) {
        var opaque = new BitSet();
        for (var node : graph.nodes().reversed()) {
            if (!(node.operation() instanceof GraphOperation.Primitive primitive)) {
                for (var id : node.inputs()) opaque.set(id.value());
                continue;
            }
            switch (primitive.operation()) {
                case StructuredOperation.Dropout ignored -> {
                    var input = graph.value(node.inputs().getFirst()).descriptor();
                    if (opaque.get(node.outputs().getLast().value()) || input.hasLogicalFormat() || !input.shape().isRanked())
                        opaque.set(node.inputs().getLast().value());
                }
                case StructuredOperation.RandomUniform(var shape, var type) -> {
                    if (opaque.get(node.outputs().getLast().value()) || !exactUnitDraw(shape, type))
                        opaque.set(node.inputs().getLast().value());
                }
                case StructuredOperation.DropoutWithMode ignored -> {
                    if (opaque.get(node.outputs().getLast().value()) || !exactModeDropout(node, graph))
                        opaque.set(node.inputs().getLast().value());
                }
                case StructuredOperation.RandomNormal(var shape, var type) -> {
                    if (opaque.get(node.outputs().getLast().value()) || !exactUnitDraw(shape, type))
                        opaque.set(node.inputs().getLast().value());
                }
                case StructuredOperation.RandomDraw draw -> {
                    if (opaque.get(node.outputs().getLast().value()) || !draw.shape().isRanked())
                        opaque.set(node.inputs().getLast().value());
                }
                default -> { }
            }
        }
        return opaque;
    }

    private static boolean exactModeDropout(GraphNode node, Graph graph) {
        var data = graph.value(node.inputs().getFirst()).descriptor();
        var ratio = graph.value(node.inputs().get(1)).descriptor();
        return !data.hasLogicalFormat() && !ratio.hasLogicalFormat()
                && data.dataType().isFloating() && ratio.dataType().isFloating();
    }

    private static boolean exactUnitDraw(Shape shape, DataType type) {
        return shape.isRanked() && type.isFloating();
    }

    private static void unitDraw(GraphNode node, Graph graph, String[] names, Set<String> taken,
                                 GraphProto.Builder output, int opset, Set<ValueId> used, BitSet consumedRng,
                                 Shape shape, DataType type, boolean normal) {
        if (hiddenRng(names[node.inputs().getFirst().value()])) {
            consumeRng(node, consumedRng);
            output.addNode(random(node, graph, names, taken, output, shape, type, normal, 0, 1, null, false));
            return;
        }
        explicitDraw(node, graph, names, taken, output, opset, used, shape, type, normal, null);
    }

    private static void explicitDraw(GraphNode node, Graph graph, String[] names, Set<String> taken,
                                     GraphProto.Builder output, int opset, Set<ValueId> used, Shape shape,
                                     DataType type, boolean normal, StructuredOperation.RandomDraw draw) {
        require(shape.isRanked(), "Explicit random export requires a ranked output");
        var id = node.inputs().getLast();
        var cursor = Tensor.input(graph.value(id).descriptor());
        var state = GraphRngState.fromTensor(cursor);
        var sizes = shape.isFullyStatic() ? null : Tensor.input(DataType.INT64, Shape.of(shape.rank()));
        var result = draw != null ? RandomOps.drawComposition(draw, sizes, state)
                : normal ? RandomOps.normalComposition(shape, type, sizes, state)
                : RandomOps.uniformComposition(shape, type, sizes, state);
        var formals = sizes == null ? List.of(cursor) : List.of(cursor, sizes);
        var operands = sizes == null ? List.of(names[id.value()])
                : List.of(names[id.value()], shapeInput(shape, graph, names, output, taken, node));
        explicitRandom(node, graph, names, taken, output, opset, used, formals, operands,
                List.of(result.output(), result.nextState().tensor()));
    }

    private static void consumeRng(GraphNode node, BitSet consumed) {
        int rng = node.inputs().getLast().value();
        require(!consumed.get(rng), "ONNX cannot preserve correlated draws from a forked private RNG state");
        consumed.set(rng);
    }

    private static void explicitDropout(GraphNode node, StructuredOperation.Dropout dropout, Graph graph,
                                        String[] names, Set<String> taken, GraphProto.Builder output,
                                        int opset, Set<ValueId> used) {
        var formals = node.inputs().stream().map(id -> Tensor.input(graph.value(id).descriptor())).toList();
        var result = RandomOps.dropoutComposition(formals.getFirst(), dropout.probability(),
                GraphRngState.fromTensor(formals.get(1)));
        var values = List.of(result.output(), result.mask(), result.nextState().tensor());
        explicitRandom(node, graph, names, taken, output, opset, used, formals, values);
    }

    private static void explicitRandom(GraphNode node, Graph graph, String[] names, Set<String> taken,
                                       GraphProto.Builder output, int opset, Set<ValueId> used,
                                       List<Tensor> formals, List<Tensor> values) {
        var operands = node.inputs().stream().map(id -> names[id.value()]).toList();
        explicitRandom(node, graph, names, taken, output, opset, used, formals, operands, values);
    }

    private static void explicitRandom(GraphNode node, Graph graph, String[] names, Set<String> taken,
                                       GraphProto.Builder output, int opset, Set<ValueId> used,
                                       List<Tensor> formals, List<String> operands, List<Tensor> values) {
        var indices = java.util.stream.IntStream.range(0, values.size())
                .filter(i -> used.contains(node.outputs().get(i))).toArray();
        if (indices.length == 0) return;
        var wire = compositionValues(Arrays.stream(indices).mapToObj(values::get).toList(), formals, operands, taken, output, opset);
        for (int i = 0; i < indices.length; i++)
            publish(node, indices[i], wire.get(i), graph, names, output);
    }

    private static void publish(GraphNode node, int slot, String wire, Graph graph, String[] names, GraphProto.Builder output) {
        var id = node.outputs().get(slot);
        var target = names[id.value()];
        if (target == null) names[id.value()] = wire;
        else if (!target.equals(wire)) output.addNode(alias(wire, target, graph.value(id).descriptor()));
    }

    private static NodeProto.Builder dropout(GraphNode node, StructuredOperation.DropoutWithMode dropout,
                                             String[] names, Set<String> taken, Set<ValueId> used) {
        require(hiddenRng(names[node.inputs().get(3).value()]), "Dropout export requires private inference RNG state");
        var proto = NodeProto.newBuilder().setOpType("Dropout");
        for (int i = 0; i < 3; i++) proto.addInput(names[node.inputs().get(i).value()]);
        dropout.seed().ifPresent(seed -> proto.addAttribute(integer("seed", seed)));
        return dropoutOutputs(node, names, taken, used, proto);
    }

    private static NodeProto.Builder dropoutOutputs(GraphNode node, String[] names, Set<String> taken,
                                                    Set<ValueId> used, NodeProto.Builder proto) {
        for (int i = 0; i < 2; i++) {
            var id = node.outputs().get(i);
            if (i != 0 && !used.contains(id)) continue;
            if (names[id.value()] == null) names[id.value()] = unique(taken, "value_" + id.value());
            proto.addOutput(names[id.value()]);
        }
        names[node.outputs().get(2).value()] = "";
        return proto;
    }

    private static NodeProto.Builder random(GraphNode node, Graph graph, String[] names, Set<String> taken,
                                           GraphProto.Builder output, Shape shape, DataType type, boolean normal,
                                           float first, float second, Float seed, boolean like) {
        require(hiddenRng(names[node.inputs().getLast().value()]), "Random export requires private inference RNG state");
        var samples = node.outputs().getFirst();
        Onnx.checkTensorShape(graph.value(samples).descriptor());
        if (names[samples.value()] == null) names[samples.value()] = unique(taken, "value_" + samples.value());
        names[node.outputs().get(1).value()] = "";
        var proto = NodeProto.newBuilder().setOpType(normal ? "RandomNormal" : "RandomUniform")
                .addOutput(names[samples.value()]).addAttribute(integer("dtype", OnnxTensor.of(type).number))
                .addAttribute(floating(normal ? "mean" : "low", first))
                .addAttribute(floating(normal ? "scale" : "high", second));
        if (seed != null) proto.addAttribute(floating("seed", seed));
        if (like) {
            String template = names[node.inputs().getFirst().value()];
            require(!hiddenRng(template), "Private RNG cannot be a random shape template");
            return proto.setOpType(proto.getOpType() + "Like").addInput(template);
        }
        if (shape.isFullyStatic()) {
            var extents = AttributeProto.newBuilder().setName("shape").setType(AttributeType.INTS);
            for (long extent : shape.toLongArray()) extents.addInts(extent);
            return proto.addAttribute(extents);
        }
        String extents = shapeInput(shape, graph, names, output, taken, node);
        String template = unique(taken, "random_template");
        output.addNode(NodeProto.newBuilder().setOpType("ConstantOfShape").addInput(extents).addOutput(template));
        return proto.setOpType(proto.getOpType() + "Like").addInput(template);
    }

    private static AttributeProto.Builder floating(String name, float value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.FLOAT).setF(value);
    }

    private record ExportedBranch(GraphProto.Builder graph, BitSet hiddenResults) {}

    private static NodeProto.Builder conditional(GraphNode node, GraphRegion whenTrue, GraphRegion whenFalse, Graph graph,
                                                 String[] names, Set<String> taken, int opset) {
        var proto = NodeProto.newBuilder().setOpType("If").addInput(names[node.inputs().getFirst().value()]);
        int results = whenTrue.results().size();
        var residualSlots = new ArrayList<Integer>();
        for (int i = results; i < node.outputs().size(); i++)
            if (names[node.outputs().get(i).value()] != null) residualSlots.add(i);
        var yes = branch(node, graph, names, taken, opset, whenTrue, results, residualSlots, "then");
        var no = branch(node, graph, names, taken, opset, whenFalse,
                results + whenTrue.residuals().size(), residualSlots, "else");
        require(yes.hiddenResults().equals(no.hiddenResults()), "If branches must agree on private RNG results");
        for (int i = 0; i < node.outputs().size(); i++) {
            int id = node.outputs().get(i).value();
            if (yes.hiddenResults().get(i)) names[id] = "";
            else if (names[id] != null) proto.addOutput(names[id]);
        }
        return proto.addAttribute(subgraph("then_branch", yes.graph())).addAttribute(subgraph("else_branch", no.graph()));
    }

    private static ExportedBranch branch(GraphNode node, Graph outerGraph, String[] outerNames, Set<String> taken,
                                         int opset, GraphRegion region, int residualOffset,
                                         List<Integer> residualSlots, String label) {
        var graph = region.graph();
        var branch = GraphProto.newBuilder().setName(unique(taken, "if_" + label));
        var names = new String[graph.values().size()];
        for (int i = 0; i < graph.inputs().size(); i++)
            names[graph.inputs().get(i).value()] = outerNames[node.inputs().get(i + 1).value()];

        var emitted = new ArrayList<>(region.results());
        for (int slot : residualSlots) {
            int residual = slot - residualOffset;
            if (residual >= 0 && residual < region.residuals().size()) emitted.add(region.residuals().get(residual));
        }
        emitNodes(graph, names, taken, branch, opset, emitted);
        var hidden = new BitSet();
        for (int i = 0; i < region.results().size(); i++)
            if (hiddenRng(names[region.results().get(i).value()])) hidden.set(i);
        publish(branch, taken, graph, region.results(), names);
        for (int slot : residualSlots) {
            int residual = slot - residualOffset;
            if (residual >= 0 && residual < region.residuals().size()) {
                var id = region.residuals().get(residual);
                publish(branch, taken, names[id.value()], graph.value(id).descriptor());
            } else {
                var descriptor = outerGraph.value(node.outputs().get(slot)).descriptor();
                String zero = scalar(branch, taken, "inactive_residual", ScalarValue.zero(descriptor.dataType()));
                if (descriptor.shape().rank() > 0) {
                    String shape;
                    try {
                        // The inactive branch must get its shape from captures, not run the other branch.
                        shape = shapeInput(descriptor.shape().dimensions(), graph, names, branch, taken, List.of(), 0);
                    } catch (IllegalArgumentException failure) {
                        throw new IllegalArgumentException("Cannot represent inactive If residual at output " + slot
                                + " in the " + label + " branch: " + failure.getMessage(), failure);
                    }
                    String expanded = unique(taken, "inactive_residual");
                    branch.addNode(NodeProto.newBuilder().setOpType("Expand").addInput(zero).addInput(shape)
                            .addOutput(expanded));
                    zero = expanded;
                }
                publish(branch, taken, zero, descriptor);
            }
        }
        return new ExportedBranch(branch, hidden);
    }

    private static NodeProto.Builder scan(GraphNode node, GraphOperation.Scan scan, String[] names, Set<String> taken,
                                           GraphProto.Builder outer, int opset, Set<ValueId> used) {
        int formals = scan.carryCount() + scan.sequenceCount();
        var region = scan.body();
        var body = GraphProto.newBuilder().setName(unique(taken, "scan_body"));
        var bodyNames = new String[region.graph().values().size()];
        var proto = NodeProto.newBuilder().setOpType("Scan").addAttribute(integer("num_scan_inputs", scan.sequenceCount()));
        int carries = scan.carryCount();
        var activity = scan.activity().map(rules -> new ScanActivityExport(rules, body, taken)).orElse(null);
        for (int i = 0; i < formals; i++) {
            if (activity != null && i == scan.carryCount()) activity.inputs(outer, proto);
            var id = region.graph().inputs().get(i);
            var name = names[node.inputs().get(i).value()];
            if (hiddenRng(name)) {
                require(i < scan.carryCount(), "Only Scan carries may transport private RNG");
                bodyNames[id.value()] = "";
                carries--;
            } else {
                input(body, taken, region.graph(), id, bodyNames);
                proto.addInput(name);
            }
        }
        for (int i = formals; i < node.inputs().size(); i++)
            bodyNames[region.graph().inputs().get(i).value()] = names[node.inputs().get(i).value()];

        var emitted = new ArrayList<>(region.results());
        for (int i = 0; i < region.residuals().size(); i++) {
            var result = node.outputs().get(region.results().size() + i);
            if (used.contains(result)) {
                emitted.add(region.residuals().get(i));
            }
        }
        emitNodes(region.graph(), bodyNames, taken, body, opset, emitted, Map.of(), activity);
        int visible = 0;
        int slot = 0;
        for (int i = 0; i < region.results().size() + region.residuals().size(); i++) {
            if (activity != null && i == scan.carryCount()) activity.results(proto);
            var result = node.outputs().get(i);
            if (i >= region.results().size() && !used.contains(result)) continue;
            if (hiddenRng(bodyNames[emitted.get(slot++).value()])) names[result.value()] = "";
            else {
                proto.addOutput(names[result.value()]);
                visible++;
            }
        }
        if (activity != null && region.results().size() + region.residuals().size() == scan.carryCount()) activity.results(proto);
        if (activity == null) publish(body, taken, region.graph(), emitted, bodyNames);
        else activity.publish(region.graph(), emitted, bodyNames, scan.carryCount());
        if (scan.reverse()) {
            proto.addAttribute(ones("scan_input_directions", scan.sequenceCount()));
            proto.addAttribute(ones("scan_output_directions", visible - carries));
        }
        return proto.addAttribute(body(body));
    }

    /** Explicit BOOL carries and lazy guards preserve absent (not just zero) cotangents. */
    static final class ScanActivityExport {
        static final TensorDescriptor BOOL = new TensorDescriptor(DataType.BOOL, Shape.scalar());
        private final GraphScanActivity rules;
        private final GraphProto.Builder body;
        private final Set<String> taken;
        private final String[] presence;
        private final Map<List<Integer>, String> scopes = new HashMap<>();

        ScanActivityExport(GraphScanActivity rules, GraphProto.Builder body, Set<String> taken) {
            this.rules = rules;
            this.body = body;
            this.taken = taken;
            presence = new String[rules.channelCount()];
        }

        void bindPresence(List<String> inputs) {
            for (int i = 0; i < presence.length; i++) presence[i] = inputs.get(i);
        }

        void inputs(GraphProto.Builder outer, NodeProto.Builder scan) {
            var initial = new String[2];
            for (int i = 0; i < presence.length; i++) {
                boolean present = rules.initialPresence().get(i);
                int bit = present ? 1 : 0;
                if (initial[bit] == null) initial[bit] = scalar(outer, taken, "initial_presence", ScalarValue.bool(present));
                scan.addInput(initial[bit]);
                presence[i] = unique(taken, "presence");
                body.addInput(valueInfo(presence[i], BOOL));
            }
        }

        void results(NodeProto.Builder scan) {
            for (int i = 0; i < presence.length; i++) scan.addOutput(unique(taken, "final_presence"));
        }

        void publish(Graph graph, List<ValueId> values, String[] names, int carries) {
            for (int i = 0; i <= values.size(); i++) {
                if (i == carries)
                    for (var roots : rules.nextCarryScopes()) OnnxExport.publish(body, taken, scope(roots), BOOL);
                if (i == values.size()) break;
                var value = values.get(i);
                var descriptor = graph.value(value).descriptor();
                String name = names[value.value()];
                if (i < presence.length) name = select(name, scope(rules.nextCarryScopes().get(i)), descriptor);
                OnnxExport.publish(body, taken, name, descriptor);
            }
        }

        String scope(List<Integer> roots) {
            return scopes.computeIfAbsent(roots, selected -> {
                if (rules.emissionSeed() && selected.contains(presence.length))
                    return scalar(body, taken, "emission_present", ScalarValue.bool(true));
                String result = null;
                for (int root : selected) {
                    if (root == presence.length) continue;
                    if (result == null) result = presence[root];
                    else {
                        String merged = unique(taken, "any_present");
                        body.addNode(NodeProto.newBuilder().setOpType("Or").addInput(result).addInput(presence[root]).addOutput(merged));
                        result = merged;
                    }
                }
                return result == null ? scalar(body, taken, "absent", ScalarValue.bool(false)) : result;
            });
        }

        String select(String value, String predicate, TensorDescriptor descriptor) {
            String selected = unique(taken, "active_value");
            body.addNode(NodeProto.newBuilder().setOpType("Where").addInput(predicate).addInput(value)
                    .addInput(scalar(body, taken, "absent_value", ScalarValue.zero(descriptor.dataType()))).addOutput(selected));
            return selected;
        }

        boolean merge(Graph graph, GraphNode node, String[] names) {
            var merge = rules.merges().get(node.id());
            if (merge == null) return false;
            requireActivityAdd(node);
            var lhs = names[node.inputs().getFirst().value()];
            var rhs = names[node.inputs().get(1).value()];
            var result = node.outputs().getFirst();
            var out = result.value();
            if (names[out] == null) names[out] = unique(taken, "value_" + out);
            String left = scope(merge.left()), right = scope(merge.right());
            String sum = unique(taken, "active_sum"), useLeft = unique(taken, "left_present");
            body.addNode(NodeProto.newBuilder().setOpType("Add").addInput(lhs).addInput(rhs).addOutput(sum));
            // When only one side is present, forward that side exactly (not value + zero).
            body.addNode(NodeProto.newBuilder().setOpType("Where").addInput(right).addInput(sum).addInput(lhs).addOutput(useLeft));
            body.addNode(NodeProto.newBuilder().setOpType("Where").addInput(left).addInput(useLeft)
                    .addInput(select(rhs, right, graph.value(result).descriptor())).addOutput(names[out]));
            return true;
        }

        private record Guard(String predicate, boolean accumulation, GraphProto.Builder whenPresent, Map<ValueId, String> originals) {}

        Guard guard(GraphNode node, String[] names, Set<ValueId> used) {
            if (rules.merges().containsKey(node.id())) return null;
            boolean accumulate = rules.accumulators().containsKey(node.id());
            var roots = accumulate ? rules.accumulators().get(node.id()) : rules.operations().get(node.id());
            if (roots == null || rules.emissionSeed() && roots.contains(presence.length)) return null;
            if (accumulate) requireActivityAdd(node);
            int mandatory = switch (node.operation()) {
                case GraphOperation.If branch -> branch.whenTrue().results().size();
                case GraphOperation.Scan scan -> scan.body().results().size();
                default -> node.outputs().size();
            };
            var outer = new LinkedHashMap<ValueId, String>();
            for (int i = 0; i < node.outputs().size(); i++) {
                var id = node.outputs().get(i);
                if (i >= mandatory && !used.contains(id)) continue;
                var name = names[id.value()];
                outer.put(id, name == null ? unique(taken, "value_" + id.value()) : name);
                names[id.value()] = unique(taken, "present_value");
            }
            return new Guard(scope(roots), accumulate, GraphProto.newBuilder().setName(unique(taken, "present")), outer);
        }

        void finish(Guard guard, Graph graph, GraphNode node, String[] names, boolean emitted) {
            var local = new ArrayList<String>(guard.originals().size());
            for (var entry : guard.originals().entrySet()) {
                int slot = entry.getKey().value();
                local.add(names[slot]);
                names[slot] = entry.getValue();
            }
            if (!emitted) return;
            var absent = GraphProto.newBuilder().setName(unique(taken, "absent"));
            var branch = NodeProto.newBuilder().setOpType("If").addInput(guard.predicate());
            int index = 0;
            for (var entry : guard.originals().entrySet()) {
                var descriptor = graph.value(entry.getKey()).descriptor();
                var chosen = local.get(index++);
                require(!hiddenRng(chosen), "Scan activity cannot guard an implicit RNG value");
                guard.whenPresent().addOutput(valueInfo(chosen, descriptor));
                String fallback;
                if (guard.accumulation()) {
                    fallback = names[node.inputs().getFirst().value()];
                } else if (descriptor.shape().equals(Shape.scalar())) {
                    fallback = scalar(absent, taken, "zero", ScalarValue.zero(descriptor.dataType()));
                } else {
                    fallback = unique(taken, "absent_tensor");
                    absent.addNode(NodeProto.newBuilder().setOpType("ConstantOfShape").addOutput(fallback)
                            .addInput(shapeInput(descriptor.shape(), graph, names, absent, taken, node))
                            .addAttribute(fillValue(ScalarValue.zero(descriptor.dataType()))));
                }
                OnnxExport.publish(absent, taken, fallback, descriptor);
                branch.addOutput(entry.getValue());
            }
            body.addNode(branch.addAttribute(AttributeProto.newBuilder().setName("then_branch").setType(AttributeType.GRAPH)
                            .setG(guard.whenPresent()))
                    .addAttribute(AttributeProto.newBuilder().setName("else_branch").setType(AttributeType.GRAPH).setG(absent)));
        }
    }

    private static void requireActivityAdd(GraphNode node) {
        require(node.operation() instanceof GraphOperation.Primitive primitive && primitive.operation() instanceof Operation.Add
                && node.inputs().size() == 2 && node.outputs().size() == 1, "Scan activity expects a binary Add");
    }

    private static NodeProto.Builder loop(GraphNode node, GraphOperation.While loop, String[] names, Set<String> taken,
                                           GraphProto.Builder outer, int opset) {
        var arguments = node.inputs().stream().map(id -> names[id.value()]).toList();
        var initial = inline(loop.condition(), arguments, taken, outer, opset).getFirst();
        var region = loop.body();
        var body = GraphProto.newBuilder().setName(unique(taken, "loop_body"));
        body.addInput(valueInfo(unique(taken, "iteration"), new TensorDescriptor(DataType.INT64, Shape.scalar())));
        body.addInput(valueInfo(unique(taken, "active"), new TensorDescriptor(DataType.BOOL, Shape.scalar())));
        var inputs = new ArrayList<String>();
        for (int i = 0; i < loop.carryCount(); i++) {
            var id = region.graph().inputs().get(i);
            if (hiddenRng(arguments.get(i))) {
                inputs.add("");
                continue;
            }
            String name = unique(taken, "carry");
            body.addInput(valueInfo(name, region.graph().value(id).descriptor()));
            inputs.add(name);
        }
        var invariants = arguments.subList(loop.carryCount(), arguments.size());
        inputs.addAll(invariants);
        var next = inline(region, inputs, taken, body, opset);
        var nextArgs = new ArrayList<>(next);
        nextArgs.addAll(invariants);
        var cond = inline(loop.condition(), nextArgs, taken, body, opset).getFirst();
        publish(body, taken, cond, new TensorDescriptor(DataType.BOOL, Shape.scalar()));
        var proto = NodeProto.newBuilder().setOpType("Loop").addInput("").addInput(initial);
        for (int i = 0; i < next.size(); i++) {
            int id = node.outputs().get(i).value();
            if (hiddenRng(next.get(i))) {
                require(hiddenRng(arguments.get(i)), "Unexpected private Loop result");
                names[id] = "";
            } else {
                proto.addInput(arguments.get(i)).addOutput(names[id]);
                publish(body, taken, next.get(i), region.graph().value(region.results().get(i)).descriptor());
            }
        }
        return proto.addAttribute(body(body));
    }

    private static void runtimeLoop(GraphNode node, GraphOperation.RuntimeLoop loop, String[] names,
                                    Set<String> taken, GraphProto.Builder outer, int opset) {
        var arguments = node.inputs().stream().map(id -> names[id.value()]).toList();
        var region = loop.body();
        var predicate = new TensorDescriptor(DataType.BOOL, Shape.scalar());
        boolean countOnly = !loop.usesCondition();
        boolean carryPredicate = countOnly && !region.results().getFirst().equals(region.graph().inputs().get(1));
        var proto = NodeProto.newBuilder().setOpType("Loop")
                .addInput(loop.hasLimit() ? arguments.get(0) : "")
                .addInput(countOnly ? scalar(outer, taken, "loop_unconditional", ScalarValue.bool(true)) : arguments.get(1));
        var body = GraphProto.newBuilder().setName(unique(taken, "loop_body"));
        int formals = 2 + loop.carryCount();
        var extentAliases = loopHistorySymbols(region, formals, taken);
        var inputs = new ArrayList<String>(arguments.size());
        String continuation = null;
        for (int i = 0; i < formals; i++) {
            if (i >= 2 && hiddenRng(arguments.get(i))) {
                inputs.add("");
            } else {
                String name = unique(taken, i == 0 ? "iteration" : i == 1 ? "active" : "carry");
                var id = region.graph().inputs().get(i);
                body.addInput(valueInfo(name, region.graph().value(id).descriptor(), Map.of(), extentAliases));
                if (i == 1 && countOnly) {
                    // Use an invariant true ONNX condition for a count-only loop. The native
                    // body's predicate is ordinary data, not part of the termination protocol.
                    continuation = name;
                    if (carryPredicate) {
                        name = unique(taken, "previous_predicate");
                        body.addInput(valueInfo(name, predicate));
                        proto.addInput(arguments.get(1));
                    } else {
                        name = arguments.get(1);
                    }
                }
                inputs.add(name);
                if (i >= 2) proto.addInput(arguments.get(i));
            }
        }
        inputs.addAll(arguments.subList(formals, arguments.size()));
        var residuals = region.residuals();
        var wireRegion = region;
        if (!residuals.isEmpty()) {
            var roles = new ArrayList<>(region.results());
            roles.addAll(residuals);
            wireRegion = new GraphRegion(region.graph(), roles, List.of());
        }
        var results = inline(wireRegion, inputs, taken, body, opset);
        publish(body, taken, countOnly ? continuation : results.getFirst(), predicate);
        if (carryPredicate) {
            proto.addOutput(unique(taken, "final_predicate"));
            publish(body, taken, results.getFirst(), predicate);
        }
        int ordinary = region.results().size() - 1;
        var afterLoop = new ArrayList<NodeProto.Builder>();
        for (int i = 0; i <= ordinary; i++) {
            if (i == loop.carryCount()) {
                int field = ordinary;
                for (int h = 0; h < residuals.size(); h++) {
                    var result = results.get(ordinary + 1 + h);
                    require(!hiddenRng(result), "ONNX cannot expose an exact private RNG state in a packed Loop residual");
                    DataType type = region.graph().value(residuals.get(h)).descriptor().dataType();
                    var outputs = node.outputs().subList(field, field + 4).stream().map(id -> names[id.value()]).toList();
                    emitLoopTape(node, type, result, outputs, taken, outer, body, proto, afterLoop);
                    field += 4;
                }
            }
            if (i == ordinary) break;
            int id = node.outputs().get(i).value();
            var result = results.get(i + 1);
            if (hiddenRng(result)) {
                require(i < loop.carryCount() && hiddenRng(arguments.get(i + 2)), "Unexpected private Loop result");
                names[id] = "";
                continue;
            }
            require(i >= loop.carryCount() || !hiddenRng(arguments.get(i + 2)), "Unexpected public Loop result");
            proto.addOutput(names[id]);
            publish(body, taken, result, region.graph().value(region.results().get(i + 1)).descriptor(), extentAliases);
        }
        outer.addNode(proto.addAttribute(body(body)));
        afterLoop.forEach(outer::addNode);
    }

    private static Map<Dimension, String> loopHistorySymbols(GraphRegion region, int formals, Set<String> taken) {
        if (formals == 2 || region.results().size() <= formals - 1) return Map.of();
        var graph = region.graph();
        Set<Dimension> carried = null;
        for (int slot = 2; slot < formals; slot++) {
            var shape = graph.value(graph.inputs().get(slot)).descriptor().shape();
            var next = graph.value(region.results().get(slot - 1)).descriptor().shape();
            if (shape.isRanked() && next.isRanked() && shape.rank() == next.rank()) for (int axis = 0; axis < shape.rank(); axis++) {
                var dimension = shape.dimension(axis);
                if (dimension instanceof ExpressionDimension && !anonymous(dimension) && dimension.equals(next.dimension(axis))) {
                    if (carried == null) carried = new HashSet<>();
                    carried.add(dimension);
                }
            }
        }
        if (carried == null) return Map.of();
        // A zero-iteration consumer can resolve the history's trailing extents
        // from the incoming carry. Never infer them by executing an extra step.
        var aliases = new LinkedHashMap<Dimension, String>();
        for (int slot = formals - 1; slot < region.results().size(); slot++) {
            var shape = graph.value(region.results().get(slot)).descriptor().shape();
            if (shape.isRanked()) for (var dimension : shape.dimensions())
                if (carried.contains(dimension))
                    aliases.computeIfAbsent(dimension, ignored -> unique(taken, "onnx_loop_extent"));
        }
        return aliases;
    }

    /** A seed member supplies the zero-step value. Sequence carries append once per step. */
    private static void emitLoopTape(GraphNode origin, DataType type, String value, List<String> outputs,
                                     Set<String> names, GraphProto.Builder outer, GraphProto.Builder body,
                                     NodeProto.Builder loop, List<NodeProto.Builder> after) {
        var shapeVector = emitTapeNode(body, names, "Shape", value);
        var inferredWidth = integers(body, names, origin, new long[]{-1});
        var flat = unique(names, "tape_lanes");
        body.addNode(NodeProto.newBuilder().setOpType("Reshape").addInput(value).addInput(inferredWidth).addOutput(flat)
                .addAttribute(integer("allowzero", 1)));
        var axis = integers(body, names, origin, new long[]{0});
        var size = emitTapeNode(body, names, "Unsqueeze", emitTapeNode(body, names, "Size", flat), axis);
        var rank = emitTapeNode(body, names, "Unsqueeze", emitTapeNode(body, names, "Size", shapeVector), axis);
        var fields = List.of(flat, size, shapeVector, rank);
        var vector = Shape.ofDimensions(OnnxValueTypes.unknown());
        for (int i = 0; i < fields.size(); i++) {
            boolean prefix = i % 2 != 0;
            var dtype = i == 0 ? type : DataType.INT64;
            var declaration = new ValueType.Sequence(new ValueType.Tensor(new TensorDescriptor(dtype, vector)));
            var initial = unique(names, "tape_initial");
            var tensor = TensorProto.newBuilder().setName(initial).setDataType(OnnxTensor.of(dtype).number).addDims(prefix ? 1 : 0);
            if (prefix) tensor.addInt64Data(0);
            outer.addInitializer(tensor);
            loop.addInput(emitTapeNode(outer, names, "SequenceConstruct", initial));
            var formal = unique(names, "tape_history");
            body.addInput(OnnxValueTypes.port(formal, declaration));
            var next = emitTapeNode(body, names, "SequenceInsert", formal, fields.get(i));
            body.addOutput(OnnxValueTypes.port(next, declaration));
            var joined = unique(names, "tape_sequence");
            loop.addOutput(joined);
            var flatField = prefix ? unique(names, "tape_lengths") : outputs.get(i);
            after.add(NodeProto.newBuilder().setOpType("ConcatFromSequence").addInput(joined).addOutput(flatField)
                    .addAttribute(integer("axis", 0)));
            if (prefix) after.add(NodeProto.newBuilder().setOpType("CumSum").addInput(flatField)
                    .addInput(scalar(outer, names, "prefix_axis", ScalarValue.int64(0))).addOutput(outputs.get(i)));
        }
    }

    private static String emitTapeNode(GraphProto.Builder graph, Set<String> names, String op, String... inputs) {
        var output = unique(names, "tape_" + op);
        graph.addNode(NodeProto.newBuilder().setOpType(op).addAllInput(List.of(inputs)).addOutput(output));
        return output;
    }

    private static List<String> inline(GraphRegion region, List<String> arguments, Set<String> taken,
                                       GraphProto.Builder output, int opset) {
        var graph = region.graph();
        var names = new String[graph.values().size()];
        for (int i = 0; i < arguments.size(); i++) names[graph.inputs().get(i).value()] = arguments.get(i);
        emitNodes(graph, names, taken, output, opset, region.results());
        return region.results().stream().map(id -> names[id.value()]).toList();
    }

    private static void input(GraphProto.Builder builder, Set<String> taken, Graph graph, ValueId id, String[] names) {
        String name = unique(taken, "scan_input");
        names[id.value()] = name;
        builder.addInput(valueInfo(name, graph.value(id).descriptor()));
    }

    private static void publish(GraphProto.Builder builder, Set<String> taken, Graph graph, List<ValueId> outputs, String[] names) {
        for (var id : outputs) publish(builder, taken, names[id.value()], graph.value(id).descriptor());
    }

    static void publish(GraphProto.Builder builder, Set<String> taken, String source, TensorDescriptor descriptor) {
        publish(builder, taken, source, descriptor, Map.of());
    }

    private static void publish(GraphProto.Builder builder, Set<String> taken, String source, TensorDescriptor descriptor,
                                Map<Dimension, String> extentAliases) {
        if (hiddenRng(source)) return;
        String name = unique(taken, "region_output");
        builder.addNode(NodeProto.newBuilder().setOpType("Identity").addInput(source).addOutput(name));
        builder.addOutput(valueInfo(name, descriptor, Map.of(), extentAliases));
    }

    private static AttributeProto.Builder body(GraphProto.Builder graph) {
        return subgraph("body", graph);
    }

    static AttributeProto.Builder subgraph(String name, GraphProto.Builder graph) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.GRAPH).setG(graph);
    }

    private static AttributeProto.Builder ones(String name, int count) {
        var attr = AttributeProto.newBuilder().setName(name).setType(AttributeType.INTS);
        for (int i = 0; i < count; i++) attr.addInts(1);
        return attr;
    }

    private static int minimumOpset(GraphNode node, Graph graph) {
        if (node.operation() instanceof GraphOperation.Scan scan) return minimumOpset(scan.body().graph());
        if (node.operation() instanceof GraphOperation.While loop)
            return Math.max(minimumOpset(loop.condition().graph()), minimumOpset(loop.body().graph()));
        if (node.operation() instanceof GraphOperation.If conditional)
            return Math.max(minimumOpset(conditional.whenTrue().graph()), minimumOpset(conditional.whenFalse().graph()));
        if (node.operation() instanceof GraphOperation.RuntimeLoop loop) return minimumOpset(loop.body().graph());
        if (node.operation() instanceof GraphOperation.RuntimeIf conditional)
            return Math.max(minimumOpset(conditional.whenTrue().graph()), minimumOpset(conditional.whenFalse().graph()));
        if (node.operation() instanceof GraphOperation.Primitive primitive) {
            var operation = primitive.operation();
            if (operation instanceof Operation.RuntimeGridSampleVjp) return 26;
            if (operation instanceof Operation.RuntimeGridSample) {
                var data = graph.value(node.inputs().getFirst()).descriptor();
                var grid = graph.value(node.inputs().getLast()).descriptor();
                return data.dataType() == DataType.BFLOAT16 || grid.dataType() == DataType.BFLOAT16 ? 22 : 20;
            }
            var type = movementType(operation, node, graph);
            if (floatingScatterExtrema(operation, type)) return 26;
            int movement = movementOpset(operation, type);
            if (movement != 0) return movement;
            int neural = OnnxNativeNeuralExport.minimumOpset(operation, node, graph);
            if (neural != 0) return Math.max(Onnx.OPSET, neural);
            int window = OnnxNativeWindowExport.minimumOpset(operation, node, graph);
            if (window != 0) return Math.max(Onnx.OPSET, window);
            if (convolutionAdjoint(operation)) return Math.max(Onnx.OPSET, 15);
            if (operation instanceof IndexOperation.LogicalBitCast cast)
                return OnnxNumericFormats.packedSix(cast.source().encodedDataType().orElse(null)) ? 28 : 26;
            if (operation instanceof ElementwiseOperation.Clamp && OnnxTensor.nativeFloat8(type.dataType())) return 19;
            if (operation instanceof IndexOperation.UnsignedBinary binary) {
                return switch (binary.kind()) {
                    case AND, OR, XOR -> 18;
                    default -> Onnx.OPSET;
                };
            }
            if ((operation instanceof IndexOperation.Permute || operation instanceof Operation.ExpandDims
                    || operation instanceof Operation.Squeeze || operation instanceof Operation.ShapeTransformFrom)
                    && (OnnxTensor.nativeFloat8(type.dataType())
                        || type.encodedDataType().map(OnnxNumericFormats::float8).orElse(false))) return 21;
            if (operation instanceof StructuredOperation.Rnn || operation instanceof StructuredOperation.Gru
                    || operation instanceof StructuredOperation.Lstm) return 22;
            if (operation instanceof StructuredOperation.Dropout) return 26;
            if (operation instanceof StructuredOperation.RandomUniform || operation instanceof StructuredOperation.RandomNormal) {
                var sample = graph.value(node.outputs().getFirst()).descriptor();
                if (exactUnitDraw(sample.shape(), sample.dataType())) return 26;
            }
            if (operation instanceof StructuredOperation.DropoutWithMode && exactModeDropout(node, graph)) return 26;
            if (operation instanceof StructuredOperation.RandomDraw draw && draw.shape().isRanked()) return 26;
            if (operation instanceof StructuredOperation.RandomUniform || operation instanceof StructuredOperation.RandomNormal
                    || operation instanceof StructuredOperation.RandomDraw) {
                if (graph.value(node.outputs().getFirst()).descriptor().dataType() == DataType.BFLOAT16
                        || operation instanceof StructuredOperation.RandomDraw draw && draw.like()
                        && graph.value(node.inputs().getFirst()).descriptor().dataType() == DataType.BFLOAT16) return 22;
            }
            if (operation instanceof StructuredOperation.DropoutWithMode
                    && graph.value(node.inputs().get(1)).descriptor().dataType() == DataType.BFLOAT16) return 22;
            if (operation instanceof IndexOperation.ScatterNd batched && batched.batchDimensions() != 0) return 20;
            if (operation instanceof IndexOperation.ScatterElements elements && extrema(elements.reduction())
                    || operation instanceof IndexOperation.ScatterNd nd && extrema(nd.reduction())) return 18;
            if (operation instanceof IndexOperation.ScatterAdd
                    && graph.value(node.inputs().getFirst()).descriptor().dataType().bitWidth() == 16) return 18;
            if (operation instanceof ReductionOperation.Any || operation instanceof ReductionOperation.All) return 20;
            if (operation instanceof ReductionOperation.MaskedSum && type.dataType() == DataType.BFLOAT16) return 19;
            if (operation instanceof ElementwiseOperation.Bitwise) return 18;
            if (operation instanceof ElementwiseOperation.BitCast) return 26;
            if (operation instanceof IndexOperation.ReverseSequence
                    && graph.value(node.inputs().getFirst()).descriptor().dataType() == DataType.BFLOAT16) return 28;
            if (operation instanceof LinearOperation.Fourier)
                return graph.value(node.inputs().getFirst()).descriptor().shape().rank() == 2 ? 20 : 17;
            if (operation instanceof LinearOperation
                    && graph.value(node.outputs().getFirst()).descriptor().dataType() == DataType.BFLOAT16) {
                if (operation instanceof LinearOperation.Determinant) return 22;
                if (operation instanceof LinearOperation.Contract || operation instanceof LinearOperation.Diagonal) return 28;
            }
            if (operation instanceof IndexOperation.BoundaryPad pad && pad.mode() == IndexOperation.PadMode.WRAP) return 19;
            if (operation instanceof Operation.PadFromSizes pad) {
                if (pad.mode() == IndexOperation.PadMode.WRAP) return 19;
                if (pad.hasAxes()) return 18;
            }
            if (operation instanceof ElementwiseOperation.NumericBinary binary) {
                if (binary == ElementwiseOperation.NumericBinary.SHIFT_LEFT
                        || binary == ElementwiseOperation.NumericBinary.SHIFT_RIGHT) return 28;
                var inputType = graph.value(node.inputs().getFirst()).descriptor().dataType();
                if (binary == ElementwiseOperation.NumericBinary.MOD && inputType.isFloating()
                        || binary == ElementwiseOperation.NumericBinary.FMOD && inputType.isIntegral()) return 28;
            }
            if (operation instanceof ElementwiseOperation.Gelu
                    || operation instanceof ElementwiseOperation.GeluTanhApproximation) return 20;
            if (operation instanceof ElementwiseOperation.Silu) return 24;
            if (operation instanceof ElementwiseOperation.IsInf) {
                var inputType = graph.value(node.inputs().getFirst()).descriptor().dataType();
                if (inputType == DataType.FLOAT16 || inputType == DataType.BFLOAT16) return 20;
            }
            if (operation instanceof ReductionOperation.ArgMin || operation instanceof ReductionOperation.ArgMax
                    || operation instanceof ReductionOperation.Sort || operation instanceof ReductionOperation.Argsort
                    || operation instanceof ReductionOperation.TopK || operation instanceof Operation.TopKFromK) {
                if (graph.value(node.inputs().getFirst()).descriptor().dataType().isFloating()) return 26;
            }
            if (operation instanceof ReductionOperation.CumProd
                    || operation instanceof Operation.CumulativeWithAxis prefix && prefix.product()) return 26;
            if (operation instanceof Operation.ReduceWithAxes || operation instanceof ReductionOperation.Reduce) {
                if (graph.value(node.inputs().getFirst()).descriptor().dataType() == DataType.BOOL) return 20;
                if (operation instanceof Operation.ReduceWithAxes reduction && reduction.kind() != Operation.ReduceKind.SUM) return 18;
            }
            if (operation instanceof Operation.Full full && lowFloatFill(full.value().dataType())) return 20;
            if (operation instanceof Operation.FullFromShape full && lowFloatFill(full.value().dataType())) return 20;
            if (graph.value(node.outputs().getFirst()).descriptor().dataType() == DataType.BFLOAT16
                    && (operation instanceof ElementwiseOperation.Sin || operation instanceof ElementwiseOperation.Cos
                    || operation instanceof ElementwiseOperation.FloatUnary
                    || operation instanceof SpatialOperation.Conv2d || operation instanceof SpatialOperation.Conv3d
                    || operation instanceof SpatialOperation.SameConvolution || operation instanceof SpatialOperation.Convolution
                    || operation instanceof SpatialOperation.TransposedConvolution
                    || operation instanceof SpatialOperation.MaxPool2d || operation instanceof SpatialOperation.MaxPool3d
                    || operation instanceof SpatialOperation.IndexedMaxPool
                    || operation instanceof SpatialOperation.MaxUnpool
                    || operation instanceof SpatialOperation.DescriptorPool)) return 22;
            if (operation instanceof SpatialOperation.AveragePool2d || operation instanceof SpatialOperation.AveragePool3d) return 26;
            if (operation instanceof SpatialOperation.DescriptorPool pool) {
                boolean dilated = pool.axes().stream().anyMatch(axis -> axis.dilation() != 1);
                if (pool.reduction() == SpatialOperation.PoolReduction.L1 && (dilated || pool.ceilMode())) return 18;
                if (dilated && (pool.reduction() == SpatialOperation.PoolReduction.AVERAGE_INCLUDE_PADDING
                        || pool.reduction() == SpatialOperation.PoolReduction.AVERAGE_EXCLUDE_PADDING)) return 19;
            }
            var reduction = Reduction.of(operation);
            if (reduction != null && !reduction.kind().equals("ReduceSum") && reduction.axes().isEmpty()) return 18;
        }
        return Onnx.OPSET;
    }

    static int minimumOpset(Graph graph) {
        int opset = graph.nodes().stream().mapToInt(node -> minimumOpset(node, graph)).max().orElse(Onnx.OPSET);
        for (var value : graph.values()) {
            var narrow = value.descriptor().narrowInteger().orElse(null);
            if (narrow != null && narrow.bitWidth() <= 4) opset = Math.max(opset, narrow.bitWidth() == 2 ? 25 : 21);
            var format = value.descriptor().encodedDataType().orElse(null);
            if (format != null) opset = Math.max(opset, OnnxNumericFormats.castOpset(format));
            if (OnnxTensor.nativeFloat8(value.descriptor().dataType())) opset = Math.max(opset, 19);
        }
        return opset;
    }

    private static boolean lowFloatFill(DataType type) { return type == DataType.BFLOAT16 || OnnxTensor.nativeFloat8(type); }

    private static NodeProto.Builder convert(GraphNode node, Graph graph, String[] names,
                                            Set<String> taken, GraphProto.Builder output, int opset, BitSet booleanIndices) {
        if (!(node.operation() instanceof GraphOperation.Primitive primitive)) {
            throw new IllegalArgumentException("Structured operations are unsupported");
        }
        var proto = NodeProto.newBuilder();
        for (var id : node.outputs()) proto.addOutput(names[id.value()]);
        for (var input : node.inputs()) proto.addInput(names[input.value()]);
        var movementType = movementType(primitive.operation(), node, graph);
        if (floatingScatterExtrema(primitive.operation(), movementType)) {
            var operands = node.inputs().stream().map(id -> Tensor.input(graph.value(id).descriptor())).toList();
            var value = IndexOps.floatingScatterExtrema(operands.get(0), operands.get(1), operands.get(2),
                    (IndexOperation) primitive.operation());
            return composition(value, operands, proto, taken, output, opset);
        }
        if (primitive.operation() instanceof IndexOperation.ExpandChecked expand) {
            if (expand.requested().rank() != 0) {
                var extents = graph.value(node.inputs().get(1)).descriptor();
                var observed = Tensor.input(extents);
                var expected = Tensor.input(extents);
                var proof = shapeInput(expand.requested(), graph, names, output, taken, node);
                var checked = compositionValue(RuntimeShapeOps.requireMatchingExtents(observed, expected),
                        List.of(observed, expected), List.of(proto.getInput(1), proof), taken, output, opset);
                proto.setInput(1, checked);
            }
            return movementOpset(primitive.operation(), movementType) == 0 ? proto.setOpType("Expand")
                    : logicalMovement(new Operation.ExpandFromShape(movementType.shape()), movementType,
                            node, graph, proto, taken, output, opset);
        }
        if (movementOpset(primitive.operation(), movementType) != 0)
            return logicalMovement(primitive.operation(), movementType, node, graph, proto, taken, output, opset);
        int firstDataInput = primitive.operation() instanceof ElementwiseOperation.Where ? 1 : 0;
        DataType promoted = null;
        if (node.inputs().size() == firstDataInput + 2) {
            var left = graph.value(node.inputs().get(firstDataInput)).descriptor().dataType();
            var right = graph.value(node.inputs().getLast()).descriptor().dataType();
            if (left != right) promoted = switch (primitive.operation()) {
                case Operation.Add _, Operation.Sub _, Operation.Mul _, Operation.Div _,
                     ElementwiseOperation.Where _, ElementwiseOperation.Minimum _, ElementwiseOperation.Maximum _,
                     ElementwiseOperation.Pow _ -> graph.value(node.outputs().getFirst()).descriptor().dataType();
                case ElementwiseOperation.EqualTo _, ElementwiseOperation.NotEqualTo _,
                     ElementwiseOperation.LessThan _, ElementwiseOperation.LessOrEqual _,
                     ElementwiseOperation.GreaterThan _, ElementwiseOperation.GreaterOrEqual _ -> DataTypePromotion.promoteNumeric(left, right);
                default -> null;
            };
        }
        if (promoted != null) castOperands(proto, node, graph, output, taken, firstDataInput, promoted);
        if (primitive.operation() instanceof IndexOperation.ScatterNd scatter && scatter.batchDimensions() != 0) {
            var formals = node.inputs().stream().map(id -> Tensor.input(graph.value(id).descriptor())).toList();
            return composition(IndexOps.scatterNdBatches(formals.get(0), formals.get(1), formals.get(2),
                    scatter.reduction(), scatter.batchDimensions()), formals, proto, taken, output, opset);
        }
        if (primitive.operation() instanceof IndexOperation.ScatterAdd scatter) {
            var formals = node.inputs().stream().map(id -> Tensor.input(graph.value(id).descriptor())).toList();
            var result = IndexOps.scatterAddSlices(formals.get(0), formals.get(1), formals.get(2), scatter.axis());
            return composition(result, formals, proto, taken, output, opset);
        }
        if (primitive.operation() instanceof IndexOperation.SliceUpdate update) {
            var formals = node.inputs().stream().map(id -> Tensor.input(graph.value(id).descriptor())).toList();
            require(indexedStorage(formals.getFirst().descriptor()), "SliceUpdate requires a standard ScatterND dtype");
            return composition(IndexOps.scatterUpdateSlices(formals.getFirst(), formals.getLast(), update.slice()),
                    formals, proto, taken, output, opset);
        }
        if (primitive.operation() instanceof IndexOperation.PrefixUpdate update)
            return prefixUpdate(proto, update.prefixShape(), node, graph, names, taken, output);
        if (primitive.operation() instanceof IndexOperation.NarrowIntegerCast) {
            var format = OnnxTensor.of(graph.value(node.outputs().getFirst()).descriptor());
            return proto.setOpType("Cast").addAttribute(integer("to", format.number));
        }
        if (primitive.operation() instanceof IndexOperation.EncodedCast cast) {
            var format = OnnxTensor.of(graph.value(node.outputs().getFirst()).descriptor());
            proto.setOpType("Cast").addAttribute(integer("to", format.number));
            if (format.encodedDataType != null && !cast.saturate()) proto.addAttribute(integer("saturate", 0));
            if (format.encodedDataType == io.github.pho001.synaptik.tensor.dtype.EncodedDataType.FLOAT8E8M0
                    && cast.rounding() != IndexOperation.CastRounding.UP)
                proto.addAttribute(AttributeProto.newBuilder().setName("round_mode").setType(AttributeType.STRING)
                        .setS(ByteString.copyFromUtf8(cast.rounding().name().toLowerCase(java.util.Locale.ROOT))));
            return proto;
        }
        if (primitive.operation() instanceof IndexOperation.LogicalBitCast) {
            var from = OnnxTensor.of(graph.value(node.inputs().getFirst()).descriptor());
            var to = OnnxTensor.of(graph.value(node.outputs().getFirst()).descriptor());
            if (OnnxNumericFormats.packedSix(from.encodedDataType)) {
                if (from != to) {
                    var formal = Tensor.input(graph.value(node.inputs().getFirst()).descriptor());
                    var value = EncodedOps.reinterpretFloat6Values(formal, to.encodedDataType);
                    proto.setInput(0, compositionValue(value, List.of(formal), proto.getInputList(), taken, output, opset));
                }
                return proto.setOpType("Cast").addAttribute(integer("to", to.number));
            }
            return proto.setOpType("BitCast").addAttribute(integer("to", to.number));
        }
        if (primitive.operation() instanceof IndexOperation.UnsignedBinary binary) {
            return proto.setOpType(switch (binary.kind()) {
                case ADD -> "Add";
                case SUB -> "Sub";
                case MUL -> "Mul";
                case DIV -> "Div";
                case MOD -> "Mod";
                case MIN -> "Min";
                case MAX -> "Max";
                case EQUAL -> "Equal";
                case LESS -> "Less";
                case LESS_EQUAL -> "LessOrEqual";
                case GREATER -> "Greater";
                case GREATER_EQUAL -> "GreaterOrEqual";
                case AND -> "BitwiseAnd";
                case OR -> "BitwiseOr";
                case XOR -> "BitwiseXor";
                case SHIFT_LEFT, SHIFT_RIGHT -> {
                    proto.addAttribute(AttributeProto.newBuilder().setName("direction").setType(AttributeType.STRING)
                            .setS(ByteString.copyFromUtf8(binary.kind() == IndexOperation.UnsignedKind.SHIFT_LEFT ? "LEFT" : "RIGHT")));
                    yield "BitShift";
                }
            });
        }
        if (primitive.operation() instanceof Operation.RuntimeGridSample sample) {
            require(opset >= 20, "Runtime-rank GridSample requires opset 20 or later");
            var data = graph.value(node.inputs().getFirst()).descriptor();
            var grid = graph.value(node.inputs().getLast()).descriptor();
            require(OnnxGridImage.gridType(data.dataType(), opset >= 22) || data.dataType().isIntegral() || data.dataType().isBoolean(),
                    "Unsupported GridSample data dtype in opset " + opset + ": " + data.dataType());
            require(OnnxGridImage.gridType(grid.dataType(), opset >= 22),
                    "Unsupported GridSample grid dtype in opset " + opset + ": " + grid.dataType());
            return OnnxNativeGridSample.write(proto, sample.mode().name(), sample.padding().name(), sample.alignCorners());
        }
        if (primitive.operation() instanceof Operation.RuntimeGridSampleVjp vjp) {
            var formals = node.inputs().stream().map(id -> Tensor.input(graph.value(id).descriptor())).toList();
            var values = GridSampleOps.portableVjp(formals.getFirst(), formals.get(1), formals.getLast(), vjp.sampling());
            var wire = compositionValues(values, formals, proto.getInputList(), taken, output, opset);
            output.addNode(alias(wire.get(1), proto.getOutput(1), graph.value(node.outputs().get(1)).descriptor()));
            return alias(wire.getFirst(), proto.getOutput(0), graph.value(node.outputs().getFirst()).descriptor());
        }
        if (primitive.operation() instanceof LinearOperation.Fourier fft) {
            var descriptor = graph.value(node.inputs().getFirst()).descriptor();
            if (fft.inverse() && fft.onesided()) {
                // Some consumers assemble a complex value before IRFFT, so an ignored imaginary NaN can taint its real part.
                var input = Tensor.input(descriptor);
                var bins = Tensor.iota(Shape.of(fft.length() / 2 + 1), 0, DataType.INT64);
                var selfConjugate = bins.equalTo(Tensor.scalar(ScalarValue.int64(0)));
                if (fft.length() % 2 == 0)
                    selfConjugate = selfConjugate.logicalOr(bins.equalTo(Tensor.scalar(ScalarValue.int64(fft.length() / 2))));
                var imaginary = Tensor.iota(Shape.of(2), 0, DataType.INT64).cast(DataType.BOOL);
                var clean = Tensor.where(selfConjugate.expandDims(-1).logicalAnd(imaginary),
                        Tensor.scalar(ScalarValue.float64(0)), input);
                proto.setInput(0, compositionValue(clean, List.of(input), proto.getInputList(), taken, output, opset));
                proto.addInput(scalar(output, taken, "dft_length", ScalarValue.int64(fft.length())));
            }
            proto.setOpType("DFT").addAttribute(integer("inverse", fft.inverse() ? 1 : 0))
                    .addAttribute(integer("onesided", fft.onesided() ? 1 : 0));
            if (opset < 20) proto.addAttribute(axis(descriptor.shape().rank() - 2));
            return proto;
        }
        if (primitive.operation() instanceof LinearOperation linear)
            return linear(linear, proto, node, graph, taken, output);
        if (primitive.operation() instanceof SpatialOperation.DescriptorPool pool)
            return descriptorPool(proto, node, graph, names, output, taken, pool, false);
        if (primitive.operation() instanceof SpatialOperation.IndexedMaxPool pool)
            return descriptorPool(proto, node, graph, names, output, taken, pool.window(), pool.columnMajor());
        if (primitive.operation() instanceof SpatialOperation.MaxUnpool pool)
            return maxUnpool(proto, node, graph, names, output, taken, pool);
        var order = OnnxOrderingExport.convert(primitive.operation(), node, graph, taken, output, proto, opset);
        if (order != null) return order;
        var recurrent = OnnxNativeRecurrentExport.convert(primitive.operation(), node, graph, taken, output, proto, opset);
        if (recurrent != null) return recurrent;
        var neural = OnnxNativeNeuralExport.convert(primitive.operation(), node, graph, taken, output, proto, opset);
        if (neural != null) return neural;
        var window = OnnxNativeWindowExport.convert(primitive.operation(), node, graph, taken, output, proto, opset,
                shape -> shapeInput(shape, graph, names, output, taken, node));
        if (window != null) return window;
        if (convolutionAdjoint(primitive.operation())) {
            var first = Tensor.input(graph.value(node.inputs().getFirst()).descriptor());
            var second = Tensor.input(graph.value(node.inputs().get(1)).descriptor());
            var target = graph.value(node.outputs().getFirst()).descriptor();
            var sizes = Tensor.input(DataType.INT64, Shape.of(target.shape().rank()));
            var value = ConvolutionOps.adjointComposition((SpatialOperation) primitive.operation(), first, second, sizes);
            var result = compositionValue(value, List.of(first, second, sizes),
                    List.of(proto.getInput(0), proto.getInput(1), shapeInput(target.shape(), graph, names, output, taken, node)),
                    taken, output, opset);
            return proto.clearInput().setOpType("Identity").addInput(result);
        }
        if (primitive.operation() instanceof ReductionOperation.CumSum prefix)
            return cumulative(proto.addInput(scalar(output, taken, "cum_axis", ScalarValue.int64(prefix.axis()))),
                    false, prefix.exclusive(), prefix.reverse());
        if (primitive.operation() instanceof ReductionOperation.CumProd prefix)
            return cumulative(proto.addInput(scalar(output, taken, "cum_axis", ScalarValue.int64(prefix.axis()))),
                    true, prefix.exclusive(), prefix.reverse());
        if (primitive.operation() instanceof Operation.CumulativeWithAxis prefix) {
            String axis = unique(taken, "cum_axis");
            output.addNode(NodeProto.newBuilder().setOpType("Squeeze").addInput(proto.getInput(1))
                    .addInput(integers(output, taken, node, new long[]{0})).addOutput(axis));
            return cumulative(proto.setInput(1, axis), prefix.product(), prefix.exclusive(), prefix.reverse());
        }
        if (primitive.operation() instanceof IndexOperation.DescriptorRange range) {
            var type = graph.value(node.inputs().getFirst()).descriptor().dataType();
            var step = type == DataType.INT64 ? ScalarValue.int64(range.step()) : ScalarValue.int32((int) range.step());
            return proto.setOpType("Range").addInput(scalar(output, taken, "range_step_" + node.id().value(), step));
        }
        if (primitive.operation() instanceof Operation.IotaFromSize) {
            String prefix = "range_" + node.id().value();
            var formal = Tensor.input(graph.value(node.inputs().getFirst()).descriptor());
            var size = compositionValue(RuntimeShapeOps.checkedIotaLength(formal.squeeze(0)),
                    List.of(formal), proto.getInputList(), taken, output, opset);
            return proto.setOpType("Range").clearInput()
                    .addInput(scalar(output, taken, prefix, ScalarValue.int64(0)))
                    .addInput(size).addInput(scalar(output, taken, prefix, ScalarValue.int64(1)));
        }
        if (primitive.operation() instanceof IndexOperation.OneHot oneHot) {
            var indices = Tensor.input(graph.value(node.inputs().getFirst()).descriptor());
            return composition(IndexOps.oneHotByComparison(indices, oneHot.depth()), List.of(indices), proto, taken, output, opset);
        }
        if (primitive.operation() instanceof IndexOperation.Iota iota) {
            var shape = iota.shape();
            int axis = shape.normalizeAxis(iota.axis());
            boolean wide = iota.dataType() == DataType.INT64;
            String prefix = "range_" + node.id().value();
            String zero = scalar(output, taken, prefix, ScalarValue.zero(iota.dataType()));
            String one = scalar(output, taken, prefix, ScalarValue.one(iota.dataType()));
            String limit;
            if (shape.dimension(axis) instanceof StaticDimension fixed) {
                limit = scalar(output, taken, prefix,
                        wide ? ScalarValue.int64(fixed.size()) : ScalarValue.int32(Math.toIntExact(fixed.size())));
            } else {
                require(wide, "Symbolic Range export requires INT64");
                var extent = shapeInput(List.of(shape.dimension(axis)), graph, names, output, taken, node);
                limit = unique(taken, prefix);
                output.addNode(NodeProto.newBuilder().setOpType("Squeeze").addInput(extent)
                        .addInput(integers(output, taken, node, new long[]{0})).addOutput(limit));
            }
            proto.setOpType("Range").addInput(zero).addInput(limit).addInput(one);
            if (shape.rank() == 1) return proto;
            var wire = new ShapeInputs(graph, names, output, taken, node.inputs(), node.id().value());
            var range = wire.operation(proto.clone().clearOutput());
            var axes = new long[shape.rank() - 1];
            for (int i = 0, next = 0; i < shape.rank(); i++) if (i != axis) axes[next++] = i;
            var aligned = wire.operation("Unsqueeze", range, integers(output, taken, node, axes));
            return proto.clearInput().setOpType("Expand").addInput(aligned)
                    .addInput(shapeInput(shape, graph, names, output, taken, node));
        }
        require(node.outputs().size() == 1, "Expected one output");
        if (primitive.operation() instanceof IndexOperation.Stack stack) {
            int axis = graph.value(node.outputs().getFirst()).descriptor().shape().normalizeAxis(stack.axis());
            String axes = integers(output, taken, node, new long[]{axis});
            if (proto.getInputCount() == 1) return proto.setOpType("Unsqueeze").addInput(axes);
            for (int i = 0; i < proto.getInputCount(); i++) {
                String expanded = unique(taken, "stack_input");
                output.addNode(NodeProto.newBuilder().setOpType("Unsqueeze").addInput(proto.getInput(i))
                        .addInput(axes).addOutput(expanded));
                proto.setInput(i, expanded);
            }
            return proto.setOpType("Concat").addAttribute(axis(axis));
        }
        if (primitive.operation() instanceof ElementwiseOperation.NotEqualTo) {
            String equal = unique(taken, "equal");
            output.addNode(proto.clone().setOpType("Equal").setOutput(0, equal));
            return proto.setOpType("Not").clearInput().addInput(equal);
        }
        if (primitive.operation() instanceof Operation.Full full) {
            return proto.setOpType("ConstantOfShape").addInput(shapeInput(full.shape(), graph, names, output, taken, node))
                    .addAttribute(fillValue(full.value()));
        }
        if (primitive.operation() instanceof Operation.FullFromShape full)
            return proto.setOpType("ConstantOfShape").addAttribute(fillValue(full.value()));
        if (primitive.operation() instanceof Operation.ExpandFromShape) return proto.setOpType("Expand");
        if (primitive.operation() instanceof Operation.ReshapeFromShape reshape)
            return proto.setOpType("Reshape").addAttribute(integer("allowzero", reshape.allowZero() ? 1 : 0));
        if (primitive.operation() instanceof Operation.ShapeTransformFrom transform)
            return proto.setOpType(switch (transform.kind()) {
                case TILE -> "Tile";
                case SQUEEZE, SQUEEZE_ALL -> "Squeeze";
                case UNSQUEEZE -> "Unsqueeze";
            });
        if (primitive.operation() instanceof Operation.PadFromSizes pad) {
            if (pad.mode() == IndexOperation.PadMode.CONSTANT) {
                String fill = proto.getInput(1);
                proto.setInput(1, proto.getInput(2)).setInput(2, fill);
            } else if (pad.hasAxes()) {
                String axes = proto.getInput(2);
                proto.setInput(2, "").addInput(axes);
            }
            return proto.setOpType("Pad").addAttribute(padMode(pad.mode()));
        }
        if (primitive.operation() instanceof IndexOperation.BoundaryPad pad) {
            var widths = java.util.stream.Stream.concat(pad.before().stream(), pad.after().stream())
                    .mapToLong(Long::longValue).toArray();
            String pads = integers(output, taken, node, widths);
            if (pad.mode() == IndexOperation.PadMode.CONSTANT) {
                String fill = proto.getInput(1);
                proto.setInput(1, pads).addInput(fill);
            } else proto.addInput(pads);
            return proto.setOpType("Pad").addAttribute(padMode(pad.mode()));
        }
        if (primitive.operation() instanceof IndexOperation.TupleWidth width) {
            var input = Tensor.input(graph.value(node.inputs().getFirst()).descriptor());
            return composition(RuntimeShapeOps.tupleWidthByReshape(input, width.width()), List.of(input), proto, taken, output, opset);
        }
        if (primitive.operation() instanceof IndexOperation.ReverseSequence reverse) {
            var shape = graph.value(node.inputs().getFirst()).descriptor().shape();
            int batch = shape.normalizeAxis(reverse.batchAxis()), time = shape.normalizeAxis(reverse.timeAxis());
            var data = Tensor.input(graph.value(node.inputs().getFirst()).descriptor());
            var lengths = Tensor.input(graph.value(node.inputs().get(1)).descriptor());
            var checked = IndexOps.checkedReverseLengths(data, lengths, batch, time);
            proto.setInput(1, compositionValue(checked, List.of(data, lengths), proto.getInputList(), taken, output, opset));
            proto.setOpType("ReverseSequence");
            if (batch < 2 && time < 2)
                return proto.addAttribute(integer("batch_axis", batch)).addAttribute(integer("time_axis", time));
            var permutation = new ArrayList<Long>(shape.rank());
            permutation.add((long) batch);
            permutation.add((long) time);
            for (int i = 0; i < shape.rank(); i++) if (i != batch && i != time) permutation.add((long) i);
            String ordered = unique(taken, "reverse_input"), reversed = unique(taken, "reverse_output");
            output.addNode(NodeProto.newBuilder().setOpType("Transpose").addInput(proto.getInput(0))
                    .addOutput(ordered).addAttribute(permutation(permutation)));
            output.addNode(proto.clone().setInput(0, ordered).setOutput(0, reversed)
                    .addAttribute(integer("batch_axis", 0)).addAttribute(integer("time_axis", 1)));
            var inverse = new Long[shape.rank()];
            for (int i = 0; i < inverse.length; i++) inverse[permutation.get(i).intValue()] = (long) i;
            return NodeProto.newBuilder().setOpType("Transpose").addInput(reversed)
                    .addOutput(proto.getOutput(0)).addAttribute(permutation(List.of(inverse)));
        }
        if (primitive.operation() instanceof Operation.SliceFromBounds slice) {
            if (!slice.hasAxes() && slice.hasSteps()) {
                String steps = proto.getInput(3);
                proto.setInput(3, "").addInput(steps);
            }
            return proto.setOpType("Slice");
        }
        if (primitive.operation() instanceof Operation.SliceByDescriptor slice) {
            if (!slice.hasBoundOperands()) {
                proto.addInput(integers(output, taken, node, slice.axes().stream().mapToLong(a -> a.start().offset()).toArray()));
                proto.addInput(integers(output, taken, node, slice.axes().stream().mapToLong(a -> a.end().offset()).toArray()));
            }
            proto.addInput(integers(output, taken, node, slice.axes().stream().mapToLong(Operation.SliceAxis::axis).toArray()));
            proto.addInput(integers(output, taken, node, slice.axes().stream().mapToLong(Operation.SliceAxis::step).toArray()));
            return proto.setOpType("Slice");
        }
        if (primitive.operation() instanceof Operation.SumToShape sum)
            return sumToShape(proto, sum.targetShape(), node, graph, names, output, taken, opset);
        if (primitive.operation() instanceof Operation.SumWithAxes sum) {
            return proto.setOpType("ReduceSum").addAttribute(integer("keepdims", sum.keepDimensions() ? 1 : 0))
                    .addAttribute(integer("noop_with_empty_axes", sum.noopWithEmptyAxes() ? 1 : 0));
        }
        if (primitive.operation() instanceof Operation.ReduceWithAxes reduce) {
            proto.setOpType(OnnxReduction.name(reduce.kind()))
                    .addAttribute(integer("keepdims", reduce.keepDimensions() ? 1 : 0))
                    .addAttribute(integer("noop_with_empty_axes", reduce.noopWithEmptyAxes() ? 1 : 0));
            return reductionType(proto, graph.value(node.inputs().getFirst()).descriptor().dataType(), output, taken);
        }
        if (primitive.operation() instanceof ReductionOperation reduction
                && (reduction instanceof ReductionOperation.Variance || reduction instanceof ReductionOperation.StandardDeviation)) {
            var input = Tensor.input(graph.value(node.inputs().getFirst()).descriptor());
            return composition(ReductionOps.varianceComposition(input, reduction),
                    List.of(input), proto, taken, output, opset);
        }
        if (primitive.operation() instanceof ReductionOperation reduction
                && (reduction instanceof ReductionOperation.MaskedSum || reduction instanceof ReductionOperation.MaskedMean)) {
            var formals = node.inputs().stream().map(id -> Tensor.input(graph.value(id).descriptor())).toList();
            require(!(reduction instanceof ReductionOperation.MaskedSum && OnnxTensor.nativeFloat8(formals.getFirst().descriptor().dataType())),
                    "Standard ReduceSum does not admit native FLOAT8 accumulation");
            return composition(ReductionOps.maskedComposition(formals.getFirst(), formals.getLast(), reduction),
                    formals, proto, taken, output, opset);
        }
        if (primitive.operation() instanceof ElementwiseOperation.Log1p || primitive.operation() instanceof ElementwiseOperation.Expm1) {
            var input = Tensor.input(graph.value(node.inputs().getFirst()).descriptor());
            var value = primitive.operation() instanceof ElementwiseOperation.Log1p
                    ? UnaryOps.log1pComposition(input) : UnaryOps.expm1Composition(input);
            return composition(value, List.of(input), proto, taken, output, opset);
        }
        if (primitive.operation() instanceof ElementwiseOperation.IsFinite) {
            var input = Tensor.input(graph.value(node.inputs().getFirst()).descriptor());
            return composition(UnaryOps.isFiniteComposition(input), List.of(input), proto, taken, output, opset);
        }
        var reduction = Reduction.of(primitive.operation());
        if (reduction != null) {
            var inputType = graph.value(node.inputs().getFirst()).descriptor().dataType();
            String axesKind = inputType.isIntegral() && reduction.kind().equals("ReduceLogSum") ? "ReduceSum" : reduction.kind();
            proto.addAttribute(integer("keepdims", reduction.keep() ? 1 : 0));
            if (OnnxReduction.axesInput(axesKind, opset)) {
                if (reduction.axes().isEmpty()) proto.addAttribute(integer("noop_with_empty_axes", 1));
                else proto.addInput(integers(output, taken, node, reduction.axes().stream().mapToLong(Integer::longValue).toArray()));
            } else {
                var axes = AttributeProto.newBuilder().setName("axes").setType(AttributeType.INTS);
                for (int axis : reduction.axes()) axes.addInts(axis);
                proto.addAttribute(axes);
            }
            return reductionType(proto.setOpType(reduction.kind()), inputType, output, taken);
        }
        if (primitive.operation() instanceof ElementwiseOperation.Rsqrt) {
            String root = unique(taken, "sqrt");
            output.addNode(NodeProto.newBuilder().setOpType("Sqrt").addInput(proto.getInput(0)).addOutput(root));
            return proto.setInput(0, root).setOpType("Reciprocal");
        }
        if (primitive.operation() instanceof ElementwiseOperation.Clamp clamp) {
            var descriptor = graph.value(node.inputs().getFirst()).descriptor();
            if (OnnxTensor.nativeFloat8(descriptor.dataType())) {
                var input = Tensor.input(descriptor);
                var lower = Tensor.scalar(CastValueConversions.convert(clamp.minValue(), DataType.FLOAT32));
                var upper = Tensor.scalar(CastValueConversions.convert(clamp.maxValue(), DataType.FLOAT32));
                var wide = ScalarOps.clip(input.cast(DataType.FLOAT32), lower, upper);
                return composition(wide.cast(descriptor.dataType()), List.of(input), proto, taken, output, opset);
            }
            return proto.setOpType("Clip")
                    .addInput(scalar(output, taken, "clip_lower", clamp.minValue()))
                    .addInput(scalar(output, taken, "clip_upper", clamp.maxValue()));
        }
        String kind = switch (primitive.operation()) {
            case Operation.Add ignored -> "Add";
            case Operation.Sub ignored -> "Sub";
            case Operation.Mul ignored -> "Mul";
            case Operation.Div ignored -> "Div";
            case Operation.Neg ignored -> "Neg";
            case Operation.Exp ignored -> "Exp";
            case Operation.Log ignored -> "Log";
            case Operation.Sqrt ignored -> "Sqrt";
            case Operation.Reciprocal ignored -> "Reciprocal";
            case Operation.Cast cast -> {
                proto.addAttribute(integer("to", OnnxTensor.of(cast.targetDataType()).number));
                if (OnnxTensor.nativeFloat8(cast.targetDataType())) proto.addAttribute(integer("saturate", 0));
                yield "Cast";
            }
            case ElementwiseOperation.Abs ignored -> "Abs";
            case ElementwiseOperation.Floor ignored -> "Floor";
            case ElementwiseOperation.Ceil ignored -> "Ceil";
            case ElementwiseOperation.Sign ignored -> "Sign";
            case ElementwiseOperation.Pow ignored -> "Pow";
            case ElementwiseOperation.ScalarPow pow -> {
                proto.addInput(scalar(output, taken, "scalar_" + node.id().value(), pow.value()));
                yield "Pow";
            }
            case ElementwiseOperation.Sin ignored -> "Sin";
            case ElementwiseOperation.Cos ignored -> "Cos";
            case ElementwiseOperation.FloatUnary math -> switch (math) {
                case ACOS -> "Acos";
                case ACOSH -> "Acosh";
                case ASIN -> "Asin";
                case ASINH -> "Asinh";
                case ATAN -> "Atan";
                case ATANH -> "Atanh";
                case COSH -> "Cosh";
                case SINH -> "Sinh";
                case TAN -> "Tan";
                case ROUND -> "Round";
            };
            case ElementwiseOperation.Bitwise bitwise -> switch (bitwise) {
                case AND -> "BitwiseAnd";
                case OR -> "BitwiseOr";
                case XOR -> "BitwiseXor";
                case NOT -> "BitwiseNot";
            };
            case ElementwiseOperation.BitCast cast -> {
                proto.addAttribute(integer("to", OnnxTensor.of(cast.targetDataType()).number));
                yield "BitCast";
            }
            case ElementwiseOperation.NumericBinary binary -> switch (binary) {
                case TRUNCATE_DIVIDE -> "Div";
                case POWER -> "Pow";
                case MOD -> "Mod";
                case FMOD -> {
                    proto.addAttribute(integer("fmod", 1));
                    yield "Mod";
                }
                case SHIFT_LEFT, SHIFT_RIGHT -> {
                    proto.addAttribute(AttributeProto.newBuilder().setName("direction").setType(AttributeType.STRING)
                            .setS(ByteString.copyFromUtf8(binary == ElementwiseOperation.NumericBinary.SHIFT_LEFT ? "LEFT" : "RIGHT")));
                    yield "BitShift";
                }
            };
            case ElementwiseOperation.IsNaN ignored -> "IsNaN";
            case ElementwiseOperation.IsInf ignored -> "IsInf";
            case ElementwiseOperation.Erf ignored -> "Erf";
            case ElementwiseOperation.Sigmoid ignored -> "Sigmoid";
            case ElementwiseOperation.Tanh ignored -> "Tanh";
            case ElementwiseOperation.Relu ignored -> "Relu";
            case ElementwiseOperation.Gelu ignored -> "Gelu";
            case ElementwiseOperation.GeluTanhApproximation ignored -> {
                proto.addAttribute(AttributeProto.newBuilder().setName("approximate").setType(AttributeType.STRING)
                        .setS(ByteString.copyFromUtf8("tanh")));
                yield "Gelu";
            }
            case ElementwiseOperation.Silu ignored -> "Swish";
            case ElementwiseOperation.EqualTo ignored -> "Equal";
            case ElementwiseOperation.LessThan ignored -> "Less";
            case ElementwiseOperation.GreaterThan ignored -> "Greater";
            case ElementwiseOperation.LessOrEqual ignored -> "LessOrEqual";
            case ElementwiseOperation.GreaterOrEqual ignored -> "GreaterOrEqual";
            case ElementwiseOperation.LogicalAnd ignored -> "And";
            case ElementwiseOperation.LogicalOr ignored -> "Or";
            case ElementwiseOperation.LogicalNot ignored -> "Not";
            case ElementwiseOperation.Where ignored -> "Where";
            case ElementwiseOperation.Minimum ignored -> "Min";
            case ElementwiseOperation.Maximum ignored -> "Max";
            case ElementwiseOperation.ScalarMinimum min -> {
                proto.addInput(scalar(output, taken, "scalar_" + node.id().value(), min.value()));
                yield "Min";
            }
            case ElementwiseOperation.ScalarMaximum max -> {
                proto.addInput(scalar(output, taken, "scalar_" + node.id().value(), max.value()));
                yield "Max";
            }
            case NeuralOperation.Softmax softmax -> {
                proto.addAttribute(axis(softmax.axis()));
                yield "Softmax";
            }
            case NeuralOperation.LogSoftmax softmax -> {
                proto.addAttribute(axis(softmax.axis()));
                yield "LogSoftmax";
            }
            case IndexOperation.ShapeOf shape -> {
                proto.addAttribute(integer("start", shape.start())).addAttribute(integer("end", shape.end()));
                yield "Shape";
            }
            case IndexOperation.Gather gather -> {
                proto.addAttribute(axis(gather.axis()));
                if (gatherFromVector(graph.value(node.inputs().getFirst()).descriptor())) {
                    // Unlike an empty trailing slice, a vector has no other axes that can
                    // suppress an invalid read. Only translate the native no-negative-index rule.
                    if (!booleanIndices.get(node.inputs().get(1).value()))
                        strictWideIndices(proto, node, graph, taken, output, opset);
                } else {
                    checkAxisIndices(gather.axis(), proto, node, graph, names, output, taken, opset);
                }
                yield "Gather";
            }
            case IndexOperation.GatherElements gather -> {
                proto.addAttribute(axis(gather.axis()));
                checkAxisIndices(gather.axis(), proto, node, graph, names, output, taken, opset);
                yield "GatherElements";
            }
            case IndexOperation.GatherNd gather -> {
                if (gather.batchDimensions() != 0) proto.addAttribute(integer("batch_dims", gather.batchDimensions()));
                strictWideIndices(proto, node, graph, taken, output, opset);
                yield "GatherND";
            }
            case IndexOperation.ScatterElements scatter -> {
                proto.addAttribute(axis(scatter.axis()));
                if (scatter.reduction() == ScatterReduction.NONE)
                    checkScatterReplacement(proto, node, graph, taken, output, opset,
                            (data, indices) -> IndexOps.checkedScatterElementsReplacementTarget(data, indices, scatter.axis()));
                strictWideIndices(proto, node, graph, taken, output, opset);
                scatterReduction(proto, scatter.reduction());
                yield "ScatterElements";
            }
            case IndexOperation.ScatterNd scatter -> {
                if (scatter.reduction() == ScatterReduction.NONE)
                    checkScatterReplacement(proto, node, graph, taken, output, opset, IndexOps::checkedScatterNdReplacementTarget);
                strictWideIndices(proto, node, graph, taken, output, opset);
                scatterReduction(proto, scatter.reduction());
                yield "ScatterND";
            }
            case IndexOperation.Tile tile -> {
                proto.addInput(integers(output, taken, node, tile.repeats().stream().mapToLong(Long::longValue).toArray()));
                yield "Tile";
            }
            case IndexOperation.Select select -> {
                proto.addAttribute(axis(select.axis()));
                proto.addInput(scalar(output, taken, "index_" + node.id().value(), ScalarValue.int64(select.index())));
                yield "Gather";
            }
            case SpatialOperation.Conv2d conv -> {
                OnnxSpatial.write(proto, conv.geometry());
                yield "Conv";
            }
            case SpatialOperation.Conv3d conv -> {
                OnnxSpatial.write(proto, conv.geometry());
                yield "Conv";
            }
            case SpatialOperation.SameConvolution conv -> {
                OnnxSpatial.write(proto, conv);
                yield "Conv";
            }
            case SpatialOperation.Convolution convolution -> {
                OnnxSpatial.write(proto, convolution);
                yield "Conv";
            }
            case SpatialOperation.TransposedConvolution convolution -> {
                OnnxTransposedConvolution.write(proto, convolution);
                yield "ConvTranspose";
            }
            case SpatialOperation.MaxPool2d pool ->
                    nativePool(proto, node, graph, names, output, taken, opset, OnnxSpatial.geometry(pool.geometry()));
            case SpatialOperation.MaxPool3d pool ->
                    nativePool(proto, node, graph, names, output, taken, opset, OnnxSpatial.geometry(pool.geometry()));
            case SpatialOperation.AveragePool2d pool ->
                    nativePool(proto, node, graph, names, output, taken, opset, OnnxSpatial.geometry(pool.geometry()));
            case SpatialOperation.AveragePool3d pool ->
                    nativePool(proto, node, graph, names, output, taken, opset, OnnxSpatial.geometry(pool.geometry()));
            case Operation.ExpandDims expand -> {
                proto.addInput(integers(output, taken, node, new long[] {expand.axis()}));
                yield "Unsqueeze";
            }
            case Operation.Expand expand -> {
                proto.addInput(shapeInput(expand.targetShape(), graph, names, output, taken, node));
                yield "Expand";
            }
            case Operation.Squeeze squeeze -> {
                proto.addInput(integers(output, taken, node, new long[] {squeeze.axis()}));
                yield "Squeeze";
            }
            case Operation.Reshape reshape -> {
                proto.addInput(shapeInput(reshape.targetShape(), graph, names, output, taken, node));
                proto.addAttribute(integer("allowzero", 1));
                yield "Reshape";
            }
            case IndexOperation.ReshapeChecked reshape -> {
                var requested = new ArrayList<>(reshape.targetShape().dimensions());
                requested.set(reshape.inferredAxis(), null);
                proto.addInput(shapeInput(requested, graph, names, output, taken, node));
                proto.addAttribute(integer("allowzero", 1));
                yield "Reshape";
            }
            case IndexOperation.Pad pad -> {
                var widths = java.util.stream.Stream.concat(pad.before().stream(), pad.after().stream())
                        .mapToLong(Long::longValue).toArray();
                proto.addInput(integers(output, taken, node, widths));
                if (!pad.constantValue().equals(ScalarValue.zero(pad.constantValue().dataType()))) {
                    var format = OnnxTensor.of(graph.value(node.inputs().getFirst()).descriptor());
                    proto.addInput(scalar(output, taken, "pad_" + node.id().value(), format, pad.constantValue()));
                }
                yield "Pad";
            }
            case IndexOperation.Contiguous ignored -> {
                var format = OnnxTensor.of(graph.value(node.outputs().getFirst()).descriptor());
                if (!OnnxNumericFormats.packedSix(format.encodedDataType)) yield "Identity";
                proto.addAttribute(integer("to", format.number));
                yield "Cast";
            }
            case IndexOperation.Concat concat -> {
                proto.addAttribute(axis(concat.axis()));
                yield "Concat";
            }
            case IndexOperation.Crop crop -> {
                var prefix = crop.prefixShape();
                var target = crop.targetShape();
                if (target.rank() == 0) yield "Identity";
                var ends = new ArrayList<Dimension>(target.rank());
                var source = graph.value(node.inputs().getFirst()).descriptor().shape();
                boolean check = false;
                for (int axis = 0; axis < target.rank(); axis++) {
                    var end = DimensionExpressions.add(prefix.dimension(axis), target.dimension(axis));
                    var extent = source.dimension(axis);
                    ends.add(end);
                    check |= !end.equals(extent) && !(end.isStatic() && extent.isStatic());
                }
                proto.addInput(shapeInput(prefix, graph, names, output, taken, node));
                var end = shapeInput(ends, graph, names, output, taken, node);
                if (check) {
                    var wire = new ShapeInputs(graph, names, output, taken, node.inputs(), node.id().value());
                    var capacity = wire.operation(NodeProto.newBuilder().setOpType("Shape").addInput(proto.getInput(0)));
                    end = wire.operation("Add", end, nonnegativeCheck(wire.operation("Sub", capacity, end), wire));
                }
                proto.addInput(end);
                yield "Slice";
            }
            case IndexOperation.Slice sliced -> {
                var slice = sliced.slice();
                if (slice.axes().isEmpty()) yield "Identity";
                var descriptor = graph.value(node.inputs().getFirst()).descriptor();
                var source = descriptor.shape();
                boolean check = false;
                long[] ends = new long[slice.axes().size()];
                for (int i = 0; i < ends.length; i++) {
                    int axis = slice.axes().get(i);
                    long step = slice.steps().get(i);
                    long start = slice.starts().get(i), length = slice.lengths().get(i);
                    if (length == 0) ends[i] = start;
                    else {
                        check |= !source.isRanked() || !source.dimension(axis).isStatic();
                        long last = Math.addExact(start, Math.multiplyExact(length - 1, step));
                        ends[i] = step > 0 ? last + 1 : last > 0 ? last - 1 : Long.MIN_VALUE;
                    }
                }
                if (check) {
                    var formal = Tensor.input(descriptor);
                    var bounded = IndexOps.checkedSliceOperand(formal, slice);
                    proto.setInput(0, compositionValue(bounded, List.of(formal), proto.getInputList(), taken, output, opset));
                }
                proto.addInput(integers(output, taken, node, slice.starts().stream().mapToLong(Long::longValue).toArray()));
                proto.addInput(integers(output, taken, node, ends));
                proto.addInput(integers(output, taken, node, slice.axes().stream().mapToLong(Integer::longValue).toArray()));
                proto.addInput(integers(output, taken, node, slice.steps().stream().mapToLong(Long::longValue).toArray()));
                yield "Slice";
            }
            case IndexOperation.Permute permute -> {
                if (!permute.axes().equals(List.of(Integer.MIN_VALUE))) {
                    var perm = AttributeProto.newBuilder().setName("perm").setType(AttributeType.INTS);
                    for (int axis : permute.axes()) perm.addInts(axis < 0 ? axis + permute.axes().size() : axis);
                    proto.addAttribute(perm);
                }
                yield "Transpose";
            }
            case ElementwiseOperation.ScalarAdd add -> {
                proto.addInput(scalar(output, taken, "scalar_" + node.id().value(), add.value()));
                yield "Add";
            }
            case ElementwiseOperation.ScalarMul mul -> {
                proto.addInput(scalar(output, taken, "scalar_" + node.id().value(), mul.value()));
                yield "Mul";
            }
            case ElementwiseOperation.ScalarSub sub -> {
                proto.addInput(scalar(output, taken, "scalar_" + node.id().value(), sub.value()));
                yield "Sub";
            }
            case ElementwiseOperation.ScalarDiv div -> {
                proto.addInput(scalar(output, taken, "scalar_" + node.id().value(), div.value()));
                yield "Div";
            }
            case ElementwiseOperation.PositiveIntDivide divide -> {
                var type = graph.value(node.inputs().getFirst()).descriptor().dataType();
                var value = type == DataType.INT64 ? ScalarValue.int64(divide.divisor())
                        : ScalarValue.int32(Math.toIntExact(divide.divisor()));
                proto.addInput(scalar(output, taken, "divisor_" + node.id().value(), value));
                yield "Div";
            }
            default -> throw new IllegalArgumentException("Unsupported Synaptik operation for opset 17");
        };
        var inputType = graph.value(node.inputs().get(firstDataInput)).descriptor().dataType();
        boolean indexed = switch (kind) {
            case "Gather", "GatherElements", "GatherND", "ScatterElements", "ScatterND" -> true;
            default -> false;
        };
        boolean convolution = kind.equals("Conv") || kind.equals("ConvTranspose");
        if (convolution) castOperands(proto, node, graph, output, taken, 0,
                graph.value(node.outputs().getFirst()).descriptor().dataType());
        else if (promoted == null && primitive.operation() != ElementwiseOperation.NumericBinary.POWER)
            for (int i = firstDataInput + 1; i < node.inputs().size(); i++)
                if (!indexed || i != 1) require(inputType == graph.value(node.inputs().get(i)).descriptor().dataType(),
                        "Mixed operand dtypes need an explicit Cast before ONNX export");
        return proto.setOpType(kind);
    }

    private static NodeProto.Builder linear(LinearOperation operation, NodeProto.Builder proto, GraphNode node,
                                            Graph graph, Set<String> taken, GraphProto.Builder output) {
        var left = graph.value(node.inputs().getFirst()).descriptor().shape();
        var type = graph.value(node.outputs().getFirst()).descriptor().dataType();
        if (operation instanceof LinearOperation.Determinant) return proto.setOpType("Det");
        if (operation instanceof LinearOperation.Diagonal diagonal) {
            char[] input = einsumLabels(0, left.rank());
            int first = left.normalizeAxis(diagonal.firstAxis()), second = left.normalizeAxis(diagonal.secondAxis());
            input[second] = input[first];
            var term = new String(input);
            einsumEquation(proto, term + "->" + term.substring(0, second) + term.substring(second + 1));
            if (type != DataType.BOOL) return proto;
            // Einsum has no boolean schema; integer diagonal movement is lossless.
            String source = unique(taken, "diagonal_input"), result = unique(taken, "diagonal_result");
            String target = proto.getOutput(0);
            output.addNode(castNode(proto.getInput(0), source, DataType.INT32));
            output.addNode(proto.setInput(0, source).setOutput(0, result));
            return castNode(result, target, DataType.BOOL);
        }
        castOperands(proto, node, graph, output, taken, 0, type);
        if (operation instanceof LinearOperation.Matmul) return proto.setOpType("MatMul");
        var contract = (LinearOperation.Contract) operation;
        var right = graph.value(node.inputs().get(1)).descriptor().shape();
        char[] l = einsumLabels(0, left.rank()), r = new char[right.rank()];
        var lf = new boolean[left.rank()];
        for (int i = 0; i < contract.leftAxes().size(); i++) {
            int a = left.normalizeAxis(contract.leftAxes().get(i));
            r[right.normalizeAxis(contract.rightAxes().get(i))] = l[a];
            lf[a] = true;
        }
        var result = new StringBuilder();
        for (int i = 0; i < l.length; i++) if (!lf[i]) result.append(l[i]);
        for (int i = 0, next = l.length; i < r.length; i++) {
            if (r[i] == 0) {
                r[i] = einsumLabel(next++);
                result.append(r[i]);
            }
        }
        return einsumEquation(proto, new String(l) + "," + new String(r) + "->" + result);
    }

    private static void castOperands(NodeProto.Builder proto, GraphNode node, Graph graph, GraphProto.Builder output,
                                     Set<String> taken, int firstInput, DataType type) {
        for (int i = firstInput; i < node.inputs().size(); i++) {
            if (graph.value(node.inputs().get(i)).descriptor().dataType() == type) continue;
            String cast = unique(taken, "promoted_operand");
            output.addNode(castNode(proto.getInput(i), cast, type));
            proto.setInput(i, cast);
        }
    }

    private static NodeProto.Builder einsumEquation(NodeProto.Builder proto, String equation) {
        return proto.setOpType("Einsum").addAttribute(AttributeProto.newBuilder().setName("equation")
                .setType(AttributeType.STRING).setS(ByteString.copyFromUtf8(equation)));
    }

    private static char[] einsumLabels(int start, int count) {
        char[] labels = new char[count];
        for (int i = 0; i < count; i++) labels[i] = einsumLabel(start + i);
        return labels;
    }

    private static char einsumLabel(int label) {
        require(label < 52, "Einsum requires at most 52 distinct labels");
        return (char) (label < 26 ? 'a' + label : 'A' + label - 26);
    }

    private static void strictWideIndices(NodeProto.Builder proto, GraphNode node, Graph graph,
                                          Set<String> taken, GraphProto.Builder output, int opset) {
        var indices = Tensor.input(graph.value(node.inputs().get(1)).descriptor());
        proto.setInput(1, compositionValue(IndexOps.nonnegativeOrOutOfBounds(indices),
                List.of(indices), List.of(proto.getInput(1)), taken, output, opset));
    }

    private static void scatterReduction(NodeProto.Builder node, ScatterReduction reduction) {
        if (reduction != ScatterReduction.NONE)
            node.addAttribute(AttributeProto.newBuilder().setName("reduction").setType(AttributeType.STRING)
                    .setS(ByteString.copyFromUtf8(reduction.name().toLowerCase(java.util.Locale.ROOT))));
    }

    private static boolean floatingScatterExtrema(Operation operation, TensorDescriptor type) {
        return type.dataType().isFloating() && switch (operation) {
            case IndexOperation.ScatterElements scatter -> extrema(scatter.reduction());
            case IndexOperation.ScatterNd scatter -> extrema(scatter.reduction());
            default -> false;
        };
    }

    private static boolean extrema(ScatterReduction reduction) {
        return reduction == ScatterReduction.MAX || reduction == ScatterReduction.MIN;
    }

    static AttributeProto.Builder axis(int value) {
        return integer("axis", value);
    }

    static AttributeProto.Builder integer(String name, long value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.INT).setI(value);
    }

    private static AttributeProto.Builder padMode(IndexOperation.PadMode mode) {
        return AttributeProto.newBuilder().setName("mode").setType(AttributeType.STRING)
                .setS(ByteString.copyFromUtf8(mode.name().toLowerCase(java.util.Locale.ROOT)));
    }

    private static AttributeProto.Builder permutation(List<Long> axes) {
        return AttributeProto.newBuilder().setName("perm").setType(AttributeType.INTS).addAllInts(axes);
    }

    private static NodeProto.Builder cumulative(NodeProto.Builder node, boolean product, boolean exclusive, boolean reverse) {
        return node.setOpType(product ? "CumProd" : "CumSum").addAttribute(integer("exclusive", exclusive ? 1 : 0))
                .addAttribute(integer("reverse", reverse ? 1 : 0));
    }

    private static NodeProto.Builder reductionType(NodeProto.Builder reduce, DataType type, GraphProto.Builder out, Set<String> taken) {
        String kind = reduce.getOpType();
        if (!type.isIntegral() || !kind.equals("ReduceLogSum") && !kind.equals("ReduceLogSumExp")) return reduce;
        String result = reduce.getOutput(0);
        String reduced = unique(taken, "integer_reduced"), data = unique(taken, "integer_log_data");
        out.addNode(castNode(reduce.getInput(0), data, DataType.FLOAT64));
        reduce.setInput(0, data).setOutput(0, reduced);
        if (kind.equals("ReduceLogSumExp")) {
            out.addNode(reduce);
            return castNode(reduced, result, type);
        }
        out.addNode(reduce.setOpType("ReduceSum"));
        String logged = unique(taken, "integer_log_value");
        out.addNode(NodeProto.newBuilder().setOpType("Log").addInput(reduced).addOutput(logged));
        return castNode(logged, result, type);
    }

    private static NodeProto.Builder castNode(String input, String output, DataType type) {
        return NodeProto.newBuilder().setOpType("Cast").addInput(input).addOutput(output)
                .addAttribute(integer("to", OnnxTensor.of(type).number));
    }

    private record Reduction(String kind, List<Integer> axes, boolean keep) {
        static Reduction of(Operation operation) {
            return switch (operation) {
                case Operation.Sum(var axes, var keep) -> new Reduction("ReduceSum", axes, keep);
                case ReductionOperation.Mean(var axes, var keep) -> new Reduction("ReduceMean", axes, keep);
                case ReductionOperation.Prod(var axes, var keep) -> new Reduction("ReduceProd", axes, keep);
                case ReductionOperation.Min(var axes, var keep) -> new Reduction("ReduceMin", axes, keep);
                case ReductionOperation.Max(var axes, var keep) -> new Reduction("ReduceMax", axes, keep);
                case ReductionOperation.All(var axes, var keep) -> new Reduction("ReduceMin", axes, keep);
                case ReductionOperation.Any(var axes, var keep) -> new Reduction("ReduceMax", axes, keep);
                case ReductionOperation.LogSumExp(var axes, var keep) -> new Reduction("ReduceLogSumExp", axes, keep);
                case ReductionOperation.L1Norm(var axes, var keep) -> new Reduction("ReduceL1", axes, keep);
                case ReductionOperation.L2Norm(var axes, var keep) -> new Reduction("ReduceL2", axes, keep);
                case ReductionOperation.Reduce(var axes, var kind, var keep) -> new Reduction(OnnxReduction.name(kind), axes, keep);
                default -> null;
            };
        }
    }

    static AttributeProto.Builder fillValue(ScalarValue value) {
        var format = OnnxTensor.of(value.dataType());
        var tensor = TensorProto.newBuilder().setDataType(format.number).addDims(1)
                .setRawData(ByteString.copyFrom(format.scalar(value)));
        return AttributeProto.newBuilder().setName("value").setType(AttributeType.TENSOR).setT(tensor);
    }

    private static NodeProto.Builder maxUnpool(NodeProto.Builder proto, GraphNode node, Graph graph, String[] names,
                                               GraphProto.Builder output, Set<String> taken, SpatialOperation.MaxUnpool pool) {
        OnnxExtraPooling.write(proto, pool);
        proto.setOpType("MaxUnpool");
        if (!pool.explicitShape()) return proto;
        var target = node.inputs().get(2);
        for (var source : graph.nodes().subList(0, node.id().value()).reversed()) {
            if (source.operation() instanceof GraphOperation.Primitive p && p.operation() instanceof Operation.FullFromShape
                    && source.outputs().contains(target)) {
                return proto.setInput(2, names[source.inputs().getFirst().value()]);
            }
        }
        var shape = unique(taken, "unpool_output_shape");
        output.addNode(NodeProto.newBuilder().setOpType("Shape").addInput(proto.getInput(2)).addOutput(shape));
        return proto.setInput(2, shape);
    }

    private static NodeProto.Builder descriptorPool(NodeProto.Builder proto, GraphNode node, Graph graph,
                                                     String[] names, GraphProto.Builder output, Set<String> taken,
                                                     SpatialOperation.DescriptorPool pool, boolean columnMajor) {
        OnnxSpatial.write(proto, pool);
        proto.setOpType(switch (pool.reduction()) {
            case MAX -> "MaxPool";
            case L1 -> "LpPool";
            default -> "AveragePool";
        });
        if (columnMajor) proto.addAttribute(integer("storage_order", 1));
        if (!pool.ceilMode() || pool.padding() == SpatialOperation.PoolPadding.SAME_UPPER
                || pool.padding() == SpatialOperation.PoolPadding.SAME_LOWER) return proto;

        // Some ONNX shape inferencers include a final window starting in right padding.
        // Give that intermediate a fresh name and describe the trimmed public result explicitly.
        var input = graph.value(node.inputs().getFirst()).descriptor().shape();
        var result = graph.value(node.outputs().getFirst()).descriptor().shape();
        var axes = new ArrayList<Long>();
        var ends = new ArrayList<Dimension>();
        for (int i = 0; i < pool.axes().size(); i++) {
            int spatial = i + 2;
            if (SpatialInference.ceilPoolNeedsTrim(pool.axes().get(i), input.dimension(spatial), result.dimension(spatial))) {
                axes.add((long) spatial);
                ends.add(result.dimension(spatial));
            }
        }
        if (axes.isEmpty()) return proto;
        String starts = integers(output, taken, node, new long[axes.size()]);
        String end = shapeInput(ends, graph, names, output, taken, node);
        String axis = integers(output, taken, node, axes.stream().mapToLong(Long::longValue).toArray());
        var slices = new ArrayList<NodeProto.Builder>(proto.getOutputCount());
        for (int i = 0; i < proto.getOutputCount(); i++) {
            String inner = unique(taken, "pool_ceil_untrimmed");
            slices.add(NodeProto.newBuilder().setOpType("Slice").addInput(inner).addInput(starts).addInput(end)
                    .addInput(axis).addOutput(proto.getOutput(i)));
            proto.setOutput(i, inner);
        }
        output.addNode(proto);
        for (int i = 0; i + 1 < slices.size(); i++) output.addNode(slices.get(i));
        return slices.getLast();
    }

    private static String nativePool(NodeProto.Builder proto, GraphNode node, Graph graph, String[] names,
                                     GraphProto.Builder output, Set<String> taken, int opset, SpatialOperation.DescriptorPool pool) {
        boolean maximum = pool.reduction() == SpatialOperation.PoolReduction.MAX;
        if (!maximum || pool.ceilMode()) {
            var input = Tensor.input(graph.value(node.inputs().getFirst()).descriptor());
            var result = graph.value(node.outputs().getFirst()).descriptor().shape();
            var spatial = result.dimensions().subList(2, result.rank());
            var sizes = pool.ceilMode() && spatial.stream().anyMatch(Dimension::isDynamic)
                    ? Tensor.input(DataType.INT64, Shape.of(spatial.size())) : null;
            var pooledInput = maximum ? PoolingOps.completeCeilWindows(input, result, sizes, pool)
                    : PoolingOps.legacyAverageComposition(input, result, sizes, pool);
            if (pooledInput != input) {
                var formals = sizes == null ? List.of(input) : List.of(input, sizes);
                var operands = sizes == null ? proto.getInputList()
                        : List.of(proto.getInput(0), shapeInput(spatial, graph, names, output, taken, node));
                proto.setInput(0, compositionValue(pooledInput, formals, operands, taken, output, opset));
            }
            if (!maximum) return "Identity";
            pool = new SpatialOperation.DescriptorPool(pool.axes(), pool.padding(), false, pool.reduction());
        }
        OnnxSpatial.write(proto, pool);
        return "MaxPool";
    }

    private static NodeProto.Builder prefixUpdate(NodeProto.Builder proto, Shape prefix, GraphNode node, Graph graph,
                                                   String[] names, Set<String> taken, GraphProto.Builder out) {
        String base = proto.getInput(0), update = proto.getInput(1);
        if (prefix.rank() == 0) return proto.clearInput().setOpType("Identity").addInput(update);
        var type = graph.value(node.inputs().getFirst()).descriptor();
        require(indexedStorage(type), "PrefixUpdate requires a dtype supported by both standard Pad and Where");
        var inputShape = type.shape();
        var updateShape = graph.value(node.inputs().getLast()).descriptor().shape();
        var wire = new ShapeInputs(graph, names, out, taken, node.inputs(), node.id().value());
        String extents = updateShape.isFullyStatic() ? shapeInput(updateShape, graph, names, out, taken, node)
                : wire.operation(NodeProto.newBuilder().setOpType("Shape").addInput(update));
        String pads;
        if (inputShape.isFullyStatic() && updateShape.isFullyStatic() && prefix.isFullyStatic()) {
            int rank = prefix.rank();
            var widths = new long[2 * rank];
            for (int i = 0; i < rank; i++) {
                widths[i] = prefix.dimension(i).staticSize().orElseThrow();
                widths[i + rank] = inputShape.dimension(i).staticSize().orElseThrow()
                        - widths[i] - updateShape.dimension(i).staticSize().orElseThrow();
            }
            pads = integers(out, taken, node, widths);
        } else {
            var before = shapeInput(prefix, graph, names, out, taken, node);
            var capacity = wire.operation(NodeProto.newBuilder().setOpType("Shape").addInput(base));
            var after = wire.operation("Sub", wire.operation("Sub", capacity, before), extents);
            // Pad also accepts negative widths. Reject such inputs instead of turning a
            // checked update into a crop, even when the update has no lanes.
            after = wire.operation("Add", after, nonnegativeCheck(after, wire));
            pads = wire.operation("Concat", before, after, axis(0));
        }
        var mask = wire.operation(NodeProto.newBuilder().setOpType("ConstantOfShape").addInput(extents)
                .addAttribute(fillValue(ScalarValue.bool(true))));
        var selected = wire.operation("Pad", mask, pads);
        // Arithmetic blending would lose signed zeros and propagate NaNs from the wrong operand.
        return proto.clearInput().setOpType("Where").addInput(selected).addInput(wire.operation("Pad", update, pads))
                .addInput(base);
    }

    private static boolean gatherFromVector(TensorDescriptor descriptor) {
        return descriptor.shape().isRanked() && descriptor.shape().rank() == 1;
    }

    private static void checkScatterReplacement(NodeProto.Builder proto, GraphNode node, Graph graph,
                                                Set<String> taken, GraphProto.Builder out, int opset,
                                                BiFunction<Tensor, Tensor, Tensor> checkedTarget) {
        var data = Tensor.input(graph.value(node.inputs().getFirst()).descriptor());
        var indices = Tensor.input(graph.value(node.inputs().get(1)).descriptor());
        var target = checkedTarget.apply(data, indices);
        if (target != data) proto.setInput(0, compositionValue(target, List.of(data, indices),
                List.of(proto.getInput(0), proto.getInput(1)), taken, out, opset));
    }

    private static void checkAxisIndices(int axis, NodeProto.Builder proto, GraphNode node, Graph graph,
                                         String[] names, GraphProto.Builder out, Set<String> taken, int opset) {
        var source = Tensor.input(graph.value(node.inputs().getFirst()).descriptor());
        var coordinates = Tensor.input(graph.value(node.inputs().get(1)).descriptor());
        var violation = IndexOps.axisIndexViolation(coordinates, RuntimeShapeOps.extent(source, axis));
        var indexName = proto.getInput(1);
        var invalid = compositionValue(violation, List.of(source, coordinates), List.of(proto.getInput(0), indexName),
                taken, out, opset);
        var wire = new ShapeInputs(graph, names, out, taken, node.inputs(), node.id().value());
        // Reject a one-lane reshape to length two. Keeping this a shape witness avoids
        // injecting an extra data-dependent indexing status into staged shape computations.
        var flag = wire.operation(NodeProto.newBuilder().setOpType("Cast").addInput(invalid)
                .addAttribute(integer("to", OnnxTensor.INT64.number)));
        var length = wire.operation("Add", wire.number(1), flag);
        var checked = wire.operation("Reshape", wire.number(0), length);
        var zero = wire.operation(NodeProto.newBuilder().setOpType("ReduceSum").addInput(checked).addAttribute(integer("keepdims", 0)));
        if (coordinates.descriptor().dataType() == DataType.INT32)
            zero = wire.operation(NodeProto.newBuilder().setOpType("Cast").addInput(zero)
                    .addAttribute(integer("to", OnnxTensor.INT32.number)));
        proto.setInput(1, wire.operation("Add", indexName, zero));
    }

    private static String nonnegativeCheck(String bounds, ShapeInputs wire) {
        var smallest = wire.operation(NodeProto.newBuilder().setOpType("ReduceMin").addInput(bounds));
        var zero = wire.number(0);
        var invalid = wire.operation("Less", smallest, zero);
        return validationZero(invalid, zero, wire);
    }

    private static String validationZero(String invalid, String zero, ShapeInputs wire) {
        // This witness uses a raw wire Gather over [0] so its validation cannot recursively wrap itself.
        var index = wire.operation(NodeProto.newBuilder().setOpType("Cast").addInput(invalid)
                .addAttribute(integer("to", OnnxTensor.INT64.number)));
        return wire.operation("Gather", zero, index);
    }

    private static boolean indexedStorage(TensorDescriptor descriptor) {
        return !OnnxTensor.nativeFloat8(descriptor.dataType())
                && descriptor.narrowInteger().map(format -> format.bitWidth() >= 8).orElse(true)
                && descriptor.encodedDataType().map(format -> format.unsigned()).orElse(true);
    }

    private static TensorDescriptor movementType(Operation operation, GraphNode node, Graph graph) {
        return graph.value((operation instanceof IndexOperation.ShapeOf ? node.inputs() : node.outputs()).getFirst()).descriptor();
    }

    private static int movementOpset(Operation operation, TensorDescriptor type) {
        if (indexedStorage(type)) return 0;
        boolean carrier = switch (operation) {
            case ElementwiseOperation.Where _, IndexOperation.Slice _, IndexOperation.Crop _,
                 Operation.SliceByDescriptor _, Operation.SliceFromBounds _, IndexOperation.PrefixUpdate _,
                 IndexOperation.SliceUpdate _, IndexOperation.Gather _, IndexOperation.GatherElements _,
                 IndexOperation.GatherNd _, IndexOperation.Select _, IndexOperation.Concat _, IndexOperation.Stack _,
                 IndexOperation.Tile _, IndexOperation.ReverseSequence _, IndexOperation.Pad _, IndexOperation.BoundaryPad _,
                 Operation.Expand _, Operation.ExpandFromShape _, IndexOperation.ExpandChecked _, Operation.PadFromSizes _ -> true;
            case IndexOperation.ScatterElements scatter -> scatter.reduction() == ScatterReduction.NONE;
            case IndexOperation.ScatterNd scatter -> scatter.reduction() == ScatterReduction.NONE;
            case Operation.ShapeTransformFrom transform -> transform.kind() == Operation.ShapeTransform.TILE
                    || OnnxNumericFormats.packedSix(type.encodedDataType().orElse(null));
            case Operation.Reshape _, IndexOperation.ReshapeChecked _, Operation.ReshapeFromShape _, IndexOperation.Permute _,
                 Operation.ExpandDims _, Operation.Squeeze _, IndexOperation.ShapeOf _ ->
                    OnnxNumericFormats.packedSix(type.encodedDataType().orElse(null));
            default -> false;
        };
        if (!carrier) return 0;
        if (OnnxTensor.nativeFloat8(type.dataType())) return 26;
        var format = type.encodedDataType().orElse(null);
        if (format == null) return type.narrowInteger().orElseThrow().bitWidth() == 2 ? 25 : 21;
        if (format.bitWidth() == 8) return 26;
        return OnnxNumericFormats.castOpset(format);
    }

    private static NodeProto.Builder logicalMovement(Operation operation, TensorDescriptor type, GraphNode node, Graph graph,
                                                     NodeProto.Builder proto, Set<String> taken, GraphProto.Builder output, int opset) {
        var target = OnnxTensor.of(type);
        var format = target.encodedDataType;
        boolean raw = OnnxTensor.nativeFloat8(type.dataType()) || format != null && format.bitWidth() == 8;
        // FP8 may have distinct NaN payloads. The finite FP4/FP6 codes (including signed zero)
        // and small integers instead round trip exactly through a type admitted by Slice/Where/ScatterND.
        var carrier = raw ? OnnxTensor.UINT8 : format != null ? OnnxTensor.FLOAT32 : OnnxTensor.INT32;
        String conversion = raw ? "BitCast" : "Cast";
        int arity = node.inputs().size() + (operation instanceof IndexOperation.Pad ? 1 : 0);
        var formals = new ArrayList<Tensor>(arity);
        var operands = new ArrayList<String>(arity);
        for (int i = 0; i < node.inputs().size(); i++) {
            var input = graph.value(node.inputs().get(i)).descriptor();
            String name = proto.getInput(i);
            if (input.hasSameElementType(type)) {
                input = carrier.descriptor(input.shape());
                name = movementCarrier(name, carrier, conversion, taken, output);
            }
            formals.add(Tensor.input(input));
            operands.add(name);
        }
        if (operation instanceof IndexOperation.Pad pad) {
            // The native scalar is operation metadata; serialize its exact logical bits before converting to the carrier.
            var fill = scalar(output, taken, "pad_fill", target, pad.constantValue());
            formals.add(Tensor.input(carrier.descriptor(Shape.scalar())));
            operands.add(movementCarrier(fill, carrier, conversion, taken, output));
            operation = new IndexOperation.BoundaryPad(pad.before(), pad.after(), IndexOperation.PadMode.CONSTANT);
        }
        var moved = new TensorProducer(operation, formals).output(0);
        var result = compositionValue(moved, formals, operands, taken, output, opset);
        if (operation instanceof IndexOperation.ShapeOf) return proto.clearInput().setOpType("Identity").addInput(result);
        return proto.clearInput().setOpType(conversion).addInput(result).addAttribute(integer("to", target.number));
    }

    private static String movementCarrier(String input, OnnxTensor carrier, String conversion,
                                          Set<String> taken, GraphProto.Builder output) {
        var converted = unique(taken, "logical_storage");
        output.addNode(NodeProto.newBuilder().setOpType(conversion).addInput(input).addOutput(converted)
                .addAttribute(integer("to", carrier.number)));
        return converted;
    }

    private static boolean convolutionAdjoint(Operation operation) {
        return switch (operation) {
            case SpatialOperation.Conv2dInputGrad _, SpatialOperation.Conv2dWeightGrad _,
                 SpatialOperation.Conv3dInputGrad _, SpatialOperation.Conv3dWeightGrad _ -> true;
            default -> false;
        };
    }

    private static NodeProto.Builder composition(Tensor value, List<Tensor> formals, NodeProto.Builder proto,
                                                 Set<String> taken, GraphProto.Builder output, int opset) {
        var name = compositionValue(value, formals, proto.getInputList(), taken, output, opset);
        return proto.clearInput().setOpType("Identity").addInput(name);
    }

    static String compositionValue(Tensor value, List<Tensor> formals, List<String> operands, Set<String> taken,
                                   GraphProto.Builder output, int opset) {
        return compositionValues(List.of(value), formals, operands, taken, output, opset).getFirst();
    }

    static List<String> compositionValues(List<Tensor> values, List<Tensor> formals, List<String> operands, Set<String> taken,
                                          GraphProto.Builder output, int opset) {
        var captured = GraphCapture.capture(CaptureRequest.forward(values).withInputs(formals)).graph();
        var region = new GraphRegion(captured, captured.outputs(), List.of());
        return inline(region, operands, taken, output, opset);
    }

    private static NodeProto.Builder sumToShape(NodeProto.Builder proto, Shape target, GraphNode node, Graph graph,
                                                 String[] names, GraphProto.Builder output, Set<String> taken, int opset) {
        var input = graph.value(node.inputs().getFirst()).descriptor();
        var source = input.shape();
        require(source.isRanked(), "SumToShape export requires known ranks");
        var plan = ShapeReduction.sumToShapeAxes(source, target);
        if (plan.isEmpty()) {
            var data = Tensor.input(input);
            var sizes = Tensor.input(DataType.INT64, Shape.of(target.rank()));
            proto.addInput(shapeInput(target, graph, names, output, taken, node));
            return composition(RuntimeShapeOps.sumToShape(data, sizes), List.of(data, sizes), proto, taken, output, opset);
        }
        var axes = plan.orElseThrow();
        int prefix = source.rank() - target.rank();
        String data = proto.getInput(0);
        if (!axes.isEmpty()) {
            String reduced = prefix == 0 ? proto.getOutput(0) : unique(taken, "unbroadcast");
            String axisInput = integers(output, taken, node, axes.stream().mapToLong(Integer::longValue).toArray());
            var sum = NodeProto.newBuilder().setOpType("ReduceSum").addInput(data).addInput(axisInput)
                    .addOutput(reduced).addAttribute(integer("keepdims", 1));
            if (prefix == 0) return sum;
            output.addNode(sum);
            data = reduced;
        }
        if (prefix == 0) return proto.setOpType("Identity");
        return proto.setOpType("Squeeze").setInput(0, data)
                .addInput(integers(output, taken, node, java.util.stream.LongStream.range(0, prefix).toArray()));
    }

    private static String shapeInput(Shape shape, Graph graph, String[] names, GraphProto.Builder out,
                                     Set<String> taken, GraphNode node) {
        return shapeInput(shape.dimensions(), graph, names, out, taken, node);
    }

    private static String shapeInput(List<Dimension> dimensions, Graph graph, String[] names, GraphProto.Builder out,
                                     Set<String> taken, GraphNode node) {
        return shapeInput(dimensions, graph, names, out, taken, node.inputs(), node.id().value());
    }

    private static String shapeInput(List<Dimension> dimensions, Graph graph, String[] names, GraphProto.Builder out,
                                     Set<String> taken, List<ValueId> operands, int nodeIndex) {
        if (dimensions.stream().allMatch(dim -> dim == null || dim instanceof StaticDimension))
            return integers(out, taken, nodeIndex, dimensions.stream()
                    .mapToLong(dim -> dim == null ? -1 : ((StaticDimension) dim).size()).toArray());
        var extents = new ShapeInputs(graph, names, out, taken, operands, nodeIndex);
        var parts = dimensions.stream().map(extents::extent).toList();
        if (parts.size() == 1) return parts.getFirst();
        String name = unique(taken, "shape_" + nodeIndex);
        out.addNode(NodeProto.newBuilder().setOpType("Concat").addAllInput(parts).addOutput(name).addAttribute(axis(0)));
        return name;
    }

    private record ShapeInputs(Graph graph, String[] names, GraphProto.Builder out, Set<String> taken,
                               List<ValueId> operands, int nodeIndex) {
        private boolean hasAxis(ValueId id, Dimension extent) {
            var shape = graph.value(id).descriptor().shape();
            return shape.isRanked() && shape.dimensions().contains(extent);
        }

        String extent(Dimension dimension) {
            if (dimension == null || dimension instanceof StaticDimension)
                return number(dimension == null ? -1 : ((StaticDimension) dimension).size());
            var source = java.util.stream.Stream.concat(operands.stream(), graph.inputs().stream())
                    .filter(id -> hasAxis(id, dimension)).findFirst();
            if (source.isEmpty()) {
                source = graph.nodes().subList(0, nodeIndex).stream()
                        .filter(previous -> previous.operation() instanceof GraphOperation.Primitive)
                        .flatMap(previous -> previous.outputs().stream())
                        .filter(id -> hasAxis(id, dimension)).findFirst();
            }
            if (source.isPresent()) {
                var id = source.orElseThrow();
                int axis = graph.value(id).descriptor().shape().dimensions().indexOf(dimension);
                String value = fresh();
                out.addNode(NodeProto.newBuilder().setOpType("Shape").addInput(names[id.value()]).addOutput(value)
                        .addAttribute(integer("start", axis)).addAttribute(integer("end", axis + 1)));
                return value;
            }
            if (dimension instanceof ExpressionDimension expression) {
                switch (expression.expression()) {
                    case DimensionExpression.LinearCombination sum -> {
                        String result = null;
                        for (var term : sum.coefficients().entrySet()) {
                            String value = extent(term.getKey());
                            if (term.getValue() != 1) value = operation("Mul", value, number(term.getValue()));
                            result = result == null ? value : operation("Add", result, value);
                        }
                        return sum.offset() == 0 ? result : operation("Add", result, number(sum.offset()));
                    }
                    case DimensionExpression.Product product -> {
                        String result = product.coefficient() == 1 ? null : number(product.coefficient());
                        for (var term : product.factors().entrySet()) {
                            String value = extent(term.getKey());
                            for (long remaining = term.getValue(); remaining > 0; remaining >>>= 1) {
                                if ((remaining & 1) != 0) result = result == null ? value : operation("Mul", result, value);
                                if (remaining > 1) value = operation("Mul", value, value);
                            }
                        }
                        return result;
                    }
                    case DimensionExpression.FloorDivision division -> {
                        return operation("Div", extent(division.dividend()), number(division.divisor()));
                    }
                    case DimensionExpression.CeilingDivision division -> {
                        String dividend = extent(division.dividend());
                        String divisor = number(division.divisor());
                        String quotient = operation("Div", dividend, divisor);
                        String remainder = operation("Greater", dividend, operation("Mul", quotient, divisor));
                        String increment = fresh();
                        out.addNode(NodeProto.newBuilder().setOpType("Cast").addInput(remainder).addOutput(increment)
                                .addAttribute(integer("to", OnnxTensor.INT64.number)));
                        return operation("Add", quotient, increment);
                    }
                    case DimensionExpression.ClampedShift shift -> {
                        return operation("Max", operation("Add", extent(shift.input()), number(shift.offset())), number(0));
                    }
                    case DimensionExpression.RangeLength range -> {
                        String value = fresh();
                        String start = scalarBound(range.start(), range.startOffset());
                        String limit = scalarBound(range.limit(), range.limitOffset());
                        String step = scalar(out, taken, "range_step_" + nodeIndex, ScalarValue.int64(range.step()));
                        out.addNode(NodeProto.newBuilder().setOpType("Range").addInput(start).addInput(limit)
                                .addInput(step).addOutput(value));
                        return shapeOf(value, 0);
                    }
                    case DimensionExpression.ExactQuotient quotient -> {
                        return exactExtent(quotient);
                    }
                    // Descriptor equality is checked before specialization; on that domain it contributes zero.
                    case DimensionExpression.EqualityCheck ignored -> { return number(0); }
                    case DimensionExpression.Broadcast broadcast -> {
                        // A zero axis keeps the broadcast witness empty for any pair of extents.
                        String sourceShape = operation("Concat", number(0), extent(broadcast.left()), axis(0));
                        String witness = fresh();
                        out.addNode(NodeProto.newBuilder().setOpType("ConstantOfShape").addInput(sourceShape).addOutput(witness));
                        String target = operation("Concat", number(0), extent(broadcast.right()), axis(0));
                        return shapeOf(operation("Expand", witness, target), 1);
                    }
                    default -> { }
                }
            }
            throw new IllegalArgumentException("Shape extent has no exportable ONNX expression or source axis: " + dimension);
        }

        private String exactExtent(DimensionExpression.ExactQuotient quotient) {
            // Reuse the original data shape so ONNX Reshape enforces exactness, including for shape-only uses.
            var values = java.util.stream.Stream.concat(
                    java.util.stream.Stream.concat(operands.stream(), graph.inputs().stream()),
                    graph.nodes().subList(0, nodeIndex).stream().flatMap(previous -> previous.outputs().stream()));
            String source = values.filter(id -> names[id.value()] != null
                            && OnnxShapeOps.elementCount(graph.value(id).descriptor().shape()).equals(quotient.dividend()))
                    .map(id -> names[id.value()]).findFirst().orElseGet(() -> {
                        String fill = scalar(out, taken, "reshape_witness_" + nodeIndex, ScalarValue.bool(false));
                        return operation("Expand", fill, extent(quotient.dividend()));
                    });
            String target = operation("Concat", extent(quotient.divisor()), number(-1), axis(0));
            String reshaped = operation("Reshape", source, target, integer("allowzero", 1));
            return shapeOf(reshaped, 1);
        }

        private String scalarBound(Dimension dimension, long offset) {
            if (dimension instanceof StaticDimension fixed)
                return scalar(out, taken, "range_bound_" + nodeIndex, ScalarValue.int64(Math.addExact(fixed.size(), offset)));
            String vector = extent(dimension);
            if (offset != 0) vector = operation("Add", vector, number(offset));
            return operation("Squeeze", vector, number(0));
        }

        private String shapeOf(String value, int axis) {
            String extent = fresh();
            out.addNode(NodeProto.newBuilder().setOpType("Shape").addInput(value).addOutput(extent)
                    .addAttribute(integer("start", axis)).addAttribute(integer("end", axis + 1)));
            return extent;
        }

        private String fresh() { return unique(taken, "extent_" + nodeIndex); }

        private String number(long value) { return integers(out, taken, nodeIndex, new long[]{value}); }

        private String operation(String kind, String left, String right) {
            return operation(kind, left, right, null);
        }

        private String operation(String kind, String left, String right, AttributeProto.Builder attribute) {
            var operation = NodeProto.newBuilder().setOpType(kind).addInput(left).addInput(right);
            return operation(attribute == null ? operation : operation.addAttribute(attribute));
        }

        private String operation(NodeProto.Builder node) {
            String value = fresh();
            out.addNode(node.addOutput(value));
            return value;
        }
    }

    static String integers(GraphProto.Builder graph, Set<String> taken, GraphNode node, long[] values) {
        return integers(graph, taken, node.id().value(), values);
    }

    private static String integers(GraphProto.Builder graph, Set<String> taken, int nodeIndex, long[] values) {
        String name = unique(taken, "shape_" + nodeIndex);
        var tensor = TensorProto.newBuilder().setName(name).setDataType(OnnxTensor.INT64.number).addDims(values.length);
        for (long value : values) tensor.addInt64Data(value);
        graph.addInitializer(tensor);
        return name;
    }

    static String scalar(GraphProto.Builder graph, Set<String> taken, String suggested, ScalarValue value) {
        return scalar(graph, taken, suggested, OnnxTensor.of(value.dataType()), value);
    }

    private static String scalar(GraphProto.Builder graph, Set<String> taken, String suggested, OnnxTensor format,
                                 ScalarValue value) {
        String name = unique(taken, suggested);
        graph.addInitializer(TensorProto.newBuilder().setName(name).setDataType(format.number)
                .setRawData(ByteString.copyFrom(format.scalar(value))));
        return name;
    }

    private static boolean anonymous(Dimension dimension) {
        return dimension instanceof ExpressionDimension formula
                && formula.expression() instanceof DimensionExpression.Unknown unknown
                && unknown.minimum() == 0 && unknown.maximum().isEmpty();
    }

    private static DimensionExpression.EqualityCheck equality(Dimension dimension) {
        return dimension instanceof ExpressionDimension formula
                && formula.expression() instanceof DimensionExpression.EqualityCheck check ? check : null;
    }

    private record ExportAnnotations(Map<Dimension, Long> fixed, Map<Dimension, String> symbols,
                                     Set<Dimension> unrepresented) {
        ValueInfoProto.Builder valueInfo(String name, TensorDescriptor descriptor) {
            if (descriptor.shape().isRanked()) unrepresented.removeAll(descriptor.shape().dimensions());
            return OnnxExport.valueInfo(name, descriptor, fixed, symbols);
        }

        void emitIntermediate(Graph graph, String[] names, Set<String> taken, GraphProto.Builder output) {
            if (unrepresented.isEmpty()) return;
            for (var node : graph.nodes()) {
                for (var id : node.outputs()) {
                    if (names[id.value()] == null) continue;
                    var descriptor = graph.value(id).descriptor();
                    if (descriptor.shape().isRanked() && descriptor.shape().dimensions().stream().anyMatch(unrepresented::contains)) {
                        output.addValueInfo(valueInfo(names[id.value()], descriptor));
                        if (unrepresented.isEmpty()) return;
                    }
                }
            }
            // Capture can discard an annotated value whose descriptor still
            // constrains the public inputs. Rebuild only that descriptor using
            // a zero-element tensor, not the source tensor computation.
            for (var dimension : List.copyOf(unrepresented)) {
                var shape = Shape.ofDimensions(dimension, new StaticDimension(0));
                var shapeName = shapeInput(shape.dimensions(), graph, names, output, taken, List.of(), graph.nodes().size());
                var name = unique(taken, "annotation");
                output.addNode(NodeProto.newBuilder().setOpType("ConstantOfShape").addInput(shapeName).addOutput(name));
                output.addValueInfo(valueInfo(name, new TensorDescriptor(DataType.FLOAT32, shape)));
            }
        }
    }

    private static ExportAnnotations exportAnnotations(Graph graph, StateEntry[] state, Map<Dimension, Long> bindings,
                                                       List<ValueId> outputs, Set<String> used) {
        var classes = new ExtentEquivalence();
        var constrained = new LinkedHashSet<Dimension>();
        var fixed = new LinkedHashMap<Dimension, Long>();
        bindings.forEach((dimension, extent) -> {
            var check = equality(dimension);
            if (check == null) {
                fixed.put(dimension, extent);
            } else {
                require(extent == 0, "Shape equality checks must be bound to zero");
                if (!(check.left() instanceof StaticDimension)) constrained.add(check.left());
                if (!(check.right() instanceof StaticDimension)) constrained.add(check.right());
                joinExtentClasses(classes, check.left(), check.right());
            }
        });
        for (var dimension : constrained) {
            var extent = fixed.get(dimension);
            if (extent != null) joinExtentClasses(classes, dimension, new StaticDimension(extent));
        }
        var roots = new LinkedHashMap<Dimension, Dimension>();
        for (var dimension : constrained) {
            var root = classes.root(dimension);
            if (root instanceof StaticDimension extent) fixed.put(dimension, extent.size());
            else roots.put(dimension, root);
        }

        var seen = new HashSet<Dimension>();
        var shared = new LinkedHashMap<Dimension, String>();
        for (int i = 0; i < graph.inputs().size(); i++) {
            if (state[i] != null) continue;
            var shape = graph.value(graph.inputs().get(i)).descriptor().shape();
            if (!shape.isRanked()) continue;
            for (var dim : shape.dimensions()) {
                if (anonymous(dim) && !fixed.containsKey(dim) && !seen.add(dim)) roots.putIfAbsent(dim, dim);
            }
        }
        for (var id : outputs) {
            var shape = graph.value(id).descriptor().shape();
            if (!shape.isRanked()) continue;
            for (var dim : shape.dimensions()) {
                if (dim instanceof ExpressionDimension && !fixed.containsKey(dim) && !seen.add(dim))
                    roots.putIfAbsent(dim, dim);
            }
        }
        if (roots.isEmpty()) return new ExportAnnotations(fixed, shared, constrained);
        // Export unnamed extents as named symbols only where native descriptors actually share them.
        // This preserves relations between public results, such as the two result axes of dynamic TopK.
        var unnamed = new HashMap<Dimension, String>();
        for (var entry : roots.entrySet()) {
            var root = entry.getValue();
            var symbol = root instanceof DynamicDimension named ? named.symbol()
                    : unnamed.computeIfAbsent(root, unused -> unique(used, "onnx_dim_" + unnamed.size()));
            shared.put(entry.getKey(), symbol);
        }
        return new ExportAnnotations(fixed, shared, constrained);
    }

    private static Set<String> dimensionNames(Graph graph) {
        var used = new HashSet<String>();
        var visited = Collections.newSetFromMap(new IdentityHashMap<Graph, Boolean>());
        var pending = new ArrayDeque<Graph>();
        pending.add(graph);
        while (!pending.isEmpty()) {
            var region = pending.removeLast();
            if (!visited.add(region)) continue;
            for (var value : region.values()) {
                var shape = value.descriptor().shape();
                if (shape.isRanked()) for (var dimension : shape.dimensions())
                    if (dimension instanceof DynamicDimension symbol) used.add(symbol.symbol());
            }
            for (var node : region.nodes()) {
                switch (node.operation()) {
                    case GraphOperation.Primitive _, GraphOperation.Alias _ -> { }
                    case GraphOperation.Scan scan -> pending.add(scan.body().graph());
                    case GraphOperation.If conditional -> {
                        pending.add(conditional.whenTrue().graph());
                        pending.add(conditional.whenFalse().graph());
                    }
                    case GraphOperation.While loop -> {
                        pending.add(loop.condition().graph());
                        pending.add(loop.body().graph());
                    }
                    case GraphOperation.RuntimeLoop loop -> pending.add(loop.body().graph());
                    case GraphOperation.RuntimeIf conditional -> {
                        pending.add(conditional.whenTrue().graph());
                        pending.add(conditional.whenFalse().graph());
                    }
                }
            }
        }
        return used;
    }

    private static void joinExtentClasses(ExtentEquivalence classes, Dimension a, Dimension b) {
        var left = classes.root(a);
        var right = classes.root(b);
        require(!(left instanceof StaticDimension && right instanceof StaticDimension) || left.equals(right),
                "Incompatible bound extents: " + left + " and " + right);
        classes.join(left, right);
    }

    static ValueInfoProto.Builder valueInfo(String name, TensorDescriptor descriptor) {
        return valueInfo(name, descriptor, Map.of(), Map.of());
    }

    private static ValueInfoProto.Builder valueInfo(String name, TensorDescriptor descriptor, Map<Dimension, Long> bindings,
                                                    Map<Dimension, String> sharedSymbols) {
        Onnx.checkTensorShape(descriptor);
        var tensor = TypeProto.Tensor.newBuilder().setElemType(OnnxTensor.of(descriptor).number);
        if (!descriptor.shape().isRanked())
            return ValueInfoProto.newBuilder().setName(name).setType(TypeProto.newBuilder().setTensorType(tensor));
        var shape = TensorShapeProto.newBuilder();
        for (var dim : descriptor.shape().dimensions()) {
            var axis = shape.addDimBuilder();
            if (dim instanceof StaticDimension fixed) axis.setDimValue(fixed.size());
            else if (bindings.containsKey(dim)) axis.setDimValue(bindings.get(dim));
            else if (sharedSymbols.containsKey(dim)) axis.setDimParam(sharedSymbols.get(dim));
            else if (dim instanceof DynamicDimension dynamic) axis.setDimParam(dynamic.symbol());
        }
        return ValueInfoProto.newBuilder().setName(name).setType(TypeProto.newBuilder()
                .setTensorType(tensor.setShape(shape)));
    }

    static String unique(Set<String> taken, String initial) {
        String candidate = initial;
        for (int suffix = 1; !taken.add(candidate); suffix++) candidate = initial + "_" + suffix;
        return candidate;
    }
}
