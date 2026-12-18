package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.extensions.workbench.ui.graph.NetworkBlockStyle;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.layers.Selection;
import io.github.pho001.synaptik.nn.layers.TensorBlocks;
import io.github.pho001.synaptik.nn.layers.control.ControlFlow;
import io.github.pho001.synaptik.nn.layers.transformer.FeedForward;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelBuilder;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.function.BiConsumer;
import java.util.function.Consumer;
import java.util.function.Function;
import java.util.stream.IntStream;

import static io.github.pho001.synaptik.extensions.workbench.ui.graph.NetworkBlockStyle.*;

enum ModelLayerCatalog {
    LINEAR("Core", "Linear", (builder, input) -> builder.linear(last(input).dimension(0).staticSize().orElse(32))),
    EMBEDDING("Core", "Embedding", builder -> builder.embedding(128, 32)),
    FEED_FORWARD("Core", "Feed Forward", builder -> builder.feedForward(64, FeedForward.Activation.GELU)),
    DROPOUT("Core", "Dropout", builder -> builder.dropout(.1)),
    IDENTITY("Core", "Identity", ModelBuilder::identity),

    RELU("Activations", "ReLU", ModelBuilder::relu),
    LEAKY_RELU("Activations", "Leaky ReLU", builder -> builder.leakyRelu(.01)),
    GELU("Activations", "GELU", ModelBuilder::gelu),
    SILU("Activations", "SiLU", ModelBuilder::silu),
    ELU("Activations", "ELU", builder -> builder.elu(1)),
    SIGMOID("Activations", "Sigmoid", ModelBuilder::sigmoid),
    TANH("Activations", "Tanh", ModelBuilder::tanh),
    SOFTPLUS("Activations", "Softplus", ModelBuilder::softplus),
    SOFTMAX("Activations", "Softmax", builder -> builder.softmax(-1)),
    LOG_SOFTMAX("Activations", "Log Softmax", builder -> builder.logSoftmax(-1)),

    LAYER_NORM("Normalization", "Layer Norm", (builder, input) -> builder.layerNorm(last(input))),
    RMS_NORM("Normalization", "RMS Norm", (builder, input) -> builder.rmsNorm(last(input))),
    BATCH_NORM("Normalization", "Batch Norm", builder -> builder.batchNorm(-1)),

    SELF_ATTENTION("Attention & Transformers", "Self-Attention", builder -> builder.selfAttention(1)),
    TRANSFORMER_ENCODER("Attention & Transformers", "Transformer Encoder", builder -> builder.transformerEncoder(1, 64)),
    TRANSFORMER_DECODER("Attention & Transformers", "Transformer Decoder", builder -> builder.transformerDecoder(1, 64)),
    LEARNED_POSITIONS("Attention & Transformers", "Learned Positions", builder -> builder.learnedPositions(512)),
    ROTARY_POSITIONS("Attention & Transformers", "Rotary Positions", builder -> builder.rotaryPositions(10_000)),

    CONV_1D("Convolution", "Conv1D", builder -> builder.conv1d(16, 3)),
    CONV_2D("Convolution", "Conv2D", builder -> builder.conv2d(16, 3, 3)),
    CONV_3D("Convolution", "Conv3D", builder -> builder.conv3d(16, 3, 3, 3)),

    MAX_POOL_1D("Pooling", "Max Pool 1D", builder -> builder.maxPool1d(2)),
    MAX_POOL_2D("Pooling", "Max Pool 2D", builder -> builder.maxPool2d(2, 2)),
    MAX_POOL_3D("Pooling", "Max Pool 3D", builder -> builder.maxPool3d(2, 2, 2)),
    AVG_POOL_1D("Pooling", "Average Pool 1D", builder -> builder.averagePool1d(2)),
    AVG_POOL_2D("Pooling", "Average Pool 2D", builder -> builder.averagePool2d(2, 2)),
    AVG_POOL_3D("Pooling", "Average Pool 3D", builder -> builder.averagePool3d(2, 2, 2)),
    GLOBAL_AVG_POOL("Pooling", "Global Average Pool 2D", ModelBuilder::globalAveragePool2d),
    GLOBAL_MAX_POOL("Pooling", "Global Max Pool 2D", ModelBuilder::globalMaxPool2d),

    RNN("Recurrent", "RNN", builder -> builder.rnn(32)),
    GRU("Recurrent", "GRU", builder -> builder.gru(32)),
    LSTM("Recurrent", "LSTM", builder -> builder.lstm(32)),

    FLATTEN("Tensor Shape", "Flatten", builder -> builder.flatten()),
    RESHAPE("Tensor Shape", "Reshape", (builder, input) -> builder.reshape(input.shape())),
    PERMUTE("Tensor Shape", "Permute", (builder, input) -> builder.permute(IntStream.range(0, input.shape().rank()).toArray())),
    SQUEEZE("Tensor Shape", "Squeeze", builder -> builder.squeeze(-1)),
    EXPAND_DIMS("Tensor Shape", "Expand Dimensions", builder -> builder.expandDims(-1)),
    EXPAND("Tensor Shape", "Expand", (builder, input) -> builder.expand(input.shape())),
    TILE("Tensor Shape", "Tile", (builder, input) -> {
        var repeats = new long[input.shape().rank()];
        Arrays.fill(repeats, 1);
        builder.tile(repeats);
    }),
    PAD("Tensor Shape", "Pad", (builder, input) ->
            builder.pad(new long[input.shape().rank()], new long[input.shape().rank()], ScalarValue.zero(input.dataType()))),
    CAST("Tensor Shape", "Cast", builder -> builder.cast(DataType.FLOAT32)),

    SLICE("Indexing", "Slice", builder -> builder.sliceAxis(-1, 0, 1, 1)),
    SELECT("Indexing", "Select", builder -> builder.select(-1, 0)),
    GATHER("Indexing", "Gather", builder -> builder.input("indices", indices(Shape.of(1))).gather("indices", -1)),
    GATHER_ELEMENTS("Indexing", "Gather Elements", (builder, input) ->
            builder.input("indices", indices(input.shape())).gatherElements("indices", -1)),
    GATHER_ND("Indexing", "Gather ND", builder -> builder.input("indices", indices(Shape.of(1, 1))).gatherNd("indices", 0)),
    ONE_HOT("Indexing", "One Hot", builder -> builder.oneHot(8)),
    ARG_MAX("Indexing", "Arg Max", builder -> builder.argMax(-1, false)),
    ARG_MIN("Indexing", "Arg Min", builder -> builder.argMin(-1, false)),
    TOP_K("Indexing", "Top K", (name, input, precision) -> Selection.topK(name, input, 1, -1, precision)),
    LAST_TIME_STEP("Indexing", "Last Time Step", ModelBuilder::lastTimeStep),

    ADD("Tensor Operations", "Add", binary("Add"), binaryPrimitive(new Operation.Add())),
    SUBTRACT("Tensor Operations", "Subtract", binary("Subtract"), binaryPrimitive(new Operation.Sub())),
    MULTIPLY("Tensor Operations", "Multiply", binary("Multiply"), binaryPrimitive(new Operation.Mul())),
    DIVIDE("Tensor Operations", "Divide", binary("Divide"), binaryPrimitive(new Operation.Div())),
    GREATER_THAN("Tensor Operations", "Greater Than", binary("Greater"), binaryPrimitive(new ElementwiseOperation.GreaterThan())),
    CONCAT("Tensor Operations", "Concat", binary("Concat"), binaryPrimitive(new IndexOperation.Concat(-1))),
    STACK("Tensor Operations", "Stack", binary("Stack"), binaryPrimitive(new IndexOperation.Stack(-1))),
    CLIP("Tensor Operations", "Clip", unary("Clip", Map.of("minimum", "0", "maximum", "1")),
            (name, input, precision) -> TensorBlocks.primitive(name, List.of(input),
                    new ElementwiseOperation.Clamp(ScalarValue.zero(input.dataType()), ScalarValue.one(input.dataType())), precision)),
    LOG("Tensor Operations", "Log", unary("Log", Map.of()), unaryPrimitive(new Operation.Log())),
    EXP("Tensor Operations", "Exp", unary("Exp", Map.of()), unaryPrimitive(new Operation.Exp())),
    SCALE("Tensor Operations", "Scale and Shift", unary("ScaleShift", Map.of("scale", "1", "offset", "0")),
            (name, input, precision) -> TensorBlocks.scaleShift(name, input, ScalarValue.one(input.dataType()),
                    ScalarValue.zero(input.dataType()), precision)),
    ZEROS_LIKE("Tensor Operations", "Zeros Like", ModelBuilder::zerosLike),
    ONES_LIKE("Tensor Operations", "Ones Like", ModelBuilder::onesLike),
    FULL("Tensor Operations", "Full", (builder, input) -> builder.full(input.shape(), ScalarValue.zero(input.dataType()))),
    IOTA("Tensor Operations", "Iota", (builder, input) -> builder.iota(input.shape(), -1, DataType.INT64)),
    SUM("Reductions", "Sum", builder -> builder.sum(new int[]{-1}, false)),
    MEAN("Reductions", "Mean", builder -> builder.mean(new int[]{-1}, false)),
    MIN("Reductions", "Min", builder -> builder.min(new int[]{-1}, false)),
    MAX("Reductions", "Max", builder -> builder.max(new int[]{-1}, false)),
    PROD("Reductions", "Product", builder -> builder.prod(new int[]{-1}, false)),
    LOG_SUM_EXP("Reductions", "Log Sum Exp", builder -> builder.logSumExp(new int[]{-1}, false)),
    VARIANCE("Reductions", "Variance", builder -> builder.variance(new int[]{-1}, false)),
    STD("Reductions", "Standard Deviation", builder -> builder.standardDeviation(new int[]{-1}, false)),
    L1_NORM("Reductions", "L1 Norm", builder -> builder.l1Norm(new int[]{-1}, false)),
    L2_NORM("Reductions", "L2 Norm", builder -> builder.l2Norm(new int[]{-1}, false)),

    IF("Control Flow", "If", (name, input, precision) -> conditional(name, input), ModelLayerCatalog::nativeConditional),
    WHILE("Control Flow", "While", (name, input, precision) -> countdown(name, input), ModelLayerCatalog::nativeCountdown),
    SCAN("Control Flow", "Scan", (name, input, precision) -> cumulativeScan(name, input), ModelLayerCatalog::nativeScan);

    enum Section {
        LAYERS("Layers"), TENSOR_OPS("Tensor Ops"), CONTROL_FLOW("Control Flow");

        final String label;
        Section(String label) { this.label = label; }
    }

    final String category;
    private final String label;
    final Factory create;
    private final NativeFactory nativeFactory;

    @FunctionalInterface
    interface Factory {
        ModelStructure create(String name, TensorDescriptor input, PrecisionPolicy precision);
    }

    @FunctionalInterface
    private interface NativeFactory {
        Model create(String name, TensorDescriptor input, PrecisionPolicy precision);
    }

    ModelLayerCatalog(String category, String label, Consumer<ModelBuilder> add) {
        this(category, label, (builder, input) -> add.accept(builder));
    }

    ModelLayerCatalog(String category, String label, BiConsumer<ModelBuilder, TensorDescriptor> add) {
        this(category, label, (name, input, precision) ->
                        build(add, Model.builder().input(input), name, input, precision).structure().children().getFirst(),
                (name, input, precision) -> build(add, Model.builder().inputExact(input), name, input, precision));
    }

    ModelLayerCatalog(String category, String label, NativeFactory create) {
        this(category, label, (name, input, precision) -> create.create(name, input, precision).structure(), create);
    }

    ModelLayerCatalog(String category, String label, Factory create, NativeFactory nativeFactory) {
        this.category = category;
        this.label = label;
        this.create = create;
        this.nativeFactory = nativeFactory;
    }

    boolean hasMultipleNativeResults() { return this == TOP_K || this == WHILE || this == SCAN; }

    Model nativeLayer(String name, TensorDescriptor input, PrecisionPolicy precision) {
        if (category.equals("Activations")) {
            boolean compatible = this == RELU ? !input.dataType().isBoolean()
                    : input.dataType().isFloating() && (this != SOFTMAX && this != LOG_SOFTMAX
                    || !input.shape().isRanked() || input.shape().rank() > 0);
            if (!compatible) throw new IllegalArgumentException("Incompatible activation input.");
        }
        return nativeFactory.create(name, input, precision);
    }

    private static Model build(BiConsumer<ModelBuilder, TensorDescriptor> add, ModelBuilder builder, String name,
                               TensorDescriptor input, PrecisionPolicy precision) {
        add.accept(builder.precision(precision).named(name), input);
        return builder.build();
    }

    String keywords() {
        var aliases = this == LINEAR ? " dense fully connected" : "";
        return (label + " " + category + " " + section().label + " " + name().replace("_", "") + aliases).toLowerCase(Locale.ROOT);
    }

    Section section() {
        return switch (category) {
            case "Tensor Shape", "Indexing", "Tensor Operations", "Reductions" -> Section.TENSOR_OPS;
            case "Control Flow" -> Section.CONTROL_FLOW;
            default -> Section.LAYERS;
        };
    }

    String onnxOperator() {
        return switch (this) {
            case LINEAR -> "Gemm";
            case RELU -> "Relu";
            case LEAKY_RELU -> "LeakyRelu";
            case BATCH_NORM -> "BatchNormalization";
            case LAYER_NORM -> "LayerNormalization";
            case PERMUTE -> "Transpose";
            case EXPAND_DIMS -> "Unsqueeze";
            case SELECT, LAST_TIME_STEP -> "Gather";
            case SUBTRACT -> "Sub";
            case MULTIPLY -> "Mul";
            case DIVIDE -> "Div";
            case GREATER_THAN -> "Greater";
            case WHILE -> "Loop";
            default -> label.replace(" ", "");
        };
    }

    @Override public String toString() { return label; }

    TensorDescriptor prototypeInput() {
        return switch (this) {
            case EMBEDDING, ONE_HOT -> indices(Shape.of(2, 8));
            case SQUEEZE -> new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 8, 1));
            case CONV_2D, MAX_POOL_2D, AVG_POOL_2D, GLOBAL_AVG_POOL, GLOBAL_MAX_POOL ->
                    new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8, 8));
            case CONV_3D, MAX_POOL_3D, AVG_POOL_3D -> new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8, 8, 8));
            case ROTARY_POSITIONS -> new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8, 16));
            default -> new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 8, 16));
        };
    }

    private static final Set<String> CONTROL = Set.of("Conditional", "If", "While", "Loop", "Scan", "Repeat");
    private static final Set<String> ONNX_LAYER_KINDS = Set.of("Conv", "ConvTranspose", "Gemm", "MaxPool", "AveragePool",
            "GlobalAveragePool", "GlobalMaxPool", "InstanceNormalization", "GroupNormalization", "HardSigmoid", "HardSwish");
    private static final Set<String> NATIVE_OP_KINDS = Set.of("sliceaxis", "scaleshift", "matmul", "residualadd");

    static NetworkBlockStyle styleOf(ModelStructure structure) {
        if (structure == null) return null;
        if (structure.attributes().containsKey("onnxInitializer")) return INITIALIZER;
        String kind = structure.layer().kind();
        if (kind.equals("Group")) return GROUP;
        if (CONTROL.contains(kind)) return FLOW;
        if (structure.attributes().containsKey("onnxNode")) {
            return ONNX_LAYER_KINDS.contains(kind) || Arrays.stream(ModelLayerCatalog.values())
                    .anyMatch(entry -> entry.section() == ModelLayerCatalog.Section.LAYERS && entry.onnxOperator().equals(kind)) ? LAYER : OP;
        }
        String normalized = kind.toLowerCase(Locale.ROOT);
        return NATIVE_OP_KINDS.contains(normalized) || Arrays.stream(ModelLayerCatalog.values())
                .anyMatch(entry -> entry.section() == ModelLayerCatalog.Section.TENSOR_OPS
                        && entry.name().replace("_", "").equalsIgnoreCase(kind)) ? OP : LAYER;
    }

    static NetworkBlockStyle styleFor(ModelLayerCatalog.Section section) {
        return switch (section) {
            case LAYERS -> LAYER;
            case TENSOR_OPS -> OP;
            case CONTROL_FLOW -> FLOW;
        };
    }

    private static TensorDescriptor indices(Shape shape) { return new TensorDescriptor(DataType.INT64, shape); }

    private static NativeFactory unaryPrimitive(Operation operation) {
        return (name, input, precision) -> TensorBlocks.primitive(name, List.of(input), operation, precision);
    }

    private static NativeFactory binaryPrimitive(Operation operation) {
        return (name, input, precision) -> TensorBlocks.primitive(name, List.of(input, input), operation, precision);
    }

    private static Model nativeConditional(String name, TensorDescriptor input, PrecisionPolicy precision) {
        var inputs = List.of(input, new TensorDescriptor(DataType.BOOL, Shape.scalar()), input);
        var whenTrue = stateless(precision, inputs, data -> ForwardResult.of(data.getFirst()));
        var whenFalse = stateless(precision, inputs, data -> ForwardResult.of(data.getLast()));
        return ControlFlow.conditional(name, data -> data.get(1), whenTrue, whenFalse);
    }

    private static Model nativeCountdown(String name, TensorDescriptor input, PrecisionPolicy precision) {
        var inputs = List.of(input, indices(Shape.scalar()));
        var body = stateless(precision, inputs,
                data -> ForwardResult.of(List.of(data.getFirst(), data.getLast().sub(ScalarValue.int64(1)))));
        return ControlFlow.whileLoop(name, 2,
                data -> data.getLast().greaterThan(Tensor.scalar(ScalarValue.int64(0))), body);
    }

    private static Model nativeScan(String name, TensorDescriptor input, PrecisionPolicy precision) {
        var step = stateless(precision, List.of(input, input), data -> {
            var sum = data.getFirst().add(data.getLast());
            return ForwardResult.of(List.of(sum, sum));
        });
        return ControlFlow.scan(name, step, 1, List.of(scanSequence(input)), 0, false);
    }

    private static Model stateless(PrecisionPolicy precision, List<TensorDescriptor> inputs,
                                   Function<List<Tensor>, ForwardResult> definition) {
        return Model.define(precision, inputs, new StateSchema(List.of()), Map.of(),
                (data, state, mode) -> definition.apply(data));
    }

    private static Factory unary(String kind, Map<String, String> parameters) {
        return (name, input, precision) -> new ModelStructure(new LayerInfo(name, kind, List.of(input), List.of(input), List.of()),
                List.of(), parameters);
    }

    private static Factory binary(String kind) {
        return (name, input, precision) -> {
            var tensor = Tensor.input(input);
            var output = switch (kind) {
                case "Concat" -> Tensor.concat(-1, tensor, tensor).descriptor();
                case "Stack" -> Tensor.stack(-1, tensor, tensor).descriptor();
                case "Greater" -> tensor.greaterThan(tensor).descriptor();
                default -> input;
            };
            return new ModelStructure(new LayerInfo(name, kind, List.of(input, input), List.of(output), List.of()),
                    List.of(), kind.equals("Concat") || kind.equals("Stack") ? Map.of("axis", "-1") : Map.of());
        };
    }

    private static ModelStructure conditional(String name, TensorDescriptor input) {
        var flag = new TensorDescriptor(DataType.BOOL, Shape.scalar());
        var inputs = List.of(input, flag, input);
        var output = List.of(input);
        return new ModelStructure(new LayerInfo(name, "Conditional", inputs, output, List.of()), List.of(
                body(name + "/predicate", inputs, List.of(flag), List.of(), "in:1"),
                body(name + "/true", inputs, output, List.of(), "in:0"),
                body(name + "/false", inputs, output, List.of(), "in:2")), Map.of());
    }

    private static ModelStructure countdown(String name, TensorDescriptor input) {
        var count = indices(Shape.scalar());
        var flag = new TensorDescriptor(DataType.BOOL, Shape.scalar());
        var inputs = List.of(input, count);
        var constant = new ModelStructure(new LayerInfo("zero", "zerosLike", List.of(count), List.of(count), List.of()),
                List.of(), Map.of("input/0", "in:1"));
        var greater = new ModelStructure(new LayerInfo("positive", "Greater", List.of(count, count), List.of(flag), List.of()),
                List.of(), Map.of("input/0", "in:1", "input/1", "out:0:zero"));
        var decrement = new ModelStructure(new LayerInfo("decrement", "ScaleShift", List.of(count), List.of(count), List.of()),
                List.of(), Map.of("input/0", "in:1", "scale", "1", "offset", "-1"));
        return new ModelStructure(new LayerInfo(name, "While", inputs, inputs, List.of()), List.of(
                body(name + "/condition", inputs, List.of(flag), List.of(constant, greater), "out:0:positive"),
                body(name + "/body", inputs, inputs, List.of(decrement), "in:0", "out:0:decrement")), Map.of("carryCount", "2"));
    }

    private static TensorDescriptor scanSequence(TensorDescriptor input) {
        var axes = new ArrayList<>(input.shape().dimensions());
        axes.addFirst(new StaticDimension(8));
        return input.withShape(Shape.ofDimensions(axes.toArray(Dimension[]::new)));
    }

    private static ModelStructure cumulativeScan(String name, TensorDescriptor input) {
        var sequence = scanSequence(input);
        var stepInputs = List.of(input, input);
        var sum = new ModelStructure(new LayerInfo("sum", "Add", stepInputs, List.of(input), List.of()),
                List.of(), Map.of("input/0", "in:0", "input/1", "in:1"));
        var step = body(name + "/step", stepInputs, stepInputs, List.of(sum), "out:0:sum", "out:0:sum");
        return new ModelStructure(new LayerInfo(name, "Scan", List.of(input, sequence), List.of(input, sequence), List.of()),
                List.of(step), Map.of("carryCount", "1", "sequenceCount", "1", "sequenceAxis", "0", "reverse", "false"));
    }

    private static ModelStructure body(String name, List<TensorDescriptor> inputs, List<TensorDescriptor> outputs,
                                       List<ModelStructure> children, String... references) {
        var attributes = new LinkedHashMap<String, String>();
        for (int i = 0; i < references.length; i++) attributes.put("output/" + i, references[i]);
        return new ModelStructure(new LayerInfo("model", "Wired", inputs, outputs, List.of()), children, attributes)
                .rebase(name + "/", Map.of());
    }

    private static Shape last(TensorDescriptor input) {
        var shape = input.shape();
        if (shape.rank() == 0) throw new IllegalArgumentException("This layer needs a feature dimension.");
        return Shape.ofDimensions(shape.dimension(shape.rank() - 1));
    }
}
