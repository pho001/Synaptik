package io.github.pho001.synaptik.extensions.catalog;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.layers.Selection;
import io.github.pho001.synaptik.nn.layers.control.ControlFlow;
import io.github.pho001.synaptik.nn.layers.TensorBlocks;
import io.github.pho001.synaptik.nn.layers.recurrent.Recurrent;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentInitialState;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentOptions;
import io.github.pho001.synaptik.nn.layers.recurrent.SequenceLengths;
import io.github.pho001.synaptik.nn.layers.transformer.Attention;
import io.github.pho001.synaptik.nn.layers.transformer.FeedForward;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelBuilder;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexInference;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.ShapeBroadcast;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.function.Function;
import java.util.function.Predicate;
import java.util.stream.IntStream;

/** Shared default configurations for editor palettes; NN factories own the resulting graph and declared ports. */
public enum LayerPreset {
    LINEAR("Linear"), EMBEDDING("Embedding"), FEED_FORWARD("FeedForward"),
    DROPOUT("Dropout"), IDENTITY("Identity"), RELU("ReLU"),
    LEAKY_RELU("LeakyReLU"), GELU("Gelu"), GELU_TANH("GeluTanhApproximation"),
    SILU("Silu"), ELU("ELU"), SIGMOID("Sigmoid"),
    TANH("Tanh"), SOFTPLUS("Softplus"), SOFTMAX("Softmax"),
    LOG_SOFTMAX("LogSoftmax"), LAYER_NORM("LayerNorm"), RMS_NORM("RMSNorm"),
    BATCH_NORM("BatchNorm"), SELF_ATTENTION("SelfAttention"), CROSS_ATTENTION("CrossAttention"),
    TRANSFORMER_ENCODER("TransformerEncoder"), TRANSFORMER_DECODER("TransformerDecoder"), LEARNED_POSITIONS("LearnedPositions"),
    ROTARY_POSITIONS("RotaryPositions"), CONV_1D("Conv1d"), CONV_2D("Conv2d"),
    CONV_3D("Conv3d"), MAX_POOL_1D("MaxPool1d"), MAX_POOL_2D("MaxPool2d"),
    MAX_POOL_3D("MaxPool3d"), AVG_POOL_1D("AveragePool1d"), AVG_POOL_2D("AveragePool2d"),
    AVG_POOL_3D("AveragePool3d"), GLOBAL_AVG_POOL_1D("GlobalAveragePool1d"), GLOBAL_AVG_POOL_2D("GlobalAveragePool2d"),
    GLOBAL_AVG_POOL_3D("GlobalAveragePool3d"), GLOBAL_MAX_POOL_1D("GlobalMaxPool1d"), GLOBAL_MAX_POOL_2D("GlobalMaxPool2d"),
    GLOBAL_MAX_POOL_3D("GlobalMaxPool3d"), RNN("RNN"), GRU("GRU"),
    LSTM("LSTM"), RNN_SCAN("RNNScan"), GRU_SCAN("GRUScan"),
    LSTM_SCAN("LSTMScan"), RNN_CELL("RNNCell"), GRU_CELL("GRUCell"),
    LSTM_CELL("LSTMCell"), BIDIRECTIONAL_RNN("BidirectionalRNN"), BIDIRECTIONAL_GRU("BidirectionalGRU"),
    BIDIRECTIONAL_LSTM("BidirectionalLSTM"), FLATTEN("Flatten"), RESHAPE("Reshape"),
    PERMUTE("Permute"), SQUEEZE("Squeeze"), EXPAND_DIMS("ExpandDims"),
    EXPAND("Expand"), TILE("Tile"), PAD("Pad"),
    CAST("Cast"), SLICE("SliceAxis"), SELECT("Select"),
    GATHER("gather"), GATHER_ELEMENTS("gatherElements"), GATHER_ND("gatherNd"),
    ONE_HOT("OneHot"), ARG_MAX("ArgMax"), ARG_MIN("ArgMin"),
    TOP_K("topK"), LAST_TIME_STEP("LastTimeStep"), ADD("Add"),
    SUBTRACT("Subtract"), MULTIPLY("Multiply"), DIVIDE("Divide"),
    GREATER_THAN("GreaterThan"), CONCAT("Concat"), STACK("Stack"),
    CLIP("Clip"), LOG("Log"), EXP("Exp"),
    SCALE("ScaleShift"), ZEROS_LIKE("ZerosLike"), ONES_LIKE("OnesLike"),
    FULL("Full"), IOTA("Iota"), SUM("Sum"),
    MEAN("Mean"), MIN("Min"), MAX("Max"),
    PROD("Prod"), LOG_SUM_EXP("LogSumExp"), VARIANCE("Variance"),
    STD("StandardDeviation"), L1_NORM("L1Norm"), L2_NORM("L2Norm"),
    IF("If"), WHILE("While"), SCAN("Scan");

    public record Side(String role, boolean optional, TensorDescriptor prototype, Predicate<TensorDescriptor> compatible) {}

    private static final long LINEAR_WIDTH = 32;
    private static final long RECURRENT_WIDTH = 32;
    private static final InitializationOptions INITIALIZATION = InitializationOptions.defaults(0);
    private final String kind;

    LayerPreset(String kind) { this.kind = kind; }

    public String kind() { return kind; }

    /** Descriptors used for an unstaged block; the editor wires or publishes them only on insertion. */
    public List<TensorDescriptor> prototypeInputs(TensorDescriptor input, PrecisionPolicy precision) {
        var primary = List.of(input);
        var ports = sides(primary, precision);
        if (ports.stream().allMatch(Side::optional)) return primary;
        var inputs = new ArrayList<>(primary);
        for (int i = 0; i < ports.size(); i++) {
            var port = ports.get(i);
            if (!port.optional()) {
                inputs.add(port.prototype());
                ports = sides(inputs, precision);
            }
        }
        return inputs;
    }

    /** Compatible side-port choices given the primary descriptor and sides already selected. */
    public List<Side> sides(List<TensorDescriptor> inputs, PrecisionPolicy precision) {
        var input = inputs.getFirst();
        var shape = input.shape();
        return switch (this) {
            case ADD, SUBTRACT, MULTIPLY, DIVIDE, GREATER_THAN, CONCAT, STACK ->
                    List.of(new Side(this == DIVIDE ? "denominator" : "right operand", false, input,
                            d -> compatibleMerge(this, input, d)));
            case GATHER, GATHER_ELEMENTS, GATHER_ND -> {
                var indexShape = this == GATHER ? Shape.of(1) : this == GATHER_ELEMENTS ? shape : Shape.of(1, 1);
                var operation = gatherOperation();
                yield List.of(new Side("indices", false, new TensorDescriptor(DataType.INT64, indexShape),
                        indices -> acceptsIndices(operation, input, indices)));
            }
            case IF -> List.of(exact("predicate", false, DataType.BOOL, Shape.scalar()),
                    exact("false input", false, input));
            case WHILE -> List.of(exact("counter", false, DataType.INT64, Shape.scalar()));
            case SCAN -> List.of(exact("sequence", false, input.withShape(scanSequence(shape))));
            case RNN_SCAN, GRU_SCAN, LSTM_SCAN -> List.of(exact("lengths", false, DataType.INT64, axes(shape, 1)));
            case BIDIRECTIONAL_RNN, BIDIRECTIONAL_GRU, BIDIRECTIONAL_LSTM ->
                    List.of(exact("lengths", true, DataType.INT64, axes(shape, 1)));
            case RNN_CELL, GRU_CELL, LSTM_CELL -> {
                var hidden = Shape.ofDimensions(shape.dimension(0), new StaticDimension(RECURRENT_WIDTH));
                var state = precision.parameterType();
                yield this == LSTM_CELL ? List.of(exact("hidden state", false, state, hidden), exact("cell state", false, state, hidden))
                        : List.of(exact("hidden state", false, state, hidden));
            }
            case LEARNED_POSITIONS, ROTARY_POSITIONS -> {
                var rows = axes(shape, 0, this == ROTARY_POSITIONS ? 2 : 1);
                yield List.of(exact("positions", true, DataType.INT64, rows), exact("mask", true, DataType.BOOL, rows));
            }
            case TRANSFORMER_ENCODER -> List.of(exact("padding mask", true, DataType.BOOL, axes(shape, 0, 1)));
            case SELF_ATTENTION -> List.of(attentionMask(shape, shape));
            case TRANSFORMER_DECODER -> {
                var sides = new ArrayList<Side>();
                sides.add(new Side("memory", true, null, d -> attentionSide(input, d)));
                sides.add(exact("padding mask", true, DataType.BOOL, axes(shape, 0, 1)));
                if (inputs.size() > 1 && inputs.get(1).dataType().isFloating()) {
                    sides.set(1, exact("query padding mask", true, DataType.BOOL, axes(shape, 0, 1)));
                    if (inputs.size() > 2)
                        sides.add(exact("memory padding mask", false, DataType.BOOL, axes(inputs.get(1).shape(), 0, 1)));
                }
                yield sides;
            }
            case CROSS_ATTENTION -> {
                var sides = new ArrayList<Side>();
                sides.add(new Side("key", false, input, d -> attentionSide(input, d)));
                if (inputs.size() > 1) {
                    var key = inputs.get(1).shape();
                    sides.add(new Side("value", false, inputs.get(1), d -> attentionSide(input, d)
                            && d.shape().dimension(1).equals(key.dimension(1))));
                    sides.add(attentionMask(shape, key));
                    if (inputs.size() > 3 && inputs.get(3).shape().rank() == 2)
                        sides.add(exact("key padding mask", false, DataType.BOOL, axes(key, 0, 1)));
                }
                yield sides;
            }
            default -> List.of();
        };
    }

    private static boolean compatibleMerge(LayerPreset preset, TensorDescriptor left, TensorDescriptor right) {
        if (!left.hasSameElementType(right)) return false;
        var a = left.shape();
        var b = right.shape();
        if (preset == STACK) return !a.isRanked() || !b.isRanked() || a.equals(b);
        if (preset == CONCAT) {
            if (a.equals(Shape.scalar()) || b.equals(Shape.scalar())) return false;
            if (!a.isRanked() || !b.isRanked()) return true;
            if (a.rank() != b.rank()) return false;
            for (int i = 0; i < a.rank() - 1; i++) {
                var leftAxis = a.dimension(i);
                var rightAxis = b.dimension(i);
                if (leftAxis.isStatic() && rightAxis.isStatic() && !leftAxis.equals(rightAxis)) return false;
            }
            return true;
        }
        try {
            ShapeBroadcast.broadcast(a, b);
            return true;
        } catch (IllegalArgumentException incompatible) {
            return false;
        }
    }

    private static Shape axes(Shape shape, int... axes) {
        return Shape.ofDimensions(IntStream.of(axes).mapToObj(shape::dimension)
                .toArray(Dimension[]::new));
    }

    private static Side exact(String role, boolean optional, DataType type, Shape shape) {
        return exact(role, optional, new TensorDescriptor(type, shape));
    }

    private static Side exact(String role, boolean optional, TensorDescriptor descriptor) {
        return new Side(role, optional, descriptor, descriptor::equals);
    }

    private static Side attentionMask(Shape query, Shape key) {
        var padding = axes(query, 0, 1);
        var allowed = Shape.ofDimensions(query.dimension(0), new StaticDimension(1), query.dimension(1), key.dimension(1));
        return new Side("padding or attention mask", true, null, d -> d.dataType() == DataType.BOOL
                && (d.shape().equals(padding) || d.shape().equals(allowed)));
    }

    private static boolean attentionSide(TensorDescriptor query, TensorDescriptor side) {
        return side.dataType().isFloating() && side.shape().isRanked() && side.shape().rank() == 3
                && side.shape().dimension(0).equals(query.shape().dimension(0));
    }

    /** Builds a real NN block. The returned source is also the authority for its result names and types. */
    public Model build(String name, List<TensorDescriptor> inputs, PrecisionPolicy precision) {
        return build(name, inputs, precision, null);
    }

    /** A Linear inserted on a typed internal edge may take its output width from that edge. */
    public Model build(String name, List<TensorDescriptor> inputs, PrecisionPolicy precision, TensorDescriptor requiredOutput) {
        var input = inputs.getFirst();
        var shape = input.shape();
        var type = input.dataType();
        switch (this) {
            case RNN_CELL: return Recurrent.rnnCell(name, input, RECURRENT_WIDTH, precision, INITIALIZATION);
            case GRU_CELL: return Recurrent.gruCell(name, input, RECURRENT_WIDTH, precision, INITIALIZATION);
            case LSTM_CELL: return Recurrent.lstmCell(name, input, RECURRENT_WIDTH, precision, INITIALIZATION);
            case BIDIRECTIONAL_RNN: return Recurrent.bidirectionalRnn(name, input, RECURRENT_WIDTH, RecurrentInitialState.ZERO,
                    lengths(inputs), precision, INITIALIZATION);
            case BIDIRECTIONAL_GRU: return Recurrent.bidirectionalGru(name, input, RECURRENT_WIDTH, RecurrentInitialState.ZERO,
                    lengths(inputs), precision, INITIALIZATION);
            case BIDIRECTIONAL_LSTM: return Recurrent.bidirectionalLstm(name, input, RECURRENT_WIDTH, RecurrentInitialState.ZERO,
                    lengths(inputs), precision, INITIALIZATION);
            case TOP_K: return Selection.topK(name, input, 1, -1, precision);
            case ADD, SUBTRACT, MULTIPLY, DIVIDE, GREATER_THAN, CONCAT, STACK: return merge(name, inputs, precision);
            case CLIP: return TensorBlocks.primitive(name, inputs,
                    new ElementwiseOperation.Clamp(ScalarValue.zero(type), ScalarValue.one(type)), precision);
            case LOG: return TensorBlocks.primitive(name, inputs, new Operation.Log(), precision);
            case EXP: return TensorBlocks.primitive(name, inputs, new Operation.Exp(), precision);
            case SCALE: return TensorBlocks.scaleShift(name, input, ScalarValue.one(type), ScalarValue.zero(type), precision);
            case IF: return conditional(name, inputs, precision);
            case WHILE: return countdown(name, inputs, precision);
            case SCAN: return scan(name, inputs, precision);
            default: break;
        }
        var b = Model.builder().precision(precision).inputExact(input).named(name);
        int rank = shape.isRanked() ? shape.rank() : 0;
        switch (this) {
            case LINEAR -> b.linear(requiredOutput == null ? LINEAR_WIDTH : lastStaticExtent(requiredOutput.shape(), LINEAR_WIDTH));
            case RELU -> b.relu();
            case TANH -> b.tanh();
            case SIGMOID -> b.sigmoid();
            case GELU -> b.gelu();
            case GELU_TANH -> b.geluTanhApproximation();
            case SILU -> b.silu();
            case LEAKY_RELU -> b.leakyRelu(.01);
            case ELU -> b.elu(1);
            case SOFTPLUS -> b.softplus();
            case SOFTMAX -> b.softmax(-1);
            case LOG_SOFTMAX -> b.logSoftmax(-1);
            case DROPOUT -> b.dropout(.25);
            case BATCH_NORM -> b.batchNorm(-1);
            case LAYER_NORM -> b.layerNorm(normalizationWidth(shape));
            case RMS_NORM -> b.rmsNorm(normalizationWidth(shape));
            case FLATTEN -> b.flatten(1, -1);
            case RESHAPE -> b.reshape(shape);
            case PERMUTE -> b.permute(IntStream.range(0, shape.rank()).toArray());
            case SQUEEZE -> b.squeeze(IntStream.range(0, rank)
                    .filter(i -> shape.dimension(i).equals(new StaticDimension(1))).findFirst().orElse(-1));
            case EXPAND_DIMS -> b.expandDims(0);
            case EXPAND -> b.expand(shape);
            case TILE -> b.tile(IntStream.range(0, rank).mapToLong(i -> 1).toArray());
            case SLICE -> b.sliceAxis(-1, 0, lastStaticExtent(shape, 1), 1);
            case PAD -> b.pad(new long[rank], new long[rank], ScalarValue.zero(type));
            case CAST -> b.cast(DataType.FLOAT32);
            case SUM -> b.sum(-1, false);
            case MEAN -> b.mean(-1, false);
            case MIN -> b.min(-1, false);
            case MAX -> b.max(-1, false);
            case PROD -> b.prod(-1, false);
            case LOG_SUM_EXP -> b.logSumExp(-1, false);
            case VARIANCE -> b.variance(-1, false);
            case STD -> b.standardDeviation(-1, false);
            case L1_NORM -> b.l1Norm(-1, false);
            case L2_NORM -> b.l2Norm(-1, false);
            case SELECT -> b.select(-1, 0);
            case ARG_MAX -> b.argMax(-1, false);
            case ARG_MIN -> b.argMin(-1, false);
            case ONE_HOT -> b.oneHot(10);
            case GATHER, GATHER_ELEMENTS, GATHER_ND -> appendGather(b.input("indices", inputs.get(1)));
            case ZEROS_LIKE -> b.zerosLike();
            case ONES_LIKE -> b.onesLike();
            case FULL -> b.full(shape, ScalarValue.zero(type));
            case IOTA -> b.iota(shape, -1, DataType.INT64);
            case EMBEDDING -> b.embedding(128, 32);
            case RNN -> b.rnn(RECURRENT_WIDTH);
            case GRU -> b.gru(RECURRENT_WIDTH);
            case LSTM -> b.lstm(RECURRENT_WIDTH);
            case RNN_SCAN -> b.rnn(new RecurrentOptions(RECURRENT_WIDTH, SequenceLengths.SHARED_INPUT));
            case GRU_SCAN -> b.gru(new RecurrentOptions(RECURRENT_WIDTH, SequenceLengths.SHARED_INPUT));
            case LSTM_SCAN -> b.lstm(new RecurrentOptions(RECURRENT_WIDTH, SequenceLengths.SHARED_INPUT));
            case LAST_TIME_STEP -> b.lastTimeStep();
            case CONV_1D -> b.conv1d(16, 3);
            case CONV_2D -> b.conv2d(16, 3, 3);
            case CONV_3D -> b.conv3d(16, 3, 3, 3);
            case MAX_POOL_1D -> b.maxPool1d(2);
            case MAX_POOL_2D -> b.maxPool2d(2, 2);
            case MAX_POOL_3D -> b.maxPool3d(2, 2, 2);
            case AVG_POOL_1D -> b.averagePool1d(2);
            case AVG_POOL_2D -> b.averagePool2d(2, 2);
            case AVG_POOL_3D -> b.averagePool3d(2, 2, 2);
            case GLOBAL_MAX_POOL_1D -> b.globalMaxPool1d();
            case GLOBAL_MAX_POOL_2D -> b.globalMaxPool2d();
            case GLOBAL_MAX_POOL_3D -> b.globalMaxPool3d();
            case GLOBAL_AVG_POOL_1D -> b.globalAveragePool1d();
            case GLOBAL_AVG_POOL_2D -> b.globalAveragePool2d();
            case GLOBAL_AVG_POOL_3D -> b.globalAveragePool3d();
            case LEARNED_POSITIONS, ROTARY_POSITIONS -> {
                String positions = null, mask = null;
                for (var side : inputs.subList(1, inputs.size())) {
                    if (side.dataType() == DataType.BOOL) { mask = "mask"; b.input(mask, side); }
                    else { positions = "positions"; b.input(positions, side); }
                }
                if (this == LEARNED_POSITIONS) b.learnedPositions(512, positions, mask);
                else b.rotaryPositions(10_000, positions, mask);
            }
            case FEED_FORWARD -> b.feedForward(64, FeedForward.Activation.GELU);
            case SELF_ATTENTION -> {
                var mask = mask(inputs, 1);
                var names = switch (mask) {
                    case NONE -> namedSides(b, inputs, 1);
                    case PADDING -> namedSides(b, inputs, 1, "valid");
                    case ATTENTION -> namedSides(b, inputs, 1, "allowed");
                };
                b.selfAttention(1, o -> o.mask(mask), names);
            }
            case CROSS_ATTENTION -> {
                b.input("key", inputs.get(1)).input("value", inputs.get(2));
                var mask = mask(inputs, 3);
                var names = switch (mask) {
                    case NONE -> namedSides(b, inputs, 3);
                    case PADDING -> namedSides(b, inputs, 3, "queryValid", "keyValid");
                    case ATTENTION -> namedSides(b, inputs, 3, "allowed");
                };
                b.crossAttention(1, "key", "value", o -> o.mask(mask), names);
            }
            case TRANSFORMER_ENCODER -> {
                boolean masked = inputs.size() > 1;
                var names = masked ? namedSides(b, inputs, 1, "valid") : namedSides(b, inputs, 1);
                b.transformerEncoder(1, 64, o -> o.paddingMask(masked), names);
            }
            case TRANSFORMER_DECODER -> {
                boolean memory = inputs.size() > 1 && inputs.get(1).dataType().isFloating();
                if (memory) {
                    b.input("memory", inputs.get(1));
                    boolean masked = inputs.size() > 2;
                    var names = masked ? namedSides(b, inputs, 2, "queryValid", "memoryValid") : namedSides(b, inputs, 2);
                    b.transformerDecoder(1, 64, "memory", o -> o.paddingMask(masked), names);
                } else {
                    boolean masked = inputs.size() > 1;
                    var names = masked ? namedSides(b, inputs, 1, "valid") : namedSides(b, inputs, 1);
                    b.transformerDecoder(1, 64, o -> o.paddingMask(masked), names);
                }
            }
            case IDENTITY -> b.identity();
            default -> throw new AssertionError(this);
        }
        return b.build();
    }

    private IndexOperation gatherOperation() {
        return switch (this) {
            case GATHER -> new IndexOperation.Gather(-1);
            case GATHER_ELEMENTS -> new IndexOperation.GatherElements(-1);
            case GATHER_ND -> new IndexOperation.GatherNd(0);
            default -> throw new AssertionError(this);
        };
    }

    private void appendGather(ModelBuilder builder) {
        switch (gatherOperation()) {
            case IndexOperation.Gather operation -> builder.gather("indices", operation.axis());
            case IndexOperation.GatherElements operation -> builder.gatherElements("indices", operation.axis());
            case IndexOperation.GatherNd operation -> builder.gatherNd("indices", operation.batchDimensions());
            default -> throw new AssertionError(this);
        }
    }

    private static boolean acceptsIndices(IndexOperation operation, TensorDescriptor data, TensorDescriptor indices) {
        try {
            IndexInference.infer(operation, List.of(data, indices));
            return true;
        } catch (IllegalArgumentException | IndexOutOfBoundsException incompatible) {
            return false;
        }
    }

    private static long normalizationWidth(Shape shape) {
        var width = shape.dimension(shape.rank() - 1);
        if (width instanceof StaticDimension fixed) return fixed.size();
        if (width instanceof DynamicDimension) return 1;
        throw new IllegalArgumentException("Set a concrete trailing input extent before adding normalization.");
    }

    private static long lastStaticExtent(Shape shape, long fallback) {
        return !shape.isRanked() || shape.rank() == 0 ? fallback : shape.dimension(shape.rank() - 1).staticSize().orElse(fallback);
    }

    private static Attention.Mask mask(List<TensorDescriptor> inputs, int firstMask) {
        if (inputs.size() == firstMask) return Attention.Mask.NONE;
        return inputs.get(firstMask).shape().rank() == 2 ? Attention.Mask.PADDING : Attention.Mask.ATTENTION;
    }

    private static SequenceLengths lengths(List<TensorDescriptor> inputs) {
        return inputs.size() == 1 ? SequenceLengths.FULL : SequenceLengths.SHARED_INPUT;
    }

    private static String[] namedSides(ModelBuilder builder, List<TensorDescriptor> inputs, int start, String... names) {
        if (inputs.size() != start + names.length)
            throw new IllegalArgumentException("Expected auxiliary ports " + List.of(names));
        for (int i = 0; i < names.length; i++) builder.input(names[i], inputs.get(start + i));
        return names;
    }

    private Model merge(String name, List<TensorDescriptor> inputs, PrecisionPolicy precision) {
        Operation operation = switch (this) {
            case ADD -> new Operation.Add();
            case SUBTRACT -> new Operation.Sub();
            case MULTIPLY -> new Operation.Mul();
            case DIVIDE -> new Operation.Div();
            case GREATER_THAN -> new ElementwiseOperation.GreaterThan();
            case CONCAT -> new IndexOperation.Concat(-1);
            case STACK -> new IndexOperation.Stack(-1);
            default -> throw new AssertionError(kind);
        };
        return TensorBlocks.primitive(name, inputs, operation, precision);
    }

    private static Model conditional(String name, List<TensorDescriptor> inputs, PrecisionPolicy precision) {
        var whenTrue = stateless(precision, inputs, data -> ForwardResult.of(data.getFirst()));
        var whenFalse = stateless(precision, inputs, data -> ForwardResult.of(data.getLast()));
        return ControlFlow.conditional(name, data -> data.get(1), whenTrue, whenFalse);
    }

    private static Model countdown(String name, List<TensorDescriptor> inputs, PrecisionPolicy precision) {
        var body = stateless(precision, inputs,
                data -> ForwardResult.of(List.of(data.getFirst(), data.getLast().sub(ScalarValue.int64(1)))));
        return ControlFlow.whileLoop(name, 2,
                data -> data.getLast().greaterThan(Tensor.scalar(ScalarValue.int64(0))), body);
    }

    private static Model scan(String name, List<TensorDescriptor> inputs, PrecisionPolicy precision) {
        var input = inputs.getFirst();
        var step = stateless(precision, List.of(input, input), data -> {
            var sum = data.getFirst().add(data.getLast());
            return ForwardResult.of(List.of(sum, sum));
        });
        return ControlFlow.scan(name, step, 1, List.of(inputs.getLast()), 0, false);
    }

    private static Model stateless(PrecisionPolicy precision, List<TensorDescriptor> inputs,
                                   Function<List<Tensor>, ForwardResult> definition) {
        return Model.define(precision, inputs, new StateSchema(List.of()), Map.of(),
                (data, state, mode) -> definition.apply(data));
    }

    private static Shape scanSequence(Shape input) {
        var axes = new ArrayList<>(input.dimensions());
        axes.addFirst(new StaticDimension(8));
        return Shape.ofDimensions(axes.toArray(Dimension[]::new));
    }
}
