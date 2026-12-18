package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.layers.Selection;
import io.github.pho001.synaptik.nn.layers.TensorBlocks;
import io.github.pho001.synaptik.nn.layers.recurrent.Recurrent;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentInitialState;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentOptions;
import io.github.pho001.synaptik.nn.layers.recurrent.SequenceLengths;
import io.github.pho001.synaptik.nn.layers.transformer.Attention;
import io.github.pho001.synaptik.nn.layers.transformer.FeedForward;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelBuilder;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.ShapeBroadcast;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.ArrayList;
import java.util.List;
import java.util.function.Predicate;
import java.util.stream.IntStream;

/** Typed recipes for the Studio palette; source declarations are produced by the NN factories. */
final class NativeBuilderLayers {
    record Side(String role, boolean optional, Predicate<TensorDescriptor> compatible) {}

    private NativeBuilderLayers() {}

    static List<Side> sides(String kind, List<TensorDescriptor> inputs, PrecisionPolicy precision) {
        var input = inputs.getFirst();
        var shape = input.shape();
        return switch (kind) {
            case "Add", "Subtract", "Multiply", "Divide", "Concat", "Stack" ->
                    List.of(new Side(kind.equals("Divide") ? "denominator" : "right operand", false,
                            d -> compatibleMerge(kind, input, d)));
            case "gather", "gatherElements", "gatherNd" -> List.of(new Side("indices", false,
                    d -> d.dataType() == DataType.INT32 || d.dataType() == DataType.INT64));
            case "RNNScan", "GRUScan", "LSTMScan" -> List.of(exact("lengths", false, DataType.INT64, axes(shape, 1)));
            case "BidirectionalRNN", "BidirectionalGRU", "BidirectionalLSTM" ->
                    List.of(exact("lengths", true, DataType.INT64, axes(shape, 1)));
            case "RNNCell", "GRUCell", "LSTMCell" -> {
                var hidden = Shape.ofDimensions(shape.dimension(0), new StaticDimension(32));
                var state = precision.parameterType();
                yield kind.equals("LSTMCell") ? List.of(exact("hidden state", false, state, hidden), exact("cell state", false, state, hidden))
                        : List.of(exact("hidden state", false, state, hidden));
            }
            case "LearnedPositions", "RotaryPositions" -> {
                var rows = axes(shape, 0, kind.equals("RotaryPositions") ? 2 : 1);
                yield List.of(exact("positions", true, DataType.INT64, rows), exact("mask", true, DataType.BOOL, rows));
            }
            case "TransformerEncoder" -> List.of(exact("padding mask", true, DataType.BOOL, axes(shape, 0, 1)));
            case "SelfAttention" -> List.of(attentionMask(shape, shape));
            case "TransformerDecoder" -> {
                var sides = new ArrayList<Side>();
                sides.add(new Side("memory", true, d -> attentionSide(input, d)));
                sides.add(exact("padding mask", true, DataType.BOOL, axes(shape, 0, 1)));
                if (inputs.size() > 1 && inputs.get(1).dataType().isFloating()) {
                    sides.set(1, exact("query padding mask", true, DataType.BOOL, axes(shape, 0, 1)));
                    if (inputs.size() > 2)
                        sides.add(exact("memory padding mask", false, DataType.BOOL, axes(inputs.get(1).shape(), 0, 1)));
                }
                yield sides;
            }
            case "CrossAttention" -> {
                var sides = new ArrayList<Side>();
                sides.add(new Side("key", false, d -> attentionSide(input, d)));
                sides.add(new Side("value", false, d -> attentionSide(input, d)
                        && d.shape().dimension(1).equals(inputs.get(1).shape().dimension(1))));
                if (inputs.size() > 1) {
                    var key = inputs.get(1).shape();
                    sides.add(attentionMask(shape, key));
                    if (inputs.size() > 3 && inputs.get(3).shape().rank() == 2)
                        sides.add(exact("key padding mask", false, DataType.BOOL, axes(key, 0, 1)));
                }
                yield sides;
            }
            default -> List.of();
        };
    }

    private static boolean compatibleMerge(String kind, TensorDescriptor left, TensorDescriptor right) {
        if (left.dataType() != right.dataType()) return false;
        var a = left.shape();
        var b = right.shape();
        if (kind.equals("Stack")) return !a.isRanked() || !b.isRanked() || a.equals(b);
        if (kind.equals("Concat")) {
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
        return new Side(role, optional, new TensorDescriptor(type, shape)::equals);
    }

    private static Side attentionMask(Shape query, Shape key) {
        var padding = axes(query, 0, 1);
        var allowed = Shape.ofDimensions(query.dimension(0), new StaticDimension(1), query.dimension(1), key.dimension(1));
        return new Side("padding or attention mask", true, d -> d.dataType() == DataType.BOOL
                && (d.shape().equals(padding) || d.shape().equals(allowed)));
    }

    private static boolean attentionSide(TensorDescriptor query, TensorDescriptor side) {
        return side.dataType().isFloating() && side.shape().isRanked() && side.shape().rank() == 3
                && side.shape().dimension(0).equals(query.shape().dimension(0));
    }

    static Model build(String kind, String name, List<TensorDescriptor> inputs, PrecisionPolicy precision) {
        var input = inputs.getFirst();
        var shape = input.shape();
        var type = input.dataType();
        var initialization = InitializationOptions.defaults(0);
        switch (kind) {
            case "RNNCell": return Recurrent.rnnCell(name, input, 32, precision, initialization);
            case "GRUCell": return Recurrent.gruCell(name, input, 32, precision, initialization);
            case "LSTMCell": return Recurrent.lstmCell(name, input, 32, precision, initialization);
            case "BidirectionalRNN": return Recurrent.bidirectionalRnn(name, input, 32, RecurrentInitialState.ZERO,
                    lengths(inputs), precision, initialization);
            case "BidirectionalGRU": return Recurrent.bidirectionalGru(name, input, 32, RecurrentInitialState.ZERO,
                    lengths(inputs), precision, initialization);
            case "BidirectionalLSTM": return Recurrent.bidirectionalLstm(name, input, 32, RecurrentInitialState.ZERO,
                    lengths(inputs), precision, initialization);
            case "topK": return Selection.topK(name, input, 1, -1, precision);
            case "Add", "Subtract", "Multiply", "Divide", "Concat", "Stack": return merge(kind, name, inputs, precision);
            default: break;
        }
        var b = Model.builder().precision(precision).inputExact(input).named(name);
        var activation = BuilderLayerCatalog.activation(kind);
        if (activation != null) {
            activation.append().accept(b);
            return b.build();
        }
        int rank = shape.isRanked() ? shape.rank() : 0;
        switch (kind) {
            case "Linear" -> b.linear(32);
            case "Dropout" -> b.dropout(.25);
            case "BatchNorm" -> b.batchNorm(-1);
            case "LayerNorm" -> b.layerNorm(lastStaticExtent(shape, rank));
            case "RMSNorm" -> b.rmsNorm(lastStaticExtent(shape, rank));
            case "Flatten" -> b.flatten(1, -1);
            case "Reshape" -> b.reshape(shape);
            case "Permute" -> b.permute(IntStream.range(0, rank).toArray());
            case "Squeeze" -> b.squeeze(IntStream.range(0, rank)
                    .filter(i -> shape.dimension(i).equals(new StaticDimension(1))).findFirst().orElse(-1));
            case "ExpandDims" -> b.expandDims(0);
            case "Expand" -> b.expand(shape);
            case "Tile" -> b.tile(IntStream.range(0, rank).mapToLong(i -> 1).toArray());
            case "SliceAxis" -> b.sliceAxis(-1, 0, lastStaticExtent(shape, rank), 1);
            case "Pad" -> b.pad(new long[rank], new long[rank], ScalarValue.zero(type));
            case "Cast" -> b.cast(DataType.FLOAT32);
            case "Sum" -> b.sum(-1, false);
            case "Mean" -> b.mean(-1, false);
            case "Min" -> b.min(-1, false);
            case "Max" -> b.max(-1, false);
            case "Prod" -> b.prod(-1, false);
            case "LogSumExp" -> b.logSumExp(-1, false);
            case "Variance" -> b.variance(-1, false);
            case "StandardDeviation" -> b.standardDeviation(-1, false);
            case "L1Norm" -> b.l1Norm(-1, false);
            case "L2Norm" -> b.l2Norm(-1, false);
            case "Select" -> b.select(-1, 0);
            case "ArgMax" -> b.argMax(-1, false);
            case "ArgMin" -> b.argMin(-1, false);
            case "OneHot" -> b.oneHot(10);
            case "gather" -> b.input("indices", inputs.get(1)).gather("indices", -1);
            case "gatherElements" -> b.input("indices", inputs.get(1)).gatherElements("indices", -1);
            case "gatherNd" -> b.input("indices", inputs.get(1)).gatherNd("indices", 0);
            case "ZerosLike" -> b.zerosLike();
            case "OnesLike" -> b.onesLike();
            case "Full" -> b.full(shape, ScalarValue.zero(type));
            case "Iota" -> b.iota(shape, -1, DataType.INT64);
            case "Embedding" -> b.embedding(128, 32);
            case "RNN" -> b.rnn(32);
            case "GRU" -> b.gru(32);
            case "LSTM" -> b.lstm(32);
            case "RNNScan" -> b.rnn(new RecurrentOptions(32, SequenceLengths.SHARED_INPUT));
            case "GRUScan" -> b.gru(new RecurrentOptions(32, SequenceLengths.SHARED_INPUT));
            case "LSTMScan" -> b.lstm(new RecurrentOptions(32, SequenceLengths.SHARED_INPUT));
            case "LastTimeStep" -> b.lastTimeStep();
            case "Conv1d" -> b.conv1d(16, 3);
            case "Conv2d" -> b.conv2d(16, 3, 3);
            case "Conv3d" -> b.conv3d(16, 3, 3, 3);
            case "MaxPool1d" -> b.maxPool1d(2);
            case "MaxPool2d" -> b.maxPool2d(2, 2);
            case "MaxPool3d" -> b.maxPool3d(2, 2, 2);
            case "AveragePool1d" -> b.averagePool1d(2);
            case "AveragePool2d" -> b.averagePool2d(2, 2);
            case "AveragePool3d" -> b.averagePool3d(2, 2, 2);
            case "GlobalMaxPool1d" -> b.globalMaxPool1d();
            case "GlobalMaxPool2d" -> b.globalMaxPool2d();
            case "GlobalMaxPool3d" -> b.globalMaxPool3d();
            case "GlobalAveragePool1d" -> b.globalAveragePool1d();
            case "GlobalAveragePool2d" -> b.globalAveragePool2d();
            case "GlobalAveragePool3d" -> b.globalAveragePool3d();
            case "LearnedPositions", "RotaryPositions" -> {
                String positions = null, mask = null;
                for (var side : inputs.subList(1, inputs.size())) {
                    if (side.dataType() == DataType.BOOL) { mask = "mask"; b.input(mask, side); }
                    else { positions = "positions"; b.input(positions, side); }
                }
                if (kind.equals("LearnedPositions")) b.learnedPositions(512, positions, mask);
                else b.rotaryPositions(10_000, positions, mask);
            }
            case "FeedForward" -> b.feedForward(64, FeedForward.Activation.GELU);
            case "SelfAttention" -> b.selfAttention(1, o -> o.mask(mask(inputs, 1)), namedSides(b, inputs, 1));
            case "CrossAttention" -> {
                b.input("key", inputs.get(1)).input("value", inputs.get(2));
                b.crossAttention(1, "key", "value", o -> o.mask(mask(inputs, 3)), namedSides(b, inputs, 3));
            }
            case "TransformerEncoder" -> b.transformerEncoder(1, 64, o -> o.paddingMask(inputs.size() > 1), namedSides(b, inputs, 1));
            case "TransformerDecoder" -> {
                boolean memory = inputs.size() > 1 && inputs.get(1).dataType().isFloating();
                if (memory) {
                    b.input("memory", inputs.get(1));
                    b.transformerDecoder(1, 64, "memory", o -> o.paddingMask(inputs.size() > 2), namedSides(b, inputs, 2));
                } else b.transformerDecoder(1, 64, o -> o.paddingMask(inputs.size() > 1), namedSides(b, inputs, 1));
            }
            case "Identity" -> b.identity();
            default -> throw new IllegalArgumentException("Unsupported Studio layer: " + kind);
        }
        return b.build();
    }

    private static long lastStaticExtent(Shape shape, int rank) {
        return rank == 0 ? 1 : shape.dimension(rank - 1).staticSize().orElse(1);
    }

    private static Attention.Mask mask(List<TensorDescriptor> inputs, int firstMask) {
        if (inputs.size() == firstMask) return Attention.Mask.NONE;
        return inputs.get(firstMask).shape().rank() == 2 ? Attention.Mask.PADDING : Attention.Mask.ATTENTION;
    }

    private static SequenceLengths lengths(List<TensorDescriptor> inputs) {
        return inputs.size() == 1 ? SequenceLengths.FULL : SequenceLengths.SHARED_INPUT;
    }

    private static String[] namedSides(ModelBuilder builder, List<TensorDescriptor> inputs, int start) {
        var names = new String[inputs.size() - start];
        for (int i = start; i < inputs.size(); i++) {
            names[i - start] = "mask_" + (i - start);
            builder.input(names[i - start], inputs.get(i));
        }
        return names;
    }

    private static Model merge(String kind, String name, List<TensorDescriptor> inputs, PrecisionPolicy precision) {
        Operation operation = switch (kind) {
            case "Add" -> new Operation.Add();
            case "Subtract" -> new Operation.Sub();
            case "Multiply" -> new Operation.Mul();
            case "Divide" -> new Operation.Div();
            case "Concat" -> new IndexOperation.Concat(-1);
            case "Stack" -> new IndexOperation.Stack(-1);
            default -> throw new AssertionError(kind);
        };
        return TensorBlocks.primitive(name, inputs, operation, precision);
    }
}
