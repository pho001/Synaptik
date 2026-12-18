package io.github.pho001.synaptik.artifact.internal;

import io.github.pho001.synaptik.artifact.internal.RevisionModels.ActivationVersion;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.internal.ActivationStep;
import io.github.pho001.synaptik.nn.internal.AxisReduction;
import io.github.pho001.synaptik.nn.layers.recurrent.Recurrent;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentInitialState;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentOptions;
import io.github.pho001.synaptik.nn.layers.recurrent.SequenceLengths;
import io.github.pho001.synaptik.nn.layers.transformer.Attention;
import io.github.pho001.synaptik.nn.layers.transformer.FeedForward;
import io.github.pho001.synaptik.nn.layers.transformer.Positions;
import io.github.pho001.synaptik.nn.layers.transformer.TransformerDecoder;
import io.github.pho001.synaptik.nn.layers.transformer.TransformerEncoder;
import io.github.pho001.synaptik.nn.layers.transformer.TransformerNormalization;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelBuilder;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.CastValueConversions;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.AveragePool1dAttrs;
import io.github.pho001.synaptik.tensor.operation.AveragePool2dAttrs;
import io.github.pho001.synaptik.tensor.operation.AveragePool3dAttrs;
import io.github.pho001.synaptik.tensor.operation.Conv1dAttrs;
import io.github.pho001.synaptik.tensor.operation.Conv2dAttrs;
import io.github.pho001.synaptik.tensor.operation.Conv3dAttrs;
import io.github.pho001.synaptik.tensor.operation.MaxPool1dAttrs;
import io.github.pho001.synaptik.tensor.operation.MaxPool2dAttrs;
import io.github.pho001.synaptik.tensor.operation.MaxPool3dAttrs;
import io.github.pho001.synaptik.tensor.operation.RecurrentDirection;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.PoolPadding;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.TransposedConvolution;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.ExpressionDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/** Interprets supported stored NN options using the existing NN construction interface. */
final class RevisionLayers {
    private RevisionLayers() {}

    static void append(ModelBuilder builder, ModelStructure node, String name, ActivationVersion activations) {
        Map<String, String> a = options(node);
        String kind = node.layer().kind();
        builder.named(name);
        var activation = ActivationStep.forKind(kind);
        if (activation != null) {
            String value = activation.value(a);
            if (activation == ActivationStep.SOFTPLUS && activations == ActivationVersion.BEFORE_SOFTPLUS_FIX) {
                builder.then(x -> x.maximum(ScalarValue.zero(x.descriptor().dataType())).add(x.abs().neg().exp().log1p()));
            } else if (activations != ActivationVersion.CURRENT
                    && (activation == ActivationStep.LEAKY_RELU || activation == ActivationStep.ELU)) {
                double coefficient = Double.parseDouble(value);
                builder.then(x -> legacyNegativeBranch(x, coefficient, activation == ActivationStep.ELU, activations));
            } else activation.append(builder, value);
            return;
        }
        var reduction = AxisReduction.forKind(kind);
        if (reduction != null) {
            reduction.append(builder, axes(a, "axes"), flag(a, "keepDimensions", false));
            return;
        }
        switch (kind.toLowerCase(Locale.ROOT)) {
            case "linear" -> builder.linear(number(a, "outFeatures"), flag(a, "bias", true));
            case "embedding" -> builder.embedding(number(a, "vocabularySize"), number(a, "embeddingSize"));
            case "dropout" -> builder.dropout(decimal(a, "probability", .25));
            case "batchnorm" -> builder.batchNorm(integer(a, "channelAxis", -1),
                    decimal(a, "momentum", .1), decimal(a, "epsilon", 1e-5));
            case "layernorm" -> builder.layerNorm(shape(a, "normalizedShape"), decimal(a, "epsilon", 1e-5));
            case "rmsnorm" -> builder.rmsNorm(shape(a, "normalizedShape"), decimal(a, "epsilon", 1e-5));
            case "groupnorm" -> builder.groupNorm(number(a, "groups"), decimal(a, "epsilon", 1e-5));
            case "instancenorm" -> builder.instanceNorm(decimal(a, "epsilon", 1e-5));
            case "flatten" -> builder.flatten(integer(a, "startAxis", 1), integer(a, "endAxis", -1));
            case "reshape" -> builder.reshape(targetShape(node, a.get("shape")));
            case "permute" -> builder.permute(axes(a, "axes"));
            case "squeeze" -> builder.squeeze(integer(a, "axis", -1));
            case "expanddims" -> builder.expandDims(integer(a, "axis", -1));
            case "expand" -> builder.expand(targetShape(node, a.get("shape")));
            case "tile" -> builder.tile(extents(a, "repeats"));
            case "sliceaxis" -> builder.sliceAxis(integer(a, "axis", -1), number(a, "start", 0),
                    number(a, "end"), number(a, "step", 1));
            case "pad" -> builder.pad(extents(a, "before"), extents(a, "after"),
                    scalar(a.get("value"), declaredPort(node, true).dataType()));
            case "cast" -> builder.cast(type(a, "targetType", DataType.FLOAT32));
            case "select" -> builder.select(integer(a, "axis", -1), number(a, "index", 0));
            case "gather" -> builder.gather(requiredSide(node, 0, "indices"), integer(a, "axis", -1));
            case "gatherelements" -> builder.gatherElements(requiredSide(node, 0, "indices"), integer(a, "axis", -1));
            case "gathernd" -> builder.gatherNd(requiredSide(node, 0, "indices"), integer(a, "batchDimensions", 0));
            case "onehot" -> builder.oneHot(number(a, "depth"));
            case "argmax" -> builder.argMax(integer(a, "axis", -1), flag(a, "keepDimensions", false));
            case "argmin" -> builder.argMin(integer(a, "axis", -1), flag(a, "keepDimensions", false));
            case "topkvalues" -> builder.topKValues(number(a, "k"), integer(a, "axis", -1));
            case "topkindices" -> builder.topKIndices(number(a, "k"), integer(a, "axis", -1));
            case "zeroslike" -> builder.zerosLike();
            case "oneslike" -> builder.onesLike();
            case "full" -> builder.full(targetShape(node, a.get("shape")),
                    scalar(a.get("value"), type(a, "valueType", declaredPort(node, false).dataType())));
            case "iota" -> builder.iota(targetShape(node, a.get("shape")), integer(a, "axis", -1), type(a, "type", DataType.INT64));
            case "lasttimestep" -> builder.lastTimeStep();
            case "finalhidden" -> builder.finalHidden();
            case "conv1d" -> builder.conv1d(number(a, "outChannels"), number(a, "kernelWidth"),
                    new Conv1dAttrs(number(a, "stride", 1), number(a, "padding", 0),
                            number(a, "dilation", 1), number(a, "groups", 1)), flag(a, "bias", true));
            case "conv2d" -> builder.conv2d(number(a, "outChannels"), number(a, "kernelHeight"), number(a, "kernelWidth"),
                    new Conv2dAttrs(number(a, "strideHeight", 1), number(a, "strideWidth", 1),
                            number(a, "paddingHeight", 0), number(a, "paddingWidth", 0),
                            number(a, "dilationHeight", 1), number(a, "dilationWidth", 1), number(a, "groups", 1)),
                    flag(a, "bias", true));
            case "conv3d" -> builder.conv3d(number(a, "outChannels"), number(a, "kernelDepth"),
                    number(a, "kernelHeight"), number(a, "kernelWidth"),
                    new Conv3dAttrs(number(a, "strideDepth", 1), number(a, "strideHeight", 1), number(a, "strideWidth", 1),
                            number(a, "paddingDepth", 0), number(a, "paddingHeight", 0), number(a, "paddingWidth", 0),
                            number(a, "dilationDepth", 1), number(a, "dilationHeight", 1), number(a, "dilationWidth", 1),
                            number(a, "groups", 1)), flag(a, "bias", true));
            case "convtranspose" -> {
                var axes = new ArrayList<TransposedConvolution.Axis>();
                int rank = convolutionShape(node, true).rank() - 2;
                for (int i = 0; i < rank; i++) {
                    String prefix = "axis." + i + ".";
                    axes.add(new TransposedConvolution.Axis(number(a, prefix + "stride"), number(a, prefix + "dilation"),
                            number(a, prefix + "before"), number(a, prefix + "after"), number(a, prefix + "outputPadding"),
                            number(a, prefix + "outputSize"), number(a, prefix + "kernel")));
                }
                var padding = a.get("padding");
                if (padding == null) throw new IllegalArgumentException(node.layer().name() + " needs a padding mode");
                builder.convTranspose(number(a, "outChannels"), new TransposedConvolution(axes,
                        PoolPadding.valueOf(padding), number(a, "groups"), flag(a, "bias", true)));
            }
            case "maxpool1d" -> builder.maxPool1d(new MaxPool1dAttrs(number(a, "kernelWidth"),
                    number(a, "strideWidth", 1), number(a, "paddingWidth", 0), number(a, "dilationWidth", 1),
                    flag(a, "ceilMode", false)));
            case "averagepool1d" -> builder.averagePool1d(new AveragePool1dAttrs(number(a, "kernelWidth"),
                    number(a, "strideWidth", 1), number(a, "paddingWidth", 0), number(a, "dilationWidth", 1),
                    flag(a, "ceilMode", false)));
            case "maxpool2d" -> builder.maxPool2d(new MaxPool2dAttrs(number(a, "kernelHeight"), number(a, "kernelWidth"),
                    number(a, "strideHeight", 1), number(a, "strideWidth", 1), number(a, "paddingHeight", 0),
                    number(a, "paddingWidth", 0), number(a, "dilationHeight", 1), number(a, "dilationWidth", 1),
                    flag(a, "ceilMode", false)));
            case "averagepool2d" -> builder.averagePool2d(new AveragePool2dAttrs(number(a, "kernelHeight"), number(a, "kernelWidth"),
                    number(a, "strideHeight", 1), number(a, "strideWidth", 1), number(a, "paddingHeight", 0),
                    number(a, "paddingWidth", 0), number(a, "dilationHeight", 1), number(a, "dilationWidth", 1),
                    flag(a, "ceilMode", false)));
            case "maxpool3d" -> builder.maxPool3d(new MaxPool3dAttrs(
                    number(a, "kernelDepth"), number(a, "kernelHeight"), number(a, "kernelWidth"),
                    number(a, "strideDepth", 1), number(a, "strideHeight", 1), number(a, "strideWidth", 1),
                    number(a, "paddingDepth", 0), number(a, "paddingHeight", 0), number(a, "paddingWidth", 0),
                    number(a, "dilationDepth", 1), number(a, "dilationHeight", 1), number(a, "dilationWidth", 1),
                    flag(a, "ceilMode", false)));
            case "averagepool3d" -> builder.averagePool3d(new AveragePool3dAttrs(
                    number(a, "kernelDepth"), number(a, "kernelHeight"), number(a, "kernelWidth"),
                    number(a, "strideDepth", 1), number(a, "strideHeight", 1), number(a, "strideWidth", 1),
                    number(a, "paddingDepth", 0), number(a, "paddingHeight", 0), number(a, "paddingWidth", 0),
                    number(a, "dilationDepth", 1), number(a, "dilationHeight", 1), number(a, "dilationWidth", 1),
                    flag(a, "ceilMode", false)));
            case "globalmaxpool1d" -> builder.globalMaxPool1d();
            case "globalaveragepool1d" -> builder.globalAveragePool1d();
            case "globalmaxpool2d" -> builder.globalMaxPool2d();
            case "globalaveragepool2d" -> builder.globalAveragePool2d();
            case "globalmaxpool3d" -> builder.globalMaxPool3d();
            case "globalaveragepool3d" -> builder.globalAveragePool3d();
            case "rnn" -> builder.rnn(recurrent(a, SequenceLengths.FULL));
            case "gru" -> builder.gru(recurrent(a, SequenceLengths.FULL));
            case "lstm" -> builder.lstm(recurrent(a, SequenceLengths.FULL));
            case "rnnscan" -> builder.rnn(recurrent(a, SequenceLengths.SHARED_INPUT));
            case "gruscan" -> builder.gru(recurrent(a, SequenceLengths.SHARED_INPUT));
            case "lstmscan" -> builder.lstm(recurrent(a, SequenceLengths.SHARED_INPUT));
            case "learnedpositions" -> builder.learnedPositions(number(a, "maxLength"), positionSide(node, true), positionSide(node, false));
            case "rotarypositions" -> builder.rotaryPositions(decimal(a, "base", 10_000), positionSide(node, true), positionSide(node, false));
            case "transformerencoder" -> builder.transformerEncoder(integer(a, "heads", 2), number(a, "feedForwardSize"),
                    o -> encoder(o, a), sides(node));
            case "transformerdecoder" -> {
                String[] side = sides(node);
                int heads = integer(a, "heads", 2);
                long width = number(a, "feedForwardSize");
                if (hasMemory(side.length + 1, a))
                    builder.transformerDecoder(heads, width, side[0], o -> decoder(o, a), Arrays.copyOfRange(side, 1, side.length));
                else builder.transformerDecoder(heads, width, o -> decoder(o, a), side);
            }
            case "selfattention" -> builder.selfAttention(integer(a, "heads", 1), o -> attention(o, a), sides(node));
            case "crossattention" -> {
                String[] side = sides(node);
                if (side.length < 2) throw new IllegalArgumentException(name + ": CrossAttention needs key and value inputs");
                builder.crossAttention(integer(a, "heads", 1), side[0], side[1], o -> attention(o, a),
                        Arrays.copyOfRange(side, 2, side.length));
            }
            case "feedforward" -> builder.feedForward(number(a, "hiddenSize"), o -> o.activation(activation(a))
                    .bias(flag(a, "bias", true)).dropout(decimal(a, "dropout", 0)));
            default -> throw new IllegalArgumentException("Unsupported NN declaration " + node.layer().kind() + " at " + node.layer().name());
        }
    }

    private static String positionSide(ModelStructure node, boolean positions) {
        var attributes = node.attributes();
        boolean explicit = flag(attributes, "explicitPositions", false);
        if (positions) return explicit ? requiredSide(node, 0, "positions") : null;
        return flag(attributes, "mask", flag(attributes, "paddingMask", false))
                ? requiredSide(node, explicit ? 1 : 0, "mask") : null;
    }

    private static TensorDescriptor declaredPort(ModelStructure node, boolean input) {
        var ports = input ? node.layer().inputs() : node.layer().outputs();
        if (ports.isEmpty())
            throw new IllegalArgumentException(node.layer().name() + " needs a declared " + (input ? "input" : "output"));
        return ports.getFirst();
    }

    private static Shape convolutionShape(ModelStructure node, boolean input) {
        var shape = declaredPort(node, input).shape();
        if (!shape.isRanked() || shape.rank() < 2)
            throw new IllegalArgumentException(node.layer().name() + " needs a channel axis on its " + (input ? "input" : "output"));
        return shape;
    }

    private static String requiredSide(ModelStructure node, int side, String role) {
        var value = node.attributes().get("input/" + (side + 1));
        if (value == null || value.isBlank())
            throw new IllegalArgumentException(node.layer().name() + " needs a named " + role + " input");
        return value;
    }

    static Model multiplePorts(ModelStructure node, String name, List<TensorDescriptor> inputs,
                               PrecisionPolicy precision, InitializationOptions initialization) {
        var a = options(node);
        var input = inputs.getFirst();
        Model model = switch (node.layer().kind()) {
            case "LearnedPositions" -> Positions.learned(name, input, number(a, "maxLength"),
                    flag(a, "explicitPositions", false), flag(a, "mask", flag(a, "paddingMask", false)),
                    precision, initialization);
            case "RotaryPositions" -> Positions.rotaryModel(name, input, flag(a, "explicitPositions", false),
                    flag(a, "mask", flag(a, "paddingMask", false)), decimal(a, "base", 10_000), precision);
            case "RNNCell" -> Recurrent.rnnCell(name, input, number(a, "hiddenSize"), precision, initialization);
            case "GRUCell" -> Recurrent.gruCell(name, input, number(a, "hiddenSize"), precision, initialization);
            case "LSTMCell" -> Recurrent.lstmCell(name, input, number(a, "hiddenSize"), precision, initialization);
            case "BidirectionalRNN" -> Recurrent.bidirectionalRnn(name, input, number(a, "hiddenSize"),
                    initialState(a), bidirectionalLengths(a), precision, initialization);
            case "BidirectionalGRU" -> Recurrent.bidirectionalGru(name, input, number(a, "hiddenSize"),
                    initialState(a), bidirectionalLengths(a), precision, initialization);
            case "BidirectionalLSTM" -> Recurrent.bidirectionalLstm(name, input, number(a, "hiddenSize"),
                    initialState(a), bidirectionalLengths(a), precision, initialization);
            default -> throw new IllegalArgumentException("Unsupported NN declaration " + node.layer().kind());
        };
        if (!model.inputDescriptors().equals(inputs))
            throw new IllegalArgumentException(name + " needs inputs " + model.inputDescriptors());
        return model;
    }

    static Model attentionBlock(ModelStructure node, String name, List<TensorDescriptor> inputs,
                                PrecisionPolicy precision, InitializationOptions initialization) {
        var a = options(node);
        int heads = integer(a, "heads", 1);
        TensorDescriptor input = inputs.getFirst();
        return switch (node.layer().kind()) {
            case "TransformerEncoder" -> TransformerEncoder.create(name, input,
                    encoder(TransformerEncoder.Options.defaults(heads, number(a, "feedForwardSize"), precision, initialization.seed())
                            .initialization(initialization), a));
            case "TransformerDecoder" -> {
                var options = decoder(TransformerDecoder.Options.defaults(heads, number(a, "feedForwardSize"), precision, initialization.seed())
                        .initialization(initialization), a);
                yield hasMemory(inputs.size(), a) ? TransformerDecoder.create(name, input, inputs.get(1), options)
                        : TransformerDecoder.create(name, input, options);
            }
            case "SelfAttention" -> Attention.self(name, input,
                    attention(Attention.Options.defaults(heads, precision, initialization.seed()).initialization(initialization), a));
            case "CrossAttention" -> {
                if (inputs.size() < 3) throw new IllegalArgumentException(name + ": CrossAttention needs key and value inputs");
                yield Attention.cross(name, input, inputs.get(1), inputs.get(2),
                        attention(Attention.Options.defaults(heads, precision, initialization.seed()).initialization(initialization), a));
            }
            default -> throw new IllegalArgumentException("Unsupported attention block " + node.layer().kind());
        };
    }

    private static boolean hasMemory(int inputs, Map<String, String> options) {
        return inputs > (flag(options, "paddingMask", false) ? 2 : 1);
    }

    private static TransformerEncoder.Options encoder(TransformerEncoder.Options opts, Map<String, String> a) {
        return opts.normalization(normalization(a)).feedForward(activation(a)).dropout(decimal(a, "dropout", 0))
                .attentionDropout(decimal(a, "attentionDropout", 0)).causal(flag(a, "causal", false))
                .paddingMask(flag(a, "paddingMask", false)).rotary(flag(a, "rotary", false))
                .rotaryBase(decimal(a, "rotaryBase", 10_000)).epsilon(decimal(a, "epsilon", 1e-5));
    }

    private static TransformerDecoder.Options decoder(TransformerDecoder.Options opts, Map<String, String> a) {
        return opts.normalization(normalization(a)).feedForward(activation(a)).dropout(decimal(a, "dropout", 0))
                .attentionDropout(decimal(a, "attentionDropout", 0)).paddingMask(flag(a, "paddingMask", false))
                .rotary(flag(a, "rotary", false)).rotaryBase(decimal(a, "rotaryBase", 10_000)).epsilon(decimal(a, "epsilon", 1e-5));
    }

    private static Attention.Options attention(Attention.Options opts, Map<String, String> a) {
        return opts.bias(flag(a, "bias", true)).causal(flag(a, "causal", false)).dropout(decimal(a, "dropout", 0))
                .mask(Attention.Mask.valueOf(a.getOrDefault("mask", "NONE"))).rotary(flag(a, "rotary", false))
                .rotaryBase(decimal(a, "rotaryBase", 10_000)).returnWeights(flag(a, "returnWeights", false));
    }

    private static TransformerNormalization normalization(Map<String, String> options) {
        return TransformerNormalization.valueOf(options.getOrDefault("normalization", "LAYER_NORM"));
    }

    private static FeedForward.Activation activation(Map<String, String> options) {
        return FeedForward.Activation.valueOf(options.getOrDefault("feedForward", options.getOrDefault("activation", "GELU")));
    }

    private static RecurrentOptions recurrent(Map<String, String> a, SequenceLengths lengths) {
        return new RecurrentOptions(number(a, "hiddenSize"),
                RecurrentDirection.valueOf(a.getOrDefault("direction", "FORWARD")),
                initialState(a), lengths);
    }

    private static SequenceLengths bidirectionalLengths(Map<String, String> options) {
        return flag(options, "lengthAware", false) ? SequenceLengths.SHARED_INPUT : SequenceLengths.FULL;
    }

    private static RecurrentInitialState initialState(Map<String, String> options) {
        return RecurrentInitialState.valueOf(options.getOrDefault("initialState", "ZERO"));
    }

    static String[] sides(ModelStructure node) {
        var names = new java.util.ArrayList<String>();
        for (int port = 1; node.attributes().containsKey("input/" + port); port++) {
            names.add(node.attributes().get("input/" + port));
        }
        return names.toArray(String[]::new);
    }

    static Map<String, String> options(ModelStructure node) {
        var result = new LinkedHashMap<String, String>();
        String configuration = node.attributes().get("configuration");
        if (configuration != null && configuration.indexOf('[') > 0 && configuration.endsWith("]")) {
            // Spatial attributes in older NN metadata use the record's printed form.
            // Only keyed fields are copied; the typed constructors check their semantics.
            String record = configuration.substring(configuration.indexOf('[') + 1, configuration.length() - 1);
            if (node.layer().kind().equals("ConvTranspose") && record.startsWith("axes=[Axis[")) {
                int end = record.indexOf("]], ");
                if (end < 0) throw new IllegalArgumentException("Invalid legacy ConvTranspose axes");
                String[] axes = record.substring("axes=[Axis[".length(), end).split("\\], Axis\\[", -1);
                if (axes.length != convolutionShape(node, true).rank() - 2)
                    throw new IllegalArgumentException("Legacy ConvTranspose axis count does not match input rank");
                for (int i = 0; i < axes.length; i++) readLegacyFields(result, "axis." + i + ".", axes[i]);
                record = record.substring(end + "]], ".length());
                // Older builders omitted outChannels from the transposed geometry.
                var channels = convolutionShape(node, false).dimension(1);
                result.put("outChannels", Long.toString(channels.staticSize().orElseThrow(
                        () -> new IllegalArgumentException(node.layer().name() + " needs a static output channel count"))));
            }
            readLegacyFields(result, "", record);
        }
        result.putAll(node.attributes());
        return result;
    }

    private static void readLegacyFields(Map<String, String> fields, String prefix, String record) {
        for (String field : record.split(", ")) {
            int at = field.indexOf('=');
            if (at > 0) fields.put(prefix + field.substring(0, at), field.substring(at + 1));
        }
    }

    static long number(Map<String, String> options, String key) {
        String value = options.get(key);
        if (value == null) throw new IllegalArgumentException("Missing " + key);
        try { return Long.parseLong(value); }
        catch (NumberFormatException failure) { throw new IllegalArgumentException(key + " must be an integer", failure); }
    }

    static long number(Map<String, String> options, String key, long fallback) {
        return options.containsKey(key) ? number(options, key) : fallback;
    }

    static int integer(Map<String, String> options, String key, int fallback) {
        return Math.toIntExact(number(options, key, fallback));
    }

    static double decimal(Map<String, String> options, String key, double fallback) {
        try { return Double.parseDouble(options.getOrDefault(key, Double.toString(fallback))); }
        catch (NumberFormatException failure) { throw new IllegalArgumentException(key + " must be a number", failure); }
    }

    static boolean flag(Map<String, String> options, String key, boolean fallback) {
        return switch (options.getOrDefault(key, Boolean.toString(fallback)).toLowerCase(java.util.Locale.ROOT)) {
            case "true" -> true;
            case "false" -> false;
            default -> throw new IllegalArgumentException(key + " must be true or false");
        };
    }

    private static DataType type(Map<String, String> options, String key, DataType fallback) {
        return DataType.valueOf(options.getOrDefault(key, fallback.name()).strip().toUpperCase(Locale.ROOT));
    }

    private static int[] axes(Map<String, String> options, String key) {
        return Arrays.stream(extents(options, key)).mapToInt(Math::toIntExact).toArray();
    }

    private static long[] extents(Map<String, String> options, String key) {
        String value = options.get(key);
        if (value == null) throw new IllegalArgumentException("Missing " + key);
        value = value.replace("Shape", "").replace("[", "").replace("]", "").strip();
        if (value.isEmpty()) return new long[0];
        return Arrays.stream(value.split(",", -1)).map(String::strip).mapToLong(Long::parseLong).toArray();
    }

    private static Shape shape(Map<String, String> options, String key) {
        return Shape.of(extents(options, key));
    }

    private static Shape targetShape(ModelStructure node, String text) {
        var saved = node.layer().outputs().stream().findFirst().map(TensorDescriptor::shape).orElse(Shape.unranked());
        if (text == null) return saved;
        String value = text.strip();
        // The saved output retains the identity of constrained dimensions in an unchanged target.
        if (saved.isRanked() && value.equals(saved.toString())) return saved;
        if (value.startsWith("Shape[")) value = value.substring("Shape".length());
        if (value.startsWith("[") && value.endsWith("]")) value = value.substring(1, value.length() - 1).strip();
        if (value.isEmpty()) return Shape.scalar();

        List<Dimension> previous = saved.isRanked() ? saved.dimensions() : List.of();
        var stored = new LinkedHashMap<String, ArrayDeque<Dimension>>();
        for (var axis : previous) {
            stored.computeIfAbsent(dimensionLabel(axis), key -> new ArrayDeque<>()).add(axis);
        }
        var dimensions = new ArrayList<Dimension>();
        String remaining = value + ",";
        while (!remaining.isEmpty()) {
            int end = remaining.indexOf(',');
            int position = dimensions.size();
            String previousLabel = position < previous.size() ? dimensionLabel(previous.get(position)) : null;
            // A stored expression or symbol can contain commas. Match its entire label before reading a new axis.
            for (String label : stored.keySet()) {
                if (!remaining.startsWith(label)) continue;
                int comma = remaining.indexOf(',', label.length());
                if (comma < 0 || !remaining.substring(label.length(), comma).isBlank()) continue;
                if (label.equals(previousLabel)) {
                    end = comma;
                    break;
                }
                end = Math.max(end, comma);
            }
            String axis = remaining.substring(0, end).strip();
            var matches = stored.get(axis);
            // Distinct constrained dimensions can have the same label. Retain their occurrence order.
            if (matches != null) dimensions.add(matches.size() > 1 ? matches.removeFirst() : matches.getFirst());
            else if (axis.matches("[\\p{L}_][\\p{L}\\p{N}_.-]*")) dimensions.add(new DynamicDimension(axis));
            else dimensions.add(new StaticDimension(Long.parseLong(axis)));
            remaining = remaining.substring(end + 1).stripLeading();
        }
        return Shape.ofDimensions(dimensions.toArray(Dimension[]::new));
    }

    private static String dimensionLabel(Dimension dimension) {
        return switch (dimension) {
            case StaticDimension fixed -> Long.toString(fixed.size());
            case DynamicDimension named -> named.symbol();
            case ExpressionDimension formula -> formula.toString();
        };
    }

    private static Tensor legacyNegativeBranch(Tensor x, double coefficient, boolean exponential, ActivationVersion version) {
        var type = x.descriptor().dataType();
        var scale = type == DataType.FLOAT64 ? ScalarValue.float64(coefficient)
                : CastValueConversions.convert(ScalarValue.float32((float) coefficient), type);
        var zero = ScalarValue.zero(type);
        var negative = (exponential ? x.minimum(zero).expm1() : x).mul(scale);
        if (version == ActivationVersion.BEFORE_ELU_WIDENING)
            return Tensor.where(x.lessThan(Tensor.scalar(zero)), negative, x);
        return Tensor.where(x.greaterOrEqual(Tensor.scalar(zero)), x, negative);
    }

    static ScalarValue scalar(String text, DataType fallback) {
        if (text == null) return ScalarValue.zero(fallback);
        String value = text.strip();
        if (value.startsWith("ScalarValue[dataType=") && value.endsWith("]")) {
            // Existing NN metadata prints raw bits. Preserve signed zero, NaN payloads and integer precision.
            String[] parts = value.substring("ScalarValue[dataType=".length(), value.length() - 1).split(", bits=0x", -1);
            if (parts.length != 2) throw new IllegalArgumentException("Invalid stored scalar value");
            long bits = Long.parseUnsignedLong(parts[1], 16);
            return switch (DataType.valueOf(parts[0])) {
                case FLOAT64 -> ScalarValue.float64(Double.longBitsToDouble(bits));
                case FLOAT32 -> ScalarValue.float32(Float.intBitsToFloat((int) bits));
                case FLOAT16 -> ScalarValue.float16Bits((short) bits);
                case BFLOAT16 -> ScalarValue.bfloat16Bits((short) bits);
                case FLOAT8_E4M3 -> ScalarValue.float8E4m3Bits((byte) bits);
                case FLOAT8_E5M2 -> ScalarValue.float8E5m2Bits((byte) bits);
                case INT64 -> ScalarValue.int64(bits);
                case INT32 -> ScalarValue.int32((int) bits);
                case BOOL -> ScalarValue.bool(bits != 0);
            };
        }
        return switch (fallback) {
            case FLOAT64 -> ScalarValue.float64(Double.parseDouble(value));
            case FLOAT32 -> ScalarValue.float32(Float.parseFloat(value));
            case FLOAT16 -> ScalarValue.float16(Float.parseFloat(value));
            case BFLOAT16 -> ScalarValue.bfloat16(Float.parseFloat(value));
            case FLOAT8_E4M3 -> ScalarValue.float8E4m3(Float.parseFloat(value));
            case FLOAT8_E5M2 -> ScalarValue.float8E5m2(Float.parseFloat(value));
            case INT64 -> ScalarValue.int64(Long.parseLong(value));
            case INT32 -> ScalarValue.int32(Integer.parseInt(value));
            case BOOL -> ScalarValue.bool(flag(Map.of("value", value), "value", false));
        };
    }
}
