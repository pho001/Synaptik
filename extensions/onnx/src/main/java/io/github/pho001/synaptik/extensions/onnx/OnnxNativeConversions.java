package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueKind;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.artifact.ValueCastOps;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.ml.FittedValues;
import io.github.pho001.synaptik.ml.FittedValues.TermWeight;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.IndexOperation.CastRounding;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;
import static io.github.pho001.synaptik.extensions.onnx.OnnxValueTypes.COMPLEX128;
import static io.github.pho001.synaptik.extensions.onnx.OnnxValueTypes.COMPLEX64;
import static io.github.pho001.synaptik.extensions.onnx.OnnxValueTypes.STRING;

/** ONNX wire support for native text conversions, text features, and complex bit reinterpretation. */
final class OnnxNativeConversions {
    private static final String ML = "ai.onnx.ml";

    private OnnxNativeConversions() {}

    static boolean possible(NodeProto node) { return kind(node) != null; }

    static boolean declaredNative(NodeProto node) {
        var kind = kind(node);
        if (kind == null) return false;
        for (var attribute : node.getAttributeList()) {
            if (kind == ValueKind.TEXT_TF_IDF
                    && (attribute.getName().equals("pool_strings") || attribute.getName().equals("pool_int64s"))) return true;
            if (!attribute.getName().equals("to")) continue;
            long to = attribute.getI();
            if (kind == ValueKind.VALUE_CAST && to == STRING
                    || kind == ValueKind.VALUE_BITCAST && (to == COMPLEX64 || to == COMPLEX128)) return true;
        }
        return false;
    }

    static boolean matches(NodeProto node, long opset, List<ValueType> inputs) {
        var kind = kind(node);
        if (kind == null) return false;
        if (declaredNative(node)) return true;
        var first = inputs.isEmpty() ? null : inputs.getFirst();
        return switch (kind) {
            case VALUE_CAST, ML_TEXT_FEATURE_EXTRACTOR -> first instanceof ValueType.Text;
            case TEXT_TF_IDF -> first instanceof ValueType.Text || integerTokens(first);
            case VALUE_CAST_LIKE -> first instanceof ValueType.Text
                    || inputs.size() > 1 && inputs.get(1) instanceof ValueType.Text;
            case VALUE_BITCAST -> first instanceof ValueType.Complex;
            default -> false;
        };
    }

    static ValueOperation read(NodeProto node, long opset, List<ValueType> inputs, Map<String, ValueType> annotations) {
        var kind = kind(node);
        String operation = node.getOpType();
        require(kind != null, "Not a native conversion: " + operation);
        int arity = kind == ValueKind.VALUE_CAST_LIKE || kind == ValueKind.ML_TEXT_FEATURE_EXTRACTOR ? 2 : 1;
        require(inputs.size() == arity && node.getInputCount() == arity
                        && node.getInputList().stream().noneMatch(String::isEmpty), operation + " requires " + arity + " inputs");
        require(node.getOutputCount() == 1 && !node.getOutput(0).isEmpty(), operation + " requires one named output");
        String output = node.getOutput(0);
        var attributes = new Attributes(node);
        var source = new Port(node.getInput(0), inputs.getFirst());
        int minimum;
        ValueOperation step;
        switch (kind) {
            case VALUE_CAST, VALUE_CAST_LIKE -> {
                boolean like = kind == ValueKind.VALUE_CAST_LIKE;
                var template = like ? inputs.get(1) : null;
                if (like) require(template instanceof ValueType.Text || template instanceof ValueType.Tensor,
                        "CastLike requires a known non-complex target tensor type");
                int from = OnnxValueTypes.dtype(source.type());
                int to = like ? OnnxValueTypes.dtype(template) : Math.toIntExact(attributes.integer("to", null));
                require(from == STRING || to == STRING, operation + " requires a string input or output");
                minimum = Math.max(like ? 15 : 9, Math.max(castVersion(from, like), castVersion(to, like)));
                boolean saturate = true;
                if (opset >= 19 && attributes.present("saturate")) {
                    long flag = attributes.integer("saturate", null);
                    require(flag == 0 || flag == 1, operation + " saturate must be 0 or 1");
                    saturate = flag != 0;
                }
                var rounding = CastRounding.UP;
                if (opset >= 24 && attributes.present("round_mode")) {
                    rounding = switch (attributes.string("round_mode")) {
                        case "up" -> CastRounding.UP;
                        case "down" -> CastRounding.DOWN;
                        case "nearest" -> CastRounding.NEAREST;
                        default -> throw new IllegalArgumentException(operation + " has an invalid round_mode");
                    };
                    minimum = Math.max(minimum, 24);
                }
                step = like ? ValueCastOps.castLike(source, new Port(node.getInput(1), template), saturate, rounding, output)
                        : ValueCastOps.cast(source, OnnxValueTypes.readTensor(to, Shape.scalar()), saturate, rounding, output);
            }
            case VALUE_BITCAST -> {
                minimum = 26;
                int to = Math.toIntExact(attributes.integer("to", null));
                step = ValueCastOps.bitCast(source, OnnxValueTypes.readTensor(to, Shape.scalar()), output);
            }
            case ML_TEXT_FEATURE_EXTRACTOR -> {
                minimum = 1;
                require(source.type() instanceof ValueType.Text && inputs.get(1) instanceof ValueType.Tensor,
                        "ArrayFeatureExtractor requires string data and INT64 indices");
                step = FittedValues.extractTextFeatures(source.name(), node.getInput(1), output,
                        (ValueType.Text) source.type(), (ValueType.Tensor) inputs.get(1));
            }
            case TEXT_TF_IDF -> {
                minimum = 9;
                step = attributes.tfIdf(source.name(), output, source.type());
            }
            default -> throw new IllegalArgumentException("Not a native conversion: " + operation);
        }
        require(opset >= minimum, operation + " requires opset " + minimum + " for these element types or attributes");
        attributes.done();
        var declared = annotations.get(output);
        if (declared == null) return step;
        require(step.outputs().getFirst().type().accepts(declared), operation + " output annotation differs from inferred type");
        return new ValueOperation(kind, step.inputs(), List.of(new Port(output, declared)), step.integers(), step.text());
    }

    static int minimumOpset(ValueOperation step, ValueType source) {
        return switch (step.kind()) {
            case VALUE_CAST, VALUE_CAST_LIKE -> {
                boolean like = wireCastLike(step, source);
                int minimum = Math.max(like ? 15 : 9, castVersion(OnnxValueTypes.dtype(step.outputs().getFirst().type()), like));
                if (source != null) minimum = Math.max(minimum, castVersion(OnnxValueTypes.dtype(source), like));
                if (step.integers().get(1) >= 0) minimum = Math.max(minimum, 19);
                if (!step.text().isEmpty()) minimum = Math.max(minimum, 24);
                yield minimum;
            }
            case VALUE_BITCAST -> 26;
            case ML_TEXT_FEATURE_EXTRACTOR -> 1;
            case TEXT_TF_IDF -> 9;
            default -> throw new IllegalArgumentException("Not a native conversion: " + step.kind());
        };
    }

    static NodeProto.Builder write(ValueOperation step, ValueType source, List<String> inputs, List<String> outputs) {
        var node = NodeProto.newBuilder().addAllInput(inputs).addAllOutput(outputs);
        switch (step.kind()) {
            case VALUE_CAST, VALUE_CAST_LIKE -> {
                boolean like = wireCastLike(step, source);
                node.setOpType(like ? "CastLike" : "Cast");
                if (!like) {
                    if (inputs.size() == 2) node.clearInput().addInput(inputs.getFirst());
                    node.addAttribute(OnnxExport.integer("to", OnnxValueTypes.dtype(step.outputs().getFirst().type())));
                }
                if (step.integers().get(1) >= 0) node.addAttribute(OnnxExport.integer("saturate", step.integers().get(1)));
                if (!step.text().isEmpty()) node.addAttribute(attribute("round_mode", AttributeType.STRING).setS(utf8(step.text().getFirst())));
            }
            case VALUE_BITCAST -> node.setOpType("BitCast").addAttribute(OnnxExport.integer("to", OnnxValueTypes.dtype(step.outputs().getFirst().type())));
            case ML_TEXT_FEATURE_EXTRACTOR -> node.setOpType("ArrayFeatureExtractor").setDomain(ML);
            case TEXT_TF_IDF -> {
                node.setOpType("TfIdfVectorizer");
                var parameters = step.integers();
                int countEnd = 5 + Math.toIntExact(parameters.get(3));
                int indexEnd = countEnd + Math.toIntExact(parameters.get(4));
                node.addAttribute(OnnxExport.integer("min_gram_length", parameters.get(0)))
                        .addAttribute(OnnxExport.integer("max_gram_length", parameters.get(1)))
                        .addAttribute(OnnxExport.integer("max_skip_count", parameters.get(2)))
                        .addAttribute(attribute("mode", AttributeType.STRING).setS(utf8(step.text().getFirst())))
                        .addAttribute(attribute("ngram_counts", AttributeType.INTS).addAllInts(parameters.subList(5, countEnd)))
                        .addAttribute(attribute("ngram_indexes", AttributeType.INTS).addAllInts(parameters.subList(countEnd, indexEnd)));
                int weightStart = indexEnd;
                if (step.text().size() > 1) {
                    var pool = attribute("pool_strings", AttributeType.STRINGS);
                    for (int i = 1; i < step.text().size(); i++) pool.addStrings(utf8(step.text().get(i)));
                    node.addAttribute(pool);
                } else {
                    int poolStart = indexEnd + 1;
                    weightStart = poolStart + Math.toIntExact(parameters.get(indexEnd));
                    node.addAttribute(attribute("pool_int64s", AttributeType.INTS)
                            .addAllInts(parameters.subList(poolStart, weightStart)));
                }
                if (weightStart < parameters.size()) {
                    var weights = attribute("weights", AttributeType.FLOATS);
                    for (int i = weightStart; i < parameters.size(); i++) weights.addFloats(Float.intBitsToFloat(parameters.get(i).intValue()));
                    node.addAttribute(weights);
                }
            }
            default -> throw new IllegalArgumentException("Not a native conversion: " + step.kind());
        }
        return node;
    }

    private static ValueKind kind(NodeProto node) {
        if (node.getDomain().equals(ML)) return node.getOpType().equals("ArrayFeatureExtractor") ? ValueKind.ML_TEXT_FEATURE_EXTRACTOR : null;
        if (!node.getDomain().isEmpty() && !node.getDomain().equals("ai.onnx")) return null;
        return switch (node.getOpType()) {
            case "Cast" -> ValueKind.VALUE_CAST;
            case "CastLike" -> ValueKind.VALUE_CAST_LIKE;
            case "BitCast" -> ValueKind.VALUE_BITCAST;
            case "TfIdfVectorizer" -> ValueKind.TEXT_TF_IDF;
            default -> null;
        };
    }

    private static int castVersion(int dtype, boolean like) {
        if (dtype == STRING) return 9;
        require(!complex(dtype), "Cast and CastLike do not admit complex tensors");
        var format = OnnxTensor.of(dtype);
        if (format.encodedDataType != null) {
            require(!like || !OnnxNumericFormats.packedSix(format.encodedDataType), "CastLike does not admit six-bit floats");
            return OnnxNumericFormats.castOpset(format.encodedDataType);
        }
        return switch (format) {
            case INT2, UINT2 -> 25;
            case INT4, UINT4 -> 21;
            case BFLOAT16 -> 13;
            default -> 9;
        };
    }

    private static boolean complex(int type) { return type == COMPLEX64 || type == COMPLEX128; }

    private static boolean integerTokens(ValueType type) {
        if (!(type instanceof ValueType.Tensor tensor) || tensor.descriptor().hasLogicalFormat()) return false;
        var dtype = tensor.descriptor().dataType();
        return dtype == DataType.INT32 || dtype == DataType.INT64;
    }

    private static boolean wireCastLike(ValueOperation step, ValueType source) {
        // The native template only supplies an element type. Six-bit wire types are admitted by Cast, not CastLike.
        return step.kind() == ValueKind.VALUE_CAST_LIKE && !packedSix(source) && !packedSix(step.outputs().getFirst().type());
    }

    private static boolean packedSix(ValueType type) {
        return type instanceof ValueType.Tensor t && OnnxNumericFormats.packedSix(t.descriptor().encodedDataType().orElse(null));
    }

    private static AttributeProto.Builder attribute(String name, AttributeType type) {
        return AttributeProto.newBuilder().setName(name).setType(type);
    }

    private static ByteString utf8(String text) { return ByteString.copyFromUtf8(text); }

    private static final class Attributes {
        private final Map<String, AttributeProto> values = new HashMap<>();

        Attributes(NodeProto node) {
            for (var attribute : node.getAttributeList()) {
                require(!attribute.getName().isEmpty() && !attribute.hasRefAttrName()
                                && attribute.getUnknownFields().asMap().isEmpty()
                                && values.putIfAbsent(attribute.getName(), attribute) == null,
                        "Invalid " + node.getOpType() + " attribute: " + attribute.getName());
            }
        }

        boolean present(String name) { return values.containsKey(name); }

        AttributeProto take(String name, AttributeType type, boolean required) {
            var attribute = values.remove(name);
            if (attribute == null) require(!required, "Missing " + name + " attribute");
            else require(attribute.getType() == type, "Expected " + type + " attribute " + name);
            return attribute;
        }

        long integer(String name, Long fallback) {
            var attribute = take(name, AttributeType.INT, fallback == null);
            if (attribute == null) return fallback;
            require(attribute.hasI(), "Expected INT payload for " + name);
            return attribute.getI();
        }

        String string(String name) {
            var attribute = take(name, AttributeType.STRING, true);
            require(attribute.hasS(), "Expected STRING payload for " + name);
            return decode(attribute.getS(), name);
        }

        ValueOperation tfIdf(String input, String output, ValueType tokenType) {
            long min = integer("min_gram_length", null);
            long max = integer("max_gram_length", null);
            long skip = integer("max_skip_count", null);
            String mode = string("mode");
            require(mode.equals("TF") || mode.equals("IDF") || mode.equals("TFIDF"), "Invalid TfIdfVectorizer mode: " + mode);
            FittedValues.TokenPool pool = tokenType instanceof ValueType.Text
                    ? new FittedValues.TextTokens(take("pool_strings", AttributeType.STRINGS, true).getStringsList().stream()
                            .map(token -> decode(token, "pool_strings")).toList())
                    : new FittedValues.IntegerTokens(take("pool_int64s", AttributeType.INTS, true).getIntsList());
            var counts = take("ngram_counts", AttributeType.INTS, true).getIntsList();
            var indexes = take("ngram_indexes", AttributeType.INTS, true).getIntsList();
            var weights = take("weights", AttributeType.FLOATS, false);
            return FittedValues.tfIdf(input, output, tokenType, TermWeight.valueOf(mode), min, max, skip, pool, counts,
                    indexes, weights == null ? List.of() : weights.getFloatsList());
        }

        void done() { require(values.isEmpty(), "Unexpected conversion attributes: " + values.keySet()); }

        private static String decode(ByteString bytes, String name) {
            require(bytes.isValidUtf8(), "Invalid UTF-8 in " + name);
            return bytes.toStringUtf8();
        }
    }
}
