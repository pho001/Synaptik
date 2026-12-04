package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.ml.FittedModels;
import io.github.pho001.synaptik.ml.FittedModels.FloatingKeyEquality;
import io.github.pho001.synaptik.ml.FittedModels.LinearDecision;
import io.github.pho001.synaptik.ml.FittedModels.ScoreTransform;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Consumer;
import java.util.function.Function;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

final class OnnxMl {
    private OnnxMl() {}

    static List<Tensor> read(NodeProto node, List<Tensor> operands, long opset,
                             Consumer<OnnxGradientRouting.NativePlan> retain) {
        require(opset >= 1 && opset <= 5, "Supported ai.onnx.ml opsets are 1–5, got " + opset);
        String kind = node.getOpType();
        if (kind.equals("LabelEncoder")) return lower(labelEncoder(node, operands, opset), operands, retain);
        if (kind.equals("LinearClassifier")) return lower(linearClassifier(node, operands), operands, retain);
        if (kind.equals("TreeEnsemble")) return lower(OnnxTreeEnsemble.decode(node, operands, opset), operands, retain);
        if (kind.equals("TreeEnsembleClassifier") || kind.equals("TreeEnsembleRegressor"))
            return lower(OnnxLegacyTrees.decode(node, operands, opset), operands, retain);
        if (kind.equals("SVMClassifier") || kind.equals("SVMRegressor"))
            return lower(OnnxSvm.decode(node, operands, opset), operands, retain);
        // All of these schemas were introduced in version 1 and remain unchanged through version 5.
        Map<String, AttributeType> schema = switch (kind) {
            case "Binarizer" -> Map.of("threshold", AttributeType.FLOAT);
            case "Scaler" -> Map.of("offset", AttributeType.FLOATS, "scale", AttributeType.FLOATS);
            case "Normalizer" -> Map.of("norm", AttributeType.STRING);
            case "ArrayFeatureExtractor" -> Map.of();
            case "FeatureVectorizer" -> Map.of("inputdimensions", AttributeType.INTS);
            case "Imputer" -> Map.of("imputed_value_floats", AttributeType.FLOATS, "replaced_value_float", AttributeType.FLOAT,
                    "imputed_value_int64s", AttributeType.INTS, "replaced_value_int64", AttributeType.INT);
            case "LinearRegressor" -> Map.of("coefficients", AttributeType.FLOATS, "intercepts", AttributeType.FLOATS,
                    "post_transform", AttributeType.STRING, "targets", AttributeType.INT);
            case "OneHotEncoder" -> Map.of("cats_int64s", AttributeType.INTS, "zeros", AttributeType.INT);
            default -> throw new IllegalArgumentException("Unsupported ONNX operator ai.onnx.ml::" + kind
                    + " at opset " + opset + "; convert it to standard tensor operators before importing");
        };
        Map<String, AttributeProto> attributes = attributes(kind, node, schema);
        require(node.getOutputCount() == 1 && !node.getOutput(0).isEmpty(), kind + " requires one output");
        require(kind.equals("FeatureVectorizer") ? !operands.isEmpty()
                        : operands.size() == (kind.equals("ArrayFeatureExtractor") ? 2 : 1),
                "Invalid input arity for " + kind);
        require(operands.stream().allMatch(tensor -> tensor != null), kind + " does not accept omitted inputs");
        var input = operands.getFirst();
        var type = input.descriptor().dataType();
        require(!input.descriptor().hasLogicalFormat()
                        && (type == DataType.FLOAT32 || type == DataType.FLOAT64 || type == DataType.INT32 || type == DataType.INT64),
                kind + " requires FLOAT, DOUBLE, INT32, or INT64 data (string tensors are not supported)");
        Function<List<Tensor>, Tensor> plan = switch (kind) {
            case "Binarizer" -> {
                var threshold = real(attributes, "threshold", 0);
                yield inputs -> FittedModels.binarizer(inputs.getFirst(), threshold);
            }
            case "Scaler" -> scaler(attributes);
            case "Normalizer" -> {
                var norm = FittedModels.Norm.valueOf(text(attributes, "norm", "MAX"));
                yield inputs -> FittedModels.normalize(inputs.getFirst(), norm);
            }
            case "ArrayFeatureExtractor" -> inputs -> FittedModels.extractFeatures(inputs.getFirst(), inputs.get(1));
            case "FeatureVectorizer" -> vectorize(operands.size(), attributes.get("inputdimensions"));
            case "Imputer" -> impute(type, attributes);
            case "LinearRegressor" -> regress(attributes);
            case "OneHotEncoder" -> oneHotEncoder(attributes);
            default -> throw new AssertionError(kind);
        };
        return lower(inputs -> List.of(plan.apply(inputs)), operands, retain);
    }

    private static List<Tensor> lower(Function<List<Tensor>, List<Tensor>> plan, List<Tensor> operands,
                                      Consumer<OnnxGradientRouting.NativePlan> retain) {
        if (retain != null) retain.accept((inputs, _) -> plan.apply(inputs));
        return plan.apply(operands);
    }

    private static Function<List<Tensor>, List<Tensor>> labelEncoder(NodeProto node, List<Tensor> operands, long opset) {
        // LabelEncoder-1 always consumes or produces a string tensor.
        require(opset >= 2, "LabelEncoder-1 requires string tensors, which are not supported");
        require(node.getOutputCount() == 1 && !node.getOutput(0).isEmpty(), "LabelEncoder requires one output");
        var input = singleMlInput("LabelEncoder", operands);
        var schema = new HashMap<>(Map.of("keys_int64s", AttributeType.INTS, "keys_floats", AttributeType.FLOATS,
                "values_int64s", AttributeType.INTS, "values_floats", AttributeType.FLOATS,
                "default_int64", AttributeType.INT, "default_float", AttributeType.FLOAT));
        if (opset >= 4) {
            schema.put("keys_tensor", AttributeType.TENSOR);
            schema.put("values_tensor", AttributeType.TENSOR);
            schema.put("default_tensor", AttributeType.TENSOR);
        }
        var attrs = attributes("LabelEncoder", node, schema);
        var keys = labelVector(attrs, "keys");
        var values = labelVector(attrs, "values");
        require(OnnxTensor.of(input.descriptor()) == keys.format(), "LabelEncoder key type must match its input");
        var format = values.format();
        var fallback = labelDefault(attrs, format);
        var equality = opset >= 4 ? FloatingKeyEquality.NUMERIC_WITH_NAN : FloatingKeyEquality.STORED_BITS;
        return inputs -> {
            var result = FittedModels.encodeLabels(inputs.getFirst(), keys.elements(), values.elements(), fallback, equality);
            return List.of(format == OnnxTensor.INT16 ? OnnxImport.narrow(result, NarrowInteger.INT16) : result);
        };
    }

    private record LabelVector(OnnxTensor format, List<ScalarValue> elements) {}

    private static LabelVector labelVector(Map<String, AttributeProto> attrs, String prefix) {
        var integers = attrs.get(prefix + "_int64s");
        var floats = attrs.get(prefix + "_floats");
        var tensor = attrs.get(prefix + "_tensor");
        require((integers == null ? 0 : 1) + (floats == null ? 0 : 1) + (tensor == null ? 0 : 1) == 1,
                "LabelEncoder requires exactly one numeric " + prefix + " attribute");
        if (integers != null)
            return new LabelVector(OnnxTensor.INT64, integers.getIntsList().stream().map(ScalarValue::int64).toList());
        if (floats != null)
            return new LabelVector(OnnxTensor.FLOAT32, floats.getFloatsList().stream().map(ScalarValue::float32).toList());
        return labelTensor(tensor.getT());
    }

    private static LabelVector labelTensor(TensorProto tensor) {
        var format = OnnxTensor.of(tensor.getDataType());
        require(switch (format) {
            case FLOAT32, FLOAT64, INT16, INT32, INT64 -> true;
            default -> false;
        }, "Unsupported LabelEncoder tensor attribute dtype: " + format);
        require(tensor.getDimsCount() == 1 && tensor.getDims(0) >= 0 && tensor.getDims(0) <= Integer.MAX_VALUE / format.width,
                "LabelEncoder tensor attributes must be rank-one vectors of addressable size");
        int count = (int) tensor.getDims(0);
        var bytes = ByteBuffer.wrap(format.initializer(tensor, count * format.width)).order(ByteOrder.nativeOrder());
        var values = new ArrayList<ScalarValue>(count);
        for (int i = 0; i < count; i++) {
            values.add(switch (format) {
                case FLOAT32 -> ScalarValue.float32(bytes.getFloat());
                case FLOAT64 -> ScalarValue.float64(bytes.getDouble());
                case INT16, INT32 -> ScalarValue.int32(bytes.getInt());
                case INT64 -> ScalarValue.int64(bytes.getLong());
                default -> throw new AssertionError(format);
            });
        }
        return new LabelVector(format, values);
    }

    private static ScalarValue labelDefault(Map<String, AttributeProto> attrs, OnnxTensor format) {
        var tensor = attrs.get("default_tensor");
        var integers = attrs.get("default_int64");
        var floats = attrs.get("default_float");
        require((integers == null || tensor == null && floats == null && format == OnnxTensor.INT64)
                        && (floats == null || tensor == null && format == OnnxTensor.FLOAT32),
                "LabelEncoder accepts one default attribute matching its value type");
        if (tensor != null) {
            var value = labelTensor(tensor.getT());
            require(value.format() == format && value.elements().size() == 1,
                    "LabelEncoder default_tensor must be a singleton vector matching its value type");
            return value.elements().getFirst();
        }
        return switch (format) {
            case INT16, INT32 -> ScalarValue.int32(-1);
            case INT64 -> ScalarValue.int64(integers == null ? -1 : integers.getI());
            case FLOAT32 -> ScalarValue.float32(floats == null ? -0.0f : floats.getF());
            case FLOAT64 -> ScalarValue.float64(-0.0);
            default -> throw new AssertionError(format);
        };
    }

    private static Function<List<Tensor>, List<Tensor>> linearClassifier(NodeProto node, List<Tensor> operands) {
        var attrs = attributes("LinearClassifier", node, Map.of("classlabels_ints", AttributeType.INTS,
                "classlabels_strings", AttributeType.STRINGS,
                "coefficients", AttributeType.FLOATS, "intercepts", AttributeType.FLOATS,
                "multi_class", AttributeType.INT, "post_transform", AttributeType.STRING));
        require(node.getOutputCount() == 2 && node.getOutputList().stream().noneMatch(String::isEmpty),
                "LinearClassifier requires label and score outputs");
        var input = singleMlInput("LinearClassifier", operands);
        require(switch (OnnxTensor.of(input.descriptor())) {
            case FLOAT32, FLOAT64, INT32, INT64 -> true;
            default -> false;
        }, "LinearClassifier requires FLOAT, DOUBLE, INT32, or INT64 inputs");
        var labelAttr = attrs.get("classlabels_ints");
        var stringLabels = attrs.get("classlabels_strings");
        require(stringLabels == null || labelAttr == null, "LinearClassifier cannot specify both integer and string labels");
        require(stringLabels != null ? stringLabels.getStringsCount() != 0 : labelAttr != null && labelAttr.getIntsCount() != 0,
                "LinearClassifier requires class labels");
        long multiClass = integer(attrs, "multi_class", 0);
        require(multiClass == 0 || multiClass == 1,
                "LinearClassifier multi_class must be 0 or 1");
        int classes = stringLabels != null ? stringLabels.getStringsCount() : labelAttr.getIntsCount();
        var coefficients = floats(attrs, "coefficients");
        var intercepts = floats(attrs, "intercepts");
        var decision = classes == 1 ? LinearDecision.THRESHOLD_TRANSFORMED
                : classes == 2 ? LinearDecision.BINARY_BY_WIDTH : LinearDecision.BEST_TRANSFORMED;
        var transform = scoreTransform(text(attrs, "post_transform", "NONE"), "LinearClassifier");
        if (stringLabels != null)
            return inputs -> FittedModels.linearOrdinalClassifier(inputs.getFirst(), coefficients, intercepts,
                    classes, decision, transform).outputs();
        var labels = labelAttr.getIntsList();
        return inputs -> FittedModels.linearClassifier(inputs.getFirst(), coefficients, intercepts,
                labels, decision, transform).outputs();
    }

    private static Tensor singleMlInput(String kind, List<Tensor> inputs) {
        require(inputs.size() == 1 && inputs.getFirst() != null, kind + " requires one input");
        return inputs.getFirst();
    }

    private static Function<List<Tensor>, Tensor> oneHotEncoder(Map<String, AttributeProto> attributes) {
        var cats = attributes.get("cats_int64s");
        require(cats != null && cats.getIntsCount() > 0, "OneHotEncoder requires numeric cats_int64s");
        var zeros = integer(attributes, "zeros", 1);
        require(zeros == 0 || zeros == 1, "OneHotEncoder zeros must be 0 or 1");
        var categories = cats.getIntsList();
        return inputs -> FittedModels.oneHotCategories(inputs.getFirst(), categories, zeros == 1);
    }

    private static Function<List<Tensor>, Tensor> scaler(Map<String, AttributeProto> attributes) {
        var offsets = floats(attributes, "offset");
        var scales = floats(attributes, "scale");
        require(!attributes.containsKey("offset") || !offsets.isEmpty(), "Scaler offset must not be empty");
        require(!attributes.containsKey("scale") || !scales.isEmpty(), "Scaler scale must not be empty");
        return inputs -> FittedModels.scale(inputs.getFirst(), offsets, scales);
    }

    private static Function<List<Tensor>, Tensor> vectorize(int operands, AttributeProto dimensions) {
        require(dimensions == null || dimensions.getIntsCount() == operands,
                "FeatureVectorizer inputdimensions must give one width per input");
        List<Long> widths = dimensions == null ? List.of() : dimensions.getIntsList();
        return inputs -> FittedModels.vectorize(inputs, widths);
    }

    private static Function<List<Tensor>, Tensor> impute(DataType type, Map<String, AttributeProto> attributes) {
        if (type.isFloating()) {
            require(!attributes.containsKey("imputed_value_int64s") && !attributes.containsKey("replaced_value_int64"),
                    "Floating Imputer inputs require floating replacement attributes only");
            var replaced = real(attributes, "replaced_value_float", 0);
            var values = floats(attributes, "imputed_value_floats");
            return inputs -> FittedModels.imputeFloating(inputs.getFirst(), replaced, values);
        }
        require(!attributes.containsKey("imputed_value_floats") && !attributes.containsKey("replaced_value_float"),
                "Integral Imputer inputs require integer replacement attributes only");
        var attr = attributes.get("imputed_value_int64s");
        var replaced = integer(attributes, "replaced_value_int64", 0);
        List<Long> values = attr == null ? List.of() : attr.getIntsList();
        return inputs -> FittedModels.imputeIntegral(inputs.getFirst(), replaced, values);
    }

    private static Function<List<Tensor>, Tensor> regress(Map<String, AttributeProto> attributes) {
        long targets = integer(attributes, "targets", 1);
        require(targets > 0 && targets <= Integer.MAX_VALUE, "LinearRegressor needs a positive addressable target count");
        var intercepts = floats(attributes, "intercepts");
        require(!attributes.containsKey("intercepts") || intercepts.size() == targets,
                "LinearRegressor needs one intercept per target");
        var coefficients = floats(attributes, "coefficients");
        var transform = scoreTransform(text(attributes, "post_transform", "NONE"), "LinearRegressor");
        return inputs -> FittedModels.linearRegressor(inputs.getFirst(), (int) targets, coefficients, intercepts, transform);
    }

    static ScoreTransform scoreTransform(String transform, String operator) {
        try {
            return ScoreTransform.valueOf(transform);
        } catch (IllegalArgumentException invalid) {
            throw new IllegalArgumentException("Invalid " + operator + " post_transform: " + transform, invalid);
        }
    }

    private static long integer(Map<String, AttributeProto> attributes, String key, long fallback) {
        var attr = attributes.get(key);
        return attr == null ? fallback : attr.getI();
    }

    private static float real(Map<String, AttributeProto> attributes, String key, float fallback) {
        var attr = attributes.get(key);
        return attr == null ? fallback : attr.getF();
    }

    private static String text(Map<String, AttributeProto> attributes, String key, String fallback) {
        var attr = attributes.get(key);
        return attr == null ? fallback : attr.getS().toStringUtf8();
    }

    private static List<Float> floats(Map<String, AttributeProto> attributes, String key) {
        var attr = attributes.get(key);
        return attr == null ? List.of() : attr.getFloatsList();
    }

    static Map<String, AttributeProto> attributes(String kind, NodeProto node, Map<String, AttributeType> schema) {
        var result = new HashMap<String, AttributeProto>();
        for (var attr : node.getAttributeList()) {
            String name = attr.getName();
            var type = schema.get(name);
            require(type != null, "Unsupported " + kind + " attribute: " + name);
            int field = switch (type) {
                case FLOAT -> AttributeProto.F_FIELD_NUMBER;
                case FLOATS -> AttributeProto.FLOATS_FIELD_NUMBER;
                case INT -> AttributeProto.I_FIELD_NUMBER;
                case INTS -> AttributeProto.INTS_FIELD_NUMBER;
                case STRING -> AttributeProto.S_FIELD_NUMBER;
                case STRINGS -> AttributeProto.STRINGS_FIELD_NUMBER;
                case TENSOR -> AttributeProto.T_FIELD_NUMBER;
                default -> throw new AssertionError(type);
            };
            require(result.putIfAbsent(name, attr) == null, "Duplicate " + kind + " attribute: " + name);
            require(attr.getType() == type && attr.getUnknownFields().asMap().isEmpty()
                            && attr.getAllFields().keySet().stream().allMatch(descriptor -> switch (descriptor.getNumber()) {
                                case AttributeProto.NAME_FIELD_NUMBER, AttributeProto.TYPE_FIELD_NUMBER,
                                        AttributeProto.DOC_STRING_FIELD_NUMBER -> true;
                                default -> descriptor.getNumber() == field;
                            }) && switch (type) {
                                case FLOAT -> attr.hasF();
                                case INT -> attr.hasI();
                                case STRING -> attr.hasS() && attr.getS().isValidUtf8();
                                case STRINGS -> attr.getStringsList().stream().allMatch(com.google.protobuf.ByteString::isValidUtf8);
                                case TENSOR -> attr.hasT();
                                default -> true;
                            }, "Invalid payload for " + kind + " attribute: " + name);
        }
        return result;
    }
}
