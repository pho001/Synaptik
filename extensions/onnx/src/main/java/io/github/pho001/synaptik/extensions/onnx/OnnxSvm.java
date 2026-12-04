package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.ml.FittedSvm;
import io.github.pho001.synaptik.ml.FittedSvm.Kernel;
import io.github.pho001.synaptik.ml.FittedSvm.KernelType;
import io.github.pho001.synaptik.tensor.Tensor;
import java.util.List;
import java.util.Map;
import java.util.function.Function;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

final class OnnxSvm {
    private static final Map<String, AttributeType> REGRESSOR = Map.of(
            "coefficients", AttributeType.FLOATS, "rho", AttributeType.FLOATS,
            "kernel_type", AttributeType.STRING, "kernel_params", AttributeType.FLOATS,
            "support_vectors", AttributeType.FLOATS, "post_transform", AttributeType.STRING,
            "n_supports", AttributeType.INT, "one_class", AttributeType.INT);
    private static final Map<String, AttributeType> CLASSIFIER = Map.ofEntries(
            Map.entry("coefficients", AttributeType.FLOATS), Map.entry("rho", AttributeType.FLOATS),
            Map.entry("kernel_type", AttributeType.STRING), Map.entry("kernel_params", AttributeType.FLOATS),
            Map.entry("support_vectors", AttributeType.FLOATS), Map.entry("post_transform", AttributeType.STRING),
            Map.entry("vectors_per_class", AttributeType.INTS), Map.entry("classlabels_ints", AttributeType.INTS),
            Map.entry("classlabels_strings", AttributeType.STRINGS), Map.entry("prob_a", AttributeType.FLOATS),
            Map.entry("prob_b", AttributeType.FLOATS));

    private OnnxSvm() {}

    static Function<List<Tensor>, List<Tensor>> decode(NodeProto node, List<Tensor> operands, long opset) {
        require(opset >= 1 && opset <= 5, "Supported ai.onnx.ml opsets are 1–5, got " + opset);
        String kind = node.getOpType();
        boolean classifier = switch (kind) {
            case "SVMRegressor" -> false;
            case "SVMClassifier" -> true;
            default -> throw new IllegalArgumentException("Unsupported SVM operator: " + kind);
        };
        require(operands.size() == 1 && operands.getFirst() != null, kind + " requires one input");
        require(node.getOutputCount() == (classifier ? 2 : 1) && node.getOutputList().stream().noneMatch(String::isEmpty),
                kind + " requires " + (classifier ? "label and score outputs" : "one output"));
        var attrs = OnnxMl.attributes(kind, node, classifier ? CLASSIFIER : REGRESSOR);
        var input = operands.getFirst();
        require(switch (OnnxTensor.of(input.descriptor())) {
            case FLOAT32, FLOAT64, INT32, INT64 -> true;
            default -> false;
        }, kind + " requires FLOAT, DOUBLE, INT32, or INT64 inputs");
        var model = new FittedSvm.Parameters(floats(attrs, "coefficients"), floats(attrs, "rho"),
                floats(attrs, "support_vectors"), kernel(attrs),
                OnnxMl.scoreTransform(text(attrs, "post_transform", "NONE"), kind));
        if (classifier) return classify(model, attrs);
        var oneClass = integer(attrs, "one_class");
        require(oneClass == 0 || oneClass == 1, "SVMRegressor one_class must be 0 or 1");
        var supports = integer(attrs, "n_supports");
        var regression = oneClass == 1 ? FittedSvm.Regression.ONE_CLASS_SIGN : FittedSvm.Regression.MARGIN;
        return inputs -> List.of(FittedSvm.regress(inputs.getFirst(), model, supports, regression));
    }

    private static Function<List<Tensor>, List<Tensor>> classify(FittedSvm.Parameters model, Map<String, AttributeProto> attrs) {
        var strings = attrs.get("classlabels_strings");
        var labels = attrs.get("classlabels_ints");
        require(strings == null || labels == null, "SVMClassifier cannot specify both integer and string labels");
        require(strings != null || labels != null, "SVMClassifier requires at least one class label");
        var countAttr = attrs.get("vectors_per_class");
        var counts = countAttr == null ? List.<Long>of() : countAttr.getIntsList();
        var probA = floats(attrs, "prob_a");
        var probB = floats(attrs, "prob_b");
        if (strings != null) {
            int classes = strings.getStringsCount();
            return inputs -> FittedSvm.classifyOrdinals(inputs.getFirst(), model, counts, classes, probA, probB).outputs();
        }
        var classes = labels.getIntsList();
        return inputs -> FittedSvm.classify(inputs.getFirst(), model, counts, classes, probA, probB).outputs();
    }

    private static Kernel kernel(Map<String, AttributeProto> attrs) {
            String name = text(attrs, "kernel_type", "LINEAR");
            KernelType type = switch (name) {
                case "LINEAR" -> KernelType.LINEAR;
                case "POLY" -> KernelType.POLY;
                case "RBF" -> KernelType.RBF;
                case "SIGMOID" -> KernelType.SIGMOID;
                default -> throw new IllegalArgumentException("Invalid SVM kernel_type: " + name);
            };
            var params = floats(attrs, "kernel_params");
            if (params.isEmpty()) return new Kernel(type, 0, 0, 0);
            require(params.size() == 3, "SVM kernel_params must contain gamma, coef0, and degree");
            float degree = params.get(2);
            require(type != KernelType.POLY || degree >= Integer.MIN_VALUE && degree < 0x1p31,
                    "SVM polynomial degree must fit INT32");
            return new Kernel(type, params.get(0), params.get(1), (int) degree);
        }
    private static long integer(Map<String, AttributeProto> attrs, String key) {
        var value = attrs.get(key);
        return value == null ? 0 : value.getI();
    }

    private static String text(Map<String, AttributeProto> attrs, String key, String fallback) {
        var value = attrs.get(key);
        return value == null ? fallback : value.getS().toStringUtf8();
    }

    private static List<Float> floats(Map<String, AttributeProto> attrs, String key) {
        var value = attrs.get(key);
        return value == null ? List.of() : value.getFloatsList();
    }
}
