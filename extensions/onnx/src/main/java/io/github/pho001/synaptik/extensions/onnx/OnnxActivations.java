package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.CastValueConversions;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.ActivationOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.Arrays;
import java.util.List;
import java.util.Map;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

final class OnnxActivations {
    private static final Dimension SINGLETON = new StaticDimension(1);

    private OnnxActivations() {}

    static Plan decode(String kind, Map<String, AttributeProto> attrs, long opset) {
        return switch (kind) {
            case "Elu", "Celu", "Swish", "ThresholdedRelu" -> new Plan(kind, attribute(attrs, "alpha", 1), 1, opset);
            case "Selu" -> new Plan(kind, attribute(attrs, "alpha", opset < 6 ? 1.6732f : 1.67326319217681884765625f),
                    attribute(attrs, "gamma", opset < 6 ? 1.0507f : 1.05070102214813232421875f), opset);
            case "LeakyRelu" -> new Plan(kind, attribute(attrs, "alpha", 0.01f), 0, opset);
            case "HardSigmoid" -> new Plan(kind, attribute(attrs, "alpha", 0.2f), attribute(attrs, "beta", 0.5f), opset);
            case "Shrink" -> new Plan(kind, attribute(attrs, "lambd", 0.5f), attribute(attrs, "bias", 0), opset);
            case "HardSwish", "Softplus", "Softsign", "Mish", "PRelu" -> new Plan(kind, 0, 0, opset);
            default -> throw new IllegalArgumentException("Unsupported ONNX activation: " + kind);
        };
    }

    record Plan(String kind, float alpha, float beta, long opset) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            var input = operands.getFirst();
            return List.of(apply(input, operands.size() == 1 ? null : operands.getLast()));
        }

        Tensor apply(Tensor input, Tensor slope) {
            return switch (kind) {
                case "Elu" -> ActivationOps.elu(input, alpha, 1);
                case "Selu" -> selu(input, alpha, beta, opset);
                case "Celu" -> ActivationOps.celu(input, alpha);
                // Keep a real producer even for slope 1, so that this use can be edited independently.
                case "LeakyRelu" -> Float.isFinite(alpha) ? ActivationOps.leakyRelu(input, (double) alpha)
                        : ActivationOps.leakyRelu(input, alpha);
                case "HardSigmoid" -> ActivationOps.hardSigmoid(input, alpha, beta);
                case "HardSwish" -> ActivationOps.hardSwish(input);
                case "Swish" -> ActivationOps.swish(input, alpha);
                case "Softplus" -> ActivationOps.softplus(input);
                case "Softsign" -> ActivationOps.softsign(input);
                case "ThresholdedRelu" -> ActivationOps.thresholdedRelu(input, alpha);
                case "Mish" -> ActivationOps.mish(input);
                case "Shrink" -> ActivationOps.shrink(input, alpha, beta);
                case "PRelu" -> ActivationOps.prelu(input, opset < 7 ? legacySlope(input, slope) : slope);
                default -> throw new AssertionError(kind);
            };
        }
    }

    private static Tensor selu(Tensor x, float alpha, float gamma, long opset) {
        var type = x.descriptor().dataType();
        var a = OnnxSpatial.floatingScalar(type, alpha);
        var g = OnnxSpatial.floatingScalar(type, gamma);
        if (finite(a) && finite(g)) return ActivationOps.elu(x, alpha, gamma);

        // The subtraction can produce infinity minus infinity, or a zero that infinite gamma multiplies.
        var zero = Tensor.scalar(ScalarValue.zero(type));
        var useExponentialBranch = opset < 6 ? x.lessOrEqual(zero) : x.lessThan(zero);
        var negative = x.exp().mul(a).sub(a).mul(g);
        return Tensor.where(useExponentialBranch, negative, x.mul(g));
    }

    private static boolean finite(ScalarValue value) {
        return Double.isFinite(CastValueConversions.convert(value, DataType.FLOAT64).float64Value());
    }

    private static Tensor legacySlope(Tensor input, Tensor slope) {
        var target = input.descriptor().shape();
        var shape = slope.descriptor().shape();
        if (shape.rank() > target.rank() && shape.knownElementCount().orElse(-1) == 1) {
            return slope.reshape(Shape.scalar());
        }
        // Keep trailing alignment when it works; otherwise a vector can name the unique matching channel axis.
        if (shape.rank() == 1 && target.rank() > 1) {
            var width = shape.dimension(0);
            var trailing = target.dimension(-1);
            if (!width.equals(SINGLETON) && width.isStatic() && trailing.isStatic() && !width.equals(trailing)) {
                int channel = -1;
                for (int axis = 0; axis < target.rank() - 1; axis++) {
                    if (width.equals(target.dimension(axis))) {
                        require(channel < 0, "PRelu legacy slope matches multiple input axes");
                        channel = axis;
                    }
                }
                require(channel >= 0, "PRelu legacy slope matches no input axis");
                var aligned = new Dimension[target.rank()];
                Arrays.fill(aligned, SINGLETON);
                aligned[channel] = width;
                return slope.reshape(Shape.ofDimensions(aligned));
            }
        }

        return slope;
    }

    private static float attribute(Map<String, AttributeProto> attrs, String name, float fallback) {
        return OnnxImport.floatAttribute(attrs.get(name), fallback);
    }
}
