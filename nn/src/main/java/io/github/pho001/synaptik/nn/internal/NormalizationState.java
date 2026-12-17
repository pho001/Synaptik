package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.nn.initialization.Initializer;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.DataTypePromotion;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.ChannelNormalizationOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;

/** Trainable normalization parameters and BatchNorm's running statistics. */
public final class NormalizationState {
    private NormalizationState() {}

    public record Parameters(Tensor scale, Tensor bias) {}
    public record RunningStatistics(String meanName, Tensor mean, String varianceName, Tensor variance) {}

    /** Activation first, then affine state and both running statistics in stable port order. */
    public record BatchOptions(int axis, double momentum, double epsilon) {
        public List<Tensor> apply(List<Tensor> ports, boolean training) {
            var input = ports.getFirst();
            var scale = ports.get(1);
            var bias = ports.get(2);
            var mean = ports.get(3);
            var variance = ports.get(4);
            var stateType = mean.descriptor().dataType();
            var operationType = DataTypePromotion.promoteFloating(input.descriptor().dataType(), stateType);
            var stabilizer = scalar(epsilon, operationType);
            if (!training)
                return List.of(input.batchNormInference(axis, scale, bias, mean, variance, stabilizer), mean, variance);
            var next = input.batchNormTraining(axis, scale, bias, mean, variance, scalar(momentum, operationType), stabilizer);
            return List.of(next.output(), cast(next.nextRunningMean(), stateType), cast(next.nextRunningVariance(), stateType));
        }
    }

    public static Tensor channel(Tensor input, Tensor scale, Tensor bias, long groups, float epsilon) {
        var type = DataTypePromotion.promoteFloating(input.descriptor().dataType(), scale.descriptor().dataType());
        var statistics = type == DataType.FLOAT16 || type == DataType.BFLOAT16 ? DataType.FLOAT32 : type;
        var prepared = cast(input, type);
        var weights = cast(scale, type);
        var offset = cast(bias, type);
        return groups != 0 ? ChannelNormalizationOps.groupNorm(prepared, weights, offset, groups, epsilon, statistics)
                : ChannelNormalizationOps.instanceNorm(prepared, weights, offset, epsilon);
    }

    public static Tensor trailing(Tensor input, Tensor scale, Tensor bias, Shape normalizedShape, double epsilon) {
        var type = DataTypePromotion.promoteFloating(input.descriptor().dataType(), scale.descriptor().dataType());
        var stabilizer = scalar(epsilon, type);
        return bias == null ? input.rmsNorm(normalizedShape, scale, stabilizer)
                : input.layerNorm(normalizedShape, scale, bias, stabilizer);
    }

    public static ScalarValue scalar(double value, DataType type) {
        return switch (type) {
            case FLOAT64 -> ScalarValue.float64(value);
            case FLOAT32, FLOAT16 -> ScalarValue.float32((float) value);
            case BFLOAT16 -> ScalarValue.bfloat16((float) value);
            default -> throw new IllegalArgumentException("normalization requires F64/F32/F16/BF16");
        };
    }

    private static Tensor cast(Tensor value, DataType type) {
        return value.descriptor().dataType() == type ? value : value.cast(type);
    }

    public static Parameters parameters(String name, Shape shape, Initializer biasInitializer,
                                        long seed, StateDeclaration parameter) {
        Tensor scale = parameter.declare(name + "/scale", shape, Initializers.ones(), seed);
        Tensor bias = biasInitializer == null ? null
                : parameter.declare(name + "/bias", shape, biasInitializer, seed + 2);
        return new Parameters(scale, bias);
    }

    public static RunningStatistics runningStatistics(String name, Shape channels, long seed, StateDeclaration buffer) {
        String meanName = name + "/runningMean";
        String varianceName = name + "/runningVariance";
        return new RunningStatistics(meanName, buffer.declare(meanName, channels, Initializers.zeros(), seed),
                varianceName, buffer.declare(varianceName, channels, Initializers.ones(), seed));
    }
}
