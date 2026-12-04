package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.ops.PopulationBatchNormOps;
import io.github.pho001.synaptik.tensor.ops.PopulationBatchNormOps.Layout;
import io.github.pho001.synaptik.tensor.ops.PopulationBatchNormOps.Statistic;
import java.util.Arrays;
import java.util.EnumSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;
import static io.github.pho001.synaptik.extensions.onnx.OnnxImport.integerAttribute;

final class OnnxBatchNormalization {
    private OnnxBatchNormalization() {}

    static Plan decode(List<String> outputs, Map<String, AttributeProto> attrs, long opset) {
        boolean training = training(outputs, attrs, opset);
        var layout = opset >= 9 || OnnxReduction.flag(attrs, "spatial", 1) ? Layout.CHANNELS : Layout.FEATURES;
        var statistics = EnumSet.noneOf(Statistic.class);
        if (training) {
            if (named(outputs, 1)) statistics.add(Statistic.RUNNING_MEAN);
            if (named(outputs, 2)) statistics.add(Statistic.RUNNING_VARIANCE);
            if (named(outputs, 3)) statistics.add(Statistic.BATCH_MEAN);
            if (named(outputs, 4)) statistics.add(Statistic.BATCH_VARIANCE);
        }
        float momentum = statistics.contains(Statistic.RUNNING_MEAN) || statistics.contains(Statistic.RUNNING_VARIANCE)
                ? coefficient(attrs, "momentum", 0.9f) : 0.9f;
        return new Plan(opset, outputs.size(), training, layout, coefficient(attrs, "epsilon", 1.0e-5f),
                momentum, Set.copyOf(statistics));
    }

    record Plan(long opset, int slots, boolean training, Layout layout, float epsilon, float momentum,
                Set<Statistic> statistics) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> inputs, OnnxImport.Regions regions) {
            require(inputs.size() == 5, "BatchNormalization requires five inputs");
            for (var input : inputs) require(input != null, "BatchNormalization inputs cannot be omitted");
            var x = inputs.getFirst();
            var scale = inputs.get(1);
            var bias = inputs.get(2);
            var mean = inputs.get(3);
            var variance = inputs.get(4);
            var xType = type(x);
            var affineType = type(scale);
            var statsType = type(mean);
            require(affineType == type(bias) && statsType == type(variance)
                            && (opset >= 15 || xType == affineType) && (opset >= 14 || xType == statsType),
                    "BatchNormalization input dtypes do not satisfy opset " + opset);
            require(supported(xType, opset) && supported(affineType, opset) && supported(statsType, opset),
                    "Unsupported BatchNormalization dtype in opset " + opset);
            int rank = x.descriptor().shape().rank();
            require(opset < 6 ? rank == 4 : rank >= (opset < 9 ? 2 : 1),
                    "Unsupported BatchNormalization input rank " + rank + " in opset " + opset);
            boolean rankOne = rank == 1;
            if (rankOne) x = x.expandDims(1);
            var result = new Tensor[slots];
            Tensor y;
            if (training) {
                var batch = PopulationBatchNormOps.training(x, scale, bias, mean, variance, layout, epsilon, momentum, statistics);
                y = batch.output();
                if (statistics.contains(Statistic.RUNNING_MEAN)) result[1] = batch.runningMean();
                if (statistics.contains(Statistic.RUNNING_VARIANCE)) result[2] = batch.runningVariance();
                if (statistics.contains(Statistic.BATCH_MEAN)) result[3] = batch.batchMean();
                if (statistics.contains(Statistic.BATCH_VARIANCE)) result[4] = batch.batchVariance();
            } else {
                y = PopulationBatchNormOps.inference(x, scale, bias, mean, variance, layout, epsilon);
            }
            result[0] = rankOne ? y.squeeze(1) : y;
            return Arrays.asList(result);
        }
    }

    private static boolean training(List<String> outputs, Map<String, AttributeProto> attrs, long opset) {
        require(named(outputs, 0), "BatchNormalization requires output Y");
        if (opset >= 14) {
            boolean training = OnnxReduction.flag(attrs, "training_mode", 0);
            require(outputs.size() <= 3 && (training || !named(outputs, 1) && !named(outputs, 2)),
                    "BatchNormalization training_mode does not match the output slots");
            return training;
        }
        // Legacy schemas permit one or five physical slots, including empty optional positions.
        require(outputs.size() == 1 || outputs.size() == 5, "Legacy BatchNormalization requires one or five output slots");
        boolean training = outputs.size() == 5;
        if (opset < 7) require(training == (integerAttribute(attrs.get("is_test"), 0) == 0),
                "BatchNormalization is_test does not match the output slots");
        return training;
    }

    private static boolean named(List<String> outputs, int slot) {
        return outputs.size() > slot && !outputs.get(slot).isEmpty();
    }

    private static DataType type(Tensor value) {
        return value.descriptor().dataType();
    }

    private static boolean supported(DataType type, long opset) {
        return switch (type) {
            case FLOAT16, FLOAT32, FLOAT64 -> true;
            case BFLOAT16 -> opset >= 14;
            default -> false;
        };
    }

    private static float coefficient(Map<String, AttributeProto> attrs, String name, float fallback) {
        var attribute = attrs.get(name);
        if (attribute == null) return fallback;
        require(attribute.getType() == AttributeProto.AttributeType.FLOAT && attribute.hasF(), name + " must be FLOAT");
        return attribute.getF();
    }
}
