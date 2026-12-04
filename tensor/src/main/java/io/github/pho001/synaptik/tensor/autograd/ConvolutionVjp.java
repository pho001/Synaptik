package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.DataTypePromotion;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation;
import java.util.List;

/** Bilinear convolution transposes, retained as primitives through higher-order AD. */
final class ConvolutionVjp {
    private ConvolutionVjp() {}

    static List<Tensor> apply(SpatialOperation operation, List<Tensor> inputs, Tensor gradient) {
        DataType type = gradient.descriptor().dataType();
        for (Tensor input : inputs) type = DataTypePromotion.promoteFloating(type, input.descriptor().dataType());
        Tensor first = cast(inputs.get(0), type), second = cast(inputs.get(1), type);
        Tensor cotangent = cast(gradient, type);
        return switch (operation) {
            case SpatialOperation.Conv2d(var geometry, var bias) -> ordinary(inputs, cotangent,
                    produce(new SpatialOperation.Conv2dInputGrad(inputs.get(0).descriptor().shape(), geometry), cotangent, second),
                    produce(new SpatialOperation.Conv2dWeightGrad(inputs.get(1).descriptor().shape(), geometry), first, cotangent));
            case SpatialOperation.Conv3d(var geometry, var bias) -> ordinary(inputs, cotangent,
                    produce(new SpatialOperation.Conv3dInputGrad(inputs.get(0).descriptor().shape(), geometry), cotangent, second),
                    produce(new SpatialOperation.Conv3dWeightGrad(inputs.get(1).descriptor().shape(), geometry), first, cotangent));
            case SpatialOperation.Conv2dInputGrad(var shape, var geometry) -> List.of(
                    produce(new SpatialOperation.Conv2d(geometry, false), cotangent, second),
                    produce(new SpatialOperation.Conv2dWeightGrad(inputs.get(1).descriptor().shape(), geometry), cotangent, first));
            case SpatialOperation.Conv3dInputGrad(var shape, var geometry) -> List.of(
                    produce(new SpatialOperation.Conv3d(geometry, false), cotangent, second),
                    produce(new SpatialOperation.Conv3dWeightGrad(inputs.get(1).descriptor().shape(), geometry), cotangent, first));
            case SpatialOperation.Conv2dWeightGrad(var shape, var geometry) -> List.of(
                    produce(new SpatialOperation.Conv2dInputGrad(inputs.get(0).descriptor().shape(), geometry), second, cotangent),
                    produce(new SpatialOperation.Conv2d(geometry, false), first, cotangent));
            case SpatialOperation.Conv3dWeightGrad(var shape, var geometry) -> List.of(
                    produce(new SpatialOperation.Conv3dInputGrad(inputs.get(0).descriptor().shape(), geometry), second, cotangent),
                    produce(new SpatialOperation.Conv3d(geometry, false), first, cotangent));
            default -> throw new IllegalArgumentException("Not a convolution: " + operation);
        };
    }

    private static List<Tensor> ordinary(List<Tensor> inputs, Tensor gradient, Tensor inputGradient, Tensor weightGradient) {
        if (inputs.size() == 2) return List.of(inputGradient, weightGradient);
        int[] axes = new int[gradient.descriptor().shape().rank() - 1];
        // Batch and every spatial axis are contracted; the channel axis is retained.
        for (int axis = 1; axis < axes.length; axis++) axes[axis] = axis + 1;
        return List.of(inputGradient, weightGradient, gradient.sum(axes, false));
    }

    private static Tensor cast(Tensor input, DataType type) {
        return input.descriptor().dataType() == type ? input
                : new TensorProducer(new Operation.Cast(type), List.of(input)).output(0);
    }

    private static Tensor produce(SpatialOperation operation, Tensor left, Tensor right) {
        return new TensorProducer(operation, List.of(left, right)).output(0);
    }
}
