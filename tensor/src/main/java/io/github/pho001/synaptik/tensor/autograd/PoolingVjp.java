package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation;
import java.util.Arrays;
import java.util.List;

/** Pool selection is discrete; only the selected cotangent/tangent is differentiated. */
final class PoolingVjp {
    private PoolingVjp() {}

    static List<Tensor> apply(SpatialOperation operation, List<Tensor> inputs, Tensor gradient) {
        Tensor input = inputs.getFirst();
        return switch (operation) {
            case SpatialOperation.MaxPool2d(var geometry) ->
                    List.of(apply(new SpatialOperation.MaxPool2dGrad(geometry), input, gradient));
            case SpatialOperation.MaxPool3d(var geometry) ->
                    List.of(apply(new SpatialOperation.MaxPool3dGrad(geometry), input, gradient));
            case SpatialOperation.MaxPool2dGrad(var geometry) ->
                    Arrays.asList(null, apply(new SpatialOperation.MaxPool2dGather(geometry), input, gradient));
            case SpatialOperation.MaxPool3dGrad(var geometry) ->
                    Arrays.asList(null, apply(new SpatialOperation.MaxPool3dGather(geometry), input, gradient));
            case SpatialOperation.MaxPool2dGather(var geometry) ->
                    Arrays.asList(null, apply(new SpatialOperation.MaxPool2dGrad(geometry), input, gradient));
            case SpatialOperation.MaxPool3dGather(var geometry) ->
                    Arrays.asList(null, apply(new SpatialOperation.MaxPool3dGrad(geometry), input, gradient));
            default -> throw new IllegalArgumentException("Not a maximum pool operation: " + operation);
        };
    }

    private static Tensor apply(SpatialOperation operation, Tensor input, Tensor gradient) {
        return new TensorProducer(operation, List.of(input, gradient)).output(0);
    }
}
