package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.*;
import io.github.pho001.synaptik.tensor.operation.*;
import io.github.pho001.synaptik.tensor.ops.ConvolutionOps;
import io.github.pho001.synaptik.tensor.ops.CreationOps;
import io.github.pho001.synaptik.tensor.ops.ExtraPoolingOps;
import io.github.pho001.synaptik.tensor.ops.PoolingOps;
import io.github.pho001.synaptik.tensor.ops.TransposedConvolutionOps;
import io.github.pho001.synaptik.tensor.shape.*;
import java.util.Arrays;
import java.util.List;

/** Spatial adjoints retain native convolution and linear-window structure. */
final class SpatialVjpRules {
    private SpatialVjpRules() {}

    static List<Tensor> apply(SpatialOperation operation, List<Tensor> inputs,
            List<Tensor> outputs, int outputIndex, Tensor gradient) {
        Tensor input = inputs.getFirst();
        return switch (operation) {
            case SpatialOperation.Conv2d _, SpatialOperation.Conv3d _,
                 SpatialOperation.Conv2dInputGrad _, SpatialOperation.Conv2dWeightGrad _,
                 SpatialOperation.Conv3dInputGrad _, SpatialOperation.Conv3dWeightGrad _ ->
                    ConvolutionVjp.apply(operation, inputs, gradient);
            case SpatialOperation.TransposedConvolution transposed ->
                    TransposedConvolutionOps.adjointComposition(transposed, inputs, gradient);
            case SpatialOperation.SameConvolution _, SpatialOperation.Convolution _ ->
                    ConvolutionOps.adjointComposition(operation, inputs, gradient);
            case SpatialOperation.IndexedMaxPool indexed ->
                    List.of(PoolingOps.indexedMaxPoolAdjoint(input, outputs.get(1), gradient, indexed.columnMajor()));
            case SpatialOperation.DescriptorPool pool when pool.reduction() == SpatialOperation.PoolReduction.MAX -> {
                var winners = PoolingOps.maxPoolWithIndices(input, pool, false);
                yield List.of(PoolingOps.indexedMaxPoolAdjoint(input, winners.indices(), gradient, false));
            }
            case SpatialOperation.DescriptorPool pool -> List.of(PoolingOps.descriptorWindowAdjoint(input, gradient, pool));
            case SpatialOperation.MaxUnpool pool -> {
                var dx = ExtraPoolingOps.maxUnpoolAdjoint(input, inputs.get(1),
                        pool.explicitShape() ? inputs.get(2) : null, gradient, pool);
                yield pool.explicitShape() ? Arrays.asList(dx, null, null) : Arrays.asList(dx, null);
            }
            case SpatialOperation.MaxPool2d _, SpatialOperation.MaxPool3d _,
                 SpatialOperation.MaxPool2dGrad _, SpatialOperation.MaxPool2dGather _,
                 SpatialOperation.MaxPool3dGrad _, SpatialOperation.MaxPool3dGather _ ->
                    PoolingVjp.apply(operation, inputs, gradient);
            case SpatialOperation.AveragePool2d(var geometry) -> List.of(averagePool(input, gradient, window(geometry)));
            case SpatialOperation.AveragePool3d(var geometry) -> List.of(averagePool(input, gradient, window(geometry)));
            case SpatialOperation.WindowSum2d(var window) ->
                    List.of(produce(new SpatialOperation.WindowSum2dTranspose(input.descriptor().shape(), window), gradient));
            case SpatialOperation.WindowSum3d(var window) ->
                    List.of(produce(new SpatialOperation.WindowSum3dTranspose(input.descriptor().shape(), window), gradient));
            case SpatialOperation.WindowSum2dTranspose(var shape, var window) ->
                    List.of(produce(new SpatialOperation.WindowSum2d(window), gradient));
            case SpatialOperation.WindowSum3dTranspose(var shape, var window) ->
                    List.of(produce(new SpatialOperation.WindowSum3d(window), gradient));
            case SpatialOperation.UnfoldAxis(var axis, var size, var step) -> {
                int normalized = normalizeAxis(axis, input.descriptor().shape().rank());
                long extent = ((StaticDimension) input.descriptor().shape().dimension(normalized)).size();
                yield List.of(gradient.foldAxis(normalized, extent, step));
            }
            case SpatialOperation.FoldAxis(var axis, var outputSize, var step) -> {
                Shape shape = input.descriptor().shape();
                long size = ((StaticDimension) shape.dimension(shape.rank() - 1)).size();
                yield List.of(gradient.unfold(axis, size, step));
            }
            case SpatialOperation.Unfold2d(var window) -> List.of(gradient.fold2d(input.descriptor().shape(), window));
            case SpatialOperation.PaddedUnfold2d(var window, var value) -> List.of(gradient.fold2d(input.descriptor().shape(), window));
            case SpatialOperation.Fold2d(var shape, var window) -> List.of(gradient.unfold2d(window));
            case SpatialOperation.Unfold3d(var window) -> List.of(gradient.fold3d(input.descriptor().shape(), window));
            case SpatialOperation.PaddedUnfold3d(var window, var value) -> List.of(gradient.fold3d(input.descriptor().shape(), window));
            case SpatialOperation.Fold3d(var shape, var window) -> List.of(gradient.unfold3d(window));
        };
    }

    private static int normalizeAxis(int axis, int rank) { return axis < 0 ? axis + rank : axis; }

    private static Tensor produce(SpatialOperation operation, Tensor input) {
        return new TensorProducer(operation, List.of(input)).output(0);
    }

    private static Window2dAttrs window(AveragePool2dAttrs geometry) {
        return new Window2dAttrs(geometry.kernelHeight(), geometry.kernelWidth(), geometry.strideHeight(), geometry.strideWidth(), geometry.paddingHeight(), geometry.paddingWidth(), geometry.dilationHeight(), geometry.dilationWidth(), geometry.ceilMode());
    }
    private static Window3dAttrs window(AveragePool3dAttrs geometry) {
        return new Window3dAttrs(geometry.kernelDepth(), geometry.kernelHeight(), geometry.kernelWidth(), geometry.strideDepth(), geometry.strideHeight(), geometry.strideWidth(), geometry.paddingDepth(), geometry.paddingHeight(), geometry.paddingWidth(), geometry.dilationDepth(), geometry.dilationHeight(), geometry.dilationWidth(), geometry.ceilMode());
    }
    private static Tensor averagePool(Tensor input, Tensor gradient, Window2dAttrs window) {
        Tensor divisor = CreationOps.scalar(ScalarValue.one(input.descriptor().dataType()))
                .expand(Shape.of(window.kernelHeight(), window.kernelWidth())).sum();
        return produce(new SpatialOperation.WindowSum2dTranspose(input.descriptor().shape(), window),
                gradient.div(divisor));
    }

    private static Tensor averagePool(Tensor input, Tensor gradient, Window3dAttrs window) {
        Tensor divisor = CreationOps.scalar(ScalarValue.one(input.descriptor().dataType()))
                .expand(Shape.of(window.kernelDepth(), window.kernelHeight(), window.kernelWidth())).sum();
        return produce(new SpatialOperation.WindowSum3dTranspose(input.descriptor().shape(), window),
                gradient.div(divisor));
    }
}
