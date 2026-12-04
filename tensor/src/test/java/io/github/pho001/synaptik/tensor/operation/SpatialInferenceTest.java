package io.github.pho001.synaptik.tensor.operation;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.ConvolutionOps;
import io.github.pho001.synaptik.tensor.ops.PoolingOps;
import io.github.pho001.synaptik.tensor.ops.WindowOps;
import io.github.pho001.synaptik.tensor.shape.*;
import java.util.List;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class SpatialInferenceTest {
    private static TensorDescriptor descriptor(DataType type, long... shape) {
        return new TensorDescriptor(type, Shape.of(shape));
    }

    @Test
    void adjointsRejectCotangentsFromAnotherPrimalDomain() {
        Shape image = Shape.of(1, 2, 5, 5), kernel = Shape.of(4, 2, 3, 3);
        var geometry = Conv2dAttrs.defaults();
        var x = new TensorDescriptor(DataType.FLOAT32, image);
        var w = new TensorDescriptor(DataType.FLOAT32, kernel);
        var wrongGradient = descriptor(DataType.FLOAT32, 1, 4, 2, 3);
        assertThrows(IllegalArgumentException.class, () -> SpatialInference.infer(
                new SpatialOperation.Conv2dInputGrad(image, geometry), List.of(wrongGradient, w)));
        assertThrows(IllegalArgumentException.class, () -> SpatialInference.infer(
                new SpatialOperation.Conv2dWeightGrad(kernel, geometry), List.of(x, wrongGradient)));
        var pool = new MaxPool2dAttrs(2, 2, 2, 2, 0, 0, 1, 1, false);
        assertThrows(IllegalArgumentException.class, () -> SpatialInference.infer(
                new SpatialOperation.MaxPool2dGrad(pool), List.of(x, descriptor(DataType.FLOAT32, 1, 2, 3, 2))));
        assertThrows(IllegalArgumentException.class, () -> SpatialInference.infer(
                new SpatialOperation.MaxPool2dGather(pool), List.of(x, descriptor(DataType.FLOAT32, 1, 2, 5, 4))));
        assertThrows(IllegalArgumentException.class, () -> SpatialInference.infer(
                new SpatialOperation.MaxPool2dGather(pool), List.of(x, descriptor(DataType.INT32, 1, 2, 5, 5))));
        var window2 = new Window2dAttrs(2, 2, 2, 2, 0, 0, 1, 1, false);
        assertThrows(IllegalArgumentException.class, () -> SpatialInference.infer(
                new SpatialOperation.WindowSum2dTranspose(image, window2),
                List.of(descriptor(DataType.FLOAT32, 1, 2, 3, 2))));
        assertThrows(IllegalArgumentException.class, () -> SpatialInference.infer(
                new SpatialOperation.WindowSum2dTranspose(image, window2),
                List.of(descriptor(DataType.INT32, 1, 2, 2, 2))));
        var window3 = new Window3dAttrs(2, 2, 2, 2, 2, 2, 0, 0, 0, 1, 1, 1, false);
        assertThrows(IllegalArgumentException.class, () -> SpatialInference.infer(
                new SpatialOperation.WindowSum3dTranspose(Shape.of(1, 2, 5, 5, 5), window3),
                List.of(descriptor(DataType.FLOAT32, 1, 2, 2, 3, 2))));
    }

    @Test
    void groupedBiasedConvolutionPromotesAllOperandsAndPreservesEmptyBatch() {
        var operation = new SpatialOperation.Conv2d(new Conv2dAttrs(2, 1, 1, 0, 1, 2, 2), true);
        var inputs = List.of(descriptor(DataType.FLOAT16, 0, 4, 7, 8),
                descriptor(DataType.FLOAT32, 6, 2, 3, 2), descriptor(DataType.FLOAT64, 6));
        var output = SpatialInference.infer(operation, inputs);
        assertEquals(List.of(descriptor(DataType.FLOAT64, 0, 6, 4, 6)), output);
        assertThrows(UnsupportedOperationException.class, output::clear);
        Tensor result = ConvolutionOps.conv2d(Tensor.input(inputs.get(0)), Tensor.input(inputs.get(1)),
                Tensor.input(inputs.get(2)), operation.geometry());
        assertEquals(output.getFirst(), result.descriptor());
        assertEquals(operation, result.provenance().orElseThrow().producer().operation());
    }

    @Test
    void convolutionRejectsGroupedChannelAndBiasMismatchesBeforeSpatialFit() {
        var operation = new SpatialOperation.Conv3d(Conv3dAttrs.defaults(), true);
        assertThrows(IllegalArgumentException.class, () -> SpatialInference.infer(operation, List.of(
                descriptor(DataType.FLOAT32, 1, 3, 1, 1, 1),
                descriptor(DataType.FLOAT32, 4, 2, 3, 3, 3), descriptor(DataType.FLOAT32, 5))));
        assertThrows(IllegalArgumentException.class, () -> SpatialInference.infer(operation, List.of(
                descriptor(DataType.FLOAT32, 1, 2, 1, 1, 1),
                descriptor(DataType.FLOAT32, 4, 2, 3, 3, 3), descriptor(DataType.FLOAT32, 5))));
        assertThrows(IllegalArgumentException.class, () -> SpatialInference.infer(operation, List.of(
                descriptor(DataType.FLOAT32, 1, 2, 1, 1, 1),
                descriptor(DataType.FLOAT32, 4, 2, 3, 3, 3), descriptor(DataType.FLOAT32, 4))));
    }

    @Test
    void symbolicWindowsRoundTripExactDimensionsAndRejectUnrelatedColumnSymbols() {
        Dimension batch = new DynamicDimension("batch"), channels = new DynamicDimension("channels");
        Dimension height = new DynamicDimension("height"), width = new DynamicDimension("width");
        Shape shape = Shape.ofDimensions(batch, channels, height, width);
        var window = new Window2dAttrs(3, 2, 2, 3, 1, 2, 2, 1, true);
        var source = new TensorDescriptor(DataType.FLOAT32, shape);
        var columns = SpatialInference.infer(new SpatialOperation.Unfold2d(window), List.of(source)).getFirst();
        assertSame(batch, columns.shape().dimension(0));
        var folded = SpatialInference.infer(new SpatialOperation.Fold2d(shape, window), List.of(columns)).getFirst();
        assertSame(shape, folded.shape());
        Shape unrelated = Shape.ofDimensions(batch, columns.shape().dimension(1), new DynamicDimension("other"));
        assertThrows(IllegalArgumentException.class, () -> SpatialInference.infer(
                new SpatialOperation.Fold2d(shape, window), List.of(new TensorDescriptor(DataType.FLOAT32, unrelated))));
    }

    @Test
    void literalCeilPoolingRetainsAllPaddingTerminalWindows() {
        Tensor input = Tensor.input(descriptor(DataType.FLOAT32, 1, 1, 2, 2));
        var maximum = new MaxPool2dAttrs(1, 1, 3, 3, 0, 0, 1, 1, true);
        var average = new AveragePool2dAttrs(1, 1, 3, 3, 0, 0, 1, 1, true);
        assertEquals(Shape.of(1, 1, 2, 2), PoolingOps.maxPool2d(input, maximum).descriptor().shape());
        assertEquals(Shape.of(1, 1, 2, 2), PoolingOps.averagePool2d(input, average).descriptor().shape());
        assertThrows(ArithmeticException.class, () -> SpatialInference.infer(
                new SpatialOperation.MaxPool2d(new MaxPool2dAttrs(1, 1, 1, 1, Long.MAX_VALUE, 0, 1, 1, false)),
                List.of(input.descriptor())));
    }

    @Test
    void explicitPaddingRetainsExactBitsAndRejectsImplicitTypeConversion() {
        Tensor input = Tensor.input(descriptor(DataType.FLOAT32, 1, 1, 2, 2, 2));
        var window = new Window3dAttrs(2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, true);
        ScalarValue padding = ScalarValue.float32(Float.intBitsToFloat(0xFFC12345));
        Tensor columns = WindowOps.unfold3d(input, window, padding);
        var operation = assertInstanceOf(SpatialOperation.PaddedUnfold3d.class,
                columns.provenance().orElseThrow().producer().operation());
        assertSame(padding, operation.paddingValue());
        assertThrows(IllegalArgumentException.class,
                () -> WindowOps.unfold3d(input, window, ScalarValue.float64(0)));
        assertEquals(input.descriptor(), WindowOps.fold3d(columns, input.descriptor().shape(), window).descriptor());
    }

    @Test
    void axisUnfoldAllowsBooleanWhileFoldIsNumericAndSupportsZeroTarget() {
        Tensor bool = Tensor.input(descriptor(DataType.BOOL, 2, 5));
        Tensor windows = WindowOps.unfold(bool, -1, 3, 2);
        assertEquals(descriptor(DataType.BOOL, 2, 2, 3), windows.descriptor());
        assertEquals(1, assertInstanceOf(SpatialOperation.UnfoldAxis.class,
                windows.provenance().orElseThrow().producer().operation()).axis());
        assertThrows(IllegalArgumentException.class, () -> WindowOps.foldAxis(windows, -1, 5, 2));
        Tensor empty = Tensor.input(descriptor(DataType.INT64, 2, 0, 3));
        assertEquals(descriptor(DataType.INT64, 2, 0), WindowOps.foldAxis(empty, -1, 0, 2).descriptor());
        assertThrows(IllegalArgumentException.class, () -> WindowOps.foldAxis(empty, -1, 5, 2));
        assertThrows(IndexOutOfBoundsException.class, () -> WindowOps.unfold(bool, Integer.MIN_VALUE, 0, 0));
    }

    @Test
    void rankOneConveniencesRetainOrdinaryRankTwoProducers() {
        Tensor input = Tensor.input(descriptor(DataType.FLOAT32, 2, 4, 9));
        Tensor weight = Tensor.input(descriptor(DataType.FLOAT32, 6, 2, 3));
        Tensor bias = Tensor.input(descriptor(DataType.FLOAT32, 6));
        Tensor result = ConvolutionOps.conv1d(input, weight, bias, new Conv1dAttrs(2, 1, 1, 2));
        assertEquals(Shape.of(2, 6, 5), result.descriptor().shape());
        var squeeze = result.provenance().orElseThrow().producer();
        assertInstanceOf(Operation.Squeeze.class, squeeze.operation());
        var convolution = squeeze.inputs().getFirst().provenance().orElseThrow().producer();
        assertInstanceOf(SpatialOperation.Conv2d.class, convolution.operation());
        assertSame(bias, convolution.inputs().get(2));
        Tensor pool = PoolingOps.averagePool1d(input, new AveragePool1dAttrs(3, 2, 1, 1, true));
        assertEquals(Shape.of(2, 4, 5), pool.descriptor().shape());
        assertInstanceOf(Operation.Squeeze.class, pool.provenance().orElseThrow().producer().operation());
    }
}
