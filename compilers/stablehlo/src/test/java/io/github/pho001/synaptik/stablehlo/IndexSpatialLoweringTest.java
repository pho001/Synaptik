package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.*;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class IndexSpatialLoweringTest {
    @Test
    void shapeReadsConcreteExtentsAtSpecializationIncludingZero() {
        var batch = new DynamicDimension("batch");
        var x = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(batch, new StaticDimension(2)));
        var shape = new TensorProducer(new IndexOperation.ShapeOf(0, 2), List.of(x)).output(0);
        var empty = new TensorProducer(new IndexOperation.ShapeOf(1, 1), List.of(x)).output(0);
        var graph = GraphCapture.capture(CaptureRequest.forward(List.of(shape, shape.prod(), empty)).withInputs(List.of(x)));
        for (long size : new long[]{0, 1, 3}) {
            var compiled = StableHloLowering.lower(graph, new ShapeBindings(Map.of(batch, size)));
            var result = NativeExecution.execute(compiled, List.of(new byte[Math.toIntExact(size * 2 * Float.BYTES)]));
            assertArrayEquals(longs(size, 2), result.getFirst());
            assertArrayEquals(longs(size * 2), result.get(1));
            assertArrayEquals(new byte[0], result.getLast());
        }
    }

    @Test
    void batchedNdAndNegativeAxesPreserveExactIntegralValues() {
        Tensor x = input(DataType.INT64, 2, 3, 2), index = input(DataType.INT32, 2, 2, 1);
        var result = execute(List.of(x, index), List.of(x.gatherNd(index, 1)), List.of(
                longs(Long.MIN_VALUE, 1, 2, 3, Long.MAX_VALUE, 5, 6, 7, 8, 9, 10, 11), ints(2, 0, 1, 2)));
        assertArrayEquals(longs(Long.MAX_VALUE, 5, Long.MIN_VALUE, 1, 8, 9, 10, 11), result.getFirst());
        Tensor axis = input(DataType.INT64, 2), matrix = input(DataType.INT64, 2, 3);
        assertArrayEquals(longs(3, 1, 6, 4), execute(List.of(matrix, axis),
                List.of(matrix.gather(axis, -1)), List.of(longs(1, 2, 3, 4, 5, 6), longs(2, 0))).getFirst());
    }

    @Test
    void singletonAxisGatherBroadcastsTheSliceWithoutDroppingTheIndexCheck() {
        var data = input(DataType.INT64, 2, 1, 3);
        var coordinates = input(DataType.INT64, 2);
        var gather = data.gather(coordinates, 1);
        var input = longs(Long.MIN_VALUE, 2, 3, 4, 5, Long.MAX_VALUE);
        assertArrayEquals(longs(Long.MIN_VALUE, 2, 3, Long.MIN_VALUE, 2, 3, 4, 5, Long.MAX_VALUE, 4, 5, Long.MAX_VALUE),
                execute(List.of(data, coordinates), List.of(gather), List.of(input, longs(0, 0))).getFirst());
        assertThrows(RuntimeException.class,
                () -> execute(List.of(data, coordinates), List.of(gather), List.of(input, longs(0, 1))));
    }

    @Test
    void gatherFromSelectedColumnUsesLogicalRowCoordinates() {
        var matrix = input(DataType.INT64, 4, 3);
        var rows = input(DataType.INT32, 2, 2);
        var gather = matrix.select(1, -2).gather(rows, 0);
        var bytes = longs(1, Long.MIN_VALUE, 2, 3, 4, 5, 6, Long.MAX_VALUE, 7, 8, 9, 10);
        assertArrayEquals(longs(9, Long.MIN_VALUE, Long.MAX_VALUE, 9),
                execute(List.of(matrix, rows), List.of(gather), List.of(bytes, ints(3, 0, 2, 3))).getFirst());
        for (int invalid : new int[]{-1, 4})
            assertThrows(RuntimeException.class,
                    () -> execute(List.of(matrix, rows), List.of(gather), List.of(bytes, ints(0, invalid, 1, 2))));
    }

    @Test
    void scatterCollisionsUseBaseOnceAndModularIntegerArithmetic() {
        Tensor base = input(DataType.INT32, 3), indices = input(DataType.INT64, 3), updates = input(DataType.INT32, 3);
        var reductions = List.of(ScatterReduction.ADD, ScatterReduction.MUL, ScatterReduction.MIN, ScatterReduction.MAX);
        var outputs = reductions.stream().map(r -> base.scatterElements(indices, updates, -1, r)).toList();
        var result = execute(List.of(base, indices, updates), outputs,
                List.of(ints(2, 4, 9), longs(1, 1, 0), ints(3, -2, Integer.MAX_VALUE)));
        assertArrayEquals(ints(Integer.MIN_VALUE + 1, 5, 9), result.get(0));
        assertArrayEquals(ints(-2, -24, 9), result.get(1));
        assertArrayEquals(ints(2, -2, 9), result.get(2));
        assertArrayEquals(ints(Integer.MAX_VALUE, 4, 9), result.get(3));
        Tensor bits = input(DataType.BOOL, 3), bitUpdates = input(DataType.BOOL, 3);
        assertArrayEquals(new byte[]{0, 1, 1}, execute(List.of(bits, indices, bitUpdates),
                List.of(bits.scatterElements(indices, bitUpdates, 0)),
                List.of(new byte[]{1, 0, 0}, longs(2, 0, 1), new byte[]{1, 0, 1})).getFirst());
    }

    @Test
    void invalidBoundsAndDuplicateReplacementsThrowIncludingEmptySuffixes() {
        Tensor x = input(DataType.FLOAT32, 3), indices = input(DataType.INT64, 2), updates = input(DataType.FLOAT32, 2);
        assertThrows(RuntimeException.class, () -> execute(List.of(x, indices), List.of(x.gather(indices, 0)),
                List.of(floats(1, 2, 3), longs(0, -1))));
        assertThrows(RuntimeException.class, () -> execute(List.of(x, indices, updates), List.of(x.scatterElements(indices, updates, 0)),
                List.of(floats(1, 2, 3), longs(1, 1), floats(4, 5))));
        Tensor empty = input(DataType.FLOAT32, 3, 0), tuples = input(DataType.INT32, 2, 1), emptyUpdates = input(DataType.FLOAT32, 2, 0);
        assertThrows(RuntimeException.class, () -> execute(List.of(empty, tuples, emptyUpdates), List.of(empty.scatterNd(tuples, emptyUpdates)),
                List.of(new byte[0], ints(1, 1), new byte[0])));
        Tensor hot = input(DataType.INT32, 1);
        assertThrows(RuntimeException.class, () -> execute(List.of(hot), List.of(hot.oneHot(2)), List.of(ints(2))));
    }

    @Test
    void groupedConvolutionAndLiteralPaddingHaveTheSourceGeometry() {
        Tensor x = input(DataType.FLOAT64, 1, 2, 1, 2), w = input(DataType.FLOAT64, 2, 1, 1, 1), bias = input(DataType.FLOAT64, 2);
        assertArrayEquals(doubles(1, 5, 8, 11), execute(List.of(x, w, bias),
                List.of(x.conv2d(w, bias, new Conv2dAttrs(1, 1, 0, 0, 1, 1, 2))),
                List.of(doubles(-0.0, 2, 3, 4), doubles(2, 3), doubles(1, -1))).getFirst());
        Tensor point = input(DataType.FLOAT64, 1, 1, 1, 1), weight = input(DataType.FLOAT64, 1, 1, 1, 1);
        double[] padded = readDoubles(execute(List.of(point, weight),
                List.of(point.conv2d(weight, new Conv2dAttrs(1, 1, 1, 1, 1, 1, 1))),
                List.of(doubles(1), doubles(Double.POSITIVE_INFINITY))).getFirst());
        for (int i = 0; i < 9; i++) if (i == 4) assertEquals(Double.POSITIVE_INFINITY, padded[i]); else assertTrue(Double.isNaN(padded[i]));
        Tensor volume = input(DataType.FLOAT64, 1, 1, 2, 2, 2), volumeWeight = input(DataType.FLOAT64, 1, 1, 2, 2, 2);
        assertArrayEquals(doubles(204), execute(List.of(volume, volumeWeight), List.of(volume.conv3d(volumeWeight,
                new Conv3dAttrs(1, 1, 1, 0, 0, 0, 1, 1, 1, 1))),
                List.of(doubles(1, 2, 3, 4, 5, 6, 7, 8), doubles(1, 2, 3, 4, 5, 6, 7, 8))).getFirst());
    }

    @Test
    void terminalEmptyPoolWindowsAndNegativeZerosRemainDistinct() {
        Tensor x = input(DataType.FLOAT32, 1, 1, 2, 2);
        var result = execute(List.of(x), List.of(
                x.maxPool2d(new MaxPool2dAttrs(1, 1, 3, 3, 0, 0, 1, 1, true)),
                x.averagePool2d(new AveragePool2dAttrs(1, 1, 3, 3, 0, 0, 1, 1, true))), List.of(floats(-0.0f, 2, 3, 4)));
        assertArrayEquals(floats(-0.0f, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY), result.get(0));
        assertArrayEquals(floats(-0.0f, 0, 0, 0), result.get(1));
        Tensor low = input(DataType.FLOAT8_E4M3, 1, 1, 2, 2);
        byte[] lowMaximum = execute(List.of(low), List.of(low.maxPool2d(
                new MaxPool2dAttrs(1, 1, 3, 3, 0, 0, 1, 1, true))),
                List.of(new byte[]{(byte) 0xb8, 0, 0, 0})).getFirst();
        assertEquals((byte) 0xb8, lowMaximum[0]);
        for (int i = 1; i < lowMaximum.length; i++) assertEquals(0x7f, lowMaximum[i] & 0x7f, "NaN classification");
        Tensor zeros = input(DataType.FLOAT64, 1, 1, 1, 2);
        assertArrayEquals(doubles(0), execute(List.of(zeros), List.of(zeros.maxPool2d(
                new MaxPool2dAttrs(1, 2, 1, 1, 0, 0, 1, 1, false))), List.of(doubles(-0.0, 0))).getFirst());
    }

    @Test
    void paddedColumnsUseCanonicalOrderAndFoldOnlyValidOverlap() {
        Tensor x = input(DataType.FLOAT64, 1, 1, 2, 2);
        Window2dAttrs window = new Window2dAttrs(2, 2, 1, 1, 1, 1, 1, 1, false);
        Tensor columns = x.unfold2d(window, ScalarValue.float64(-7));
        var actual = execute(List.of(x), List.of(columns, columns.fold2d(x.descriptor().shape(), window)), List.of(doubles(1, 2, 3, 4)));
        assertArrayEquals(doubles(-7,-7,-7,-7,1,2,-7,3,4, -7,-7,-7,1,2,-7,3,4,-7,
                -7,1,2,-7,3,4,-7,-7,-7, 1,2,-7,3,4,-7,-7,-7,-7), actual.get(0));
        assertArrayEquals(doubles(4, 8, 12, 16), actual.get(1));
        Tensor volume = input(DataType.FLOAT64, 1, 1, 2, 2, 2);
        Window3dAttrs cube = new Window3dAttrs(2,2,2,1,1,1,1,1,1,1,1,1,false);
        assertArrayEquals(doubles(8,16,24,32,40,48,56,64), execute(List.of(volume), List.of(volume.unfold3d(cube)
                .fold3d(volume.descriptor().shape(), cube)), List.of(doubles(1,2,3,4,5,6,7,8))).getFirst());
    }

    @Test
    void axisFoldAddsOverlapAndKeepsEmptyContributorPositiveZero() {
        Tensor columns = input(DataType.FLOAT64, 2, 2);
        var result = execute(List.of(columns), List.of(columns.foldAxis(-1, 3, 1), columns.foldAxis(0, 5, 3)), List.of(doubles(1,2,3,4)));
        assertArrayEquals(doubles(1,5,4), result.get(0));
        assertArrayEquals(doubles(1,2,0,3,4), result.get(1));
        assertArrayEquals(doubles(-0.0,-0.0,-0.0), execute(List.of(columns), List.of(columns.foldAxis(0,3,1)),
                List.of(doubles(-0.0,-0.0,-0.0,-0.0))).getFirst());
        Tensor empty = input(DataType.INT64, 0, 2);
        assertEquals(0, execute(List.of(empty), List.of(empty.foldAxis(0,0,1)), List.of(new byte[0])).getFirst().length);
    }

    @Test
    void generalContractionPairsPermutedAxesAndPromotesBeforeMultiplication() {
        Tensor left = input(DataType.FLOAT64, 2, 2, 3), right = input(DataType.FLOAT64, 3, 2, 2);
        Tensor product = contract(left.cast(DataType.FLOAT16), right.cast(DataType.BFLOAT16),
                List.of(-1, 0), List.of(0, -1));
        assertEquals(new TensorDescriptor(DataType.FLOAT32, Shape.of(2,2)), product.descriptor());
        assertArrayEquals(floats(190,250,289,385), execute(List.of(left,right), List.of(product),
                List.of(doubles(1,2,3,4,5,6,7,8,9,10,11,12),
                        doubles(1,2,3,4,5,6,7,8,9,10,11,12))).getFirst());
        Tensor narrow = input(DataType.INT32, 2), wide = input(DataType.INT64, 2);
        assertArrayEquals(longs(8589934588L), execute(List.of(narrow,wide),
                List.of(contract(narrow,wide,List.of(0),List.of(0))),
                List.of(ints(Integer.MAX_VALUE,Integer.MAX_VALUE),longs(2,2))).getFirst());
    }

    @Test
    void generalContractionSupportsScalarsOuterProductsAndEmptyExtents() {
        Tensor scalar = input(DataType.FLOAT64), vector = input(DataType.FLOAT64, 2);
        Tensor emptyLeft = input(DataType.FLOAT64, 2, 0), emptyRight = input(DataType.FLOAT64, 0, 3);
        var results = execute(List.of(scalar,vector,emptyLeft,emptyRight),
                List.of(contract(scalar,vector,List.of(),List.of()),
                        contract(vector,vector,List.of(),List.of()),
                        contract(vector,vector,List.of(0),List.of(0)),
                        contract(emptyLeft,emptyRight,List.of(1),List.of(0))),
                List.of(doubles(3),doubles(2,-4),new byte[0],new byte[0]));
        assertArrayEquals(doubles(6,-12), results.get(0));
        assertArrayEquals(doubles(4,-8,-8,16), results.get(1));
        assertArrayEquals(doubles(20), results.get(2));
        assertArrayEquals(new byte[2 * 3 * 8], results.get(3));
    }

    private static Tensor contract(Tensor left, Tensor right, List<Integer> leftAxes, List<Integer> rightAxes) {
        return new io.github.pho001.synaptik.tensor.TensorProducer(
                new LinearOperation.Contract(leftAxes,rightAxes), List.of(left,right)).output(0);
    }

    @Test
    void vectorAndBroadcastBatchMatmulPreserveValuesAndShapes() {
        Tensor left = input(DataType.FLOAT64, 2), right = input(DataType.FLOAT64, 2);
        Tensor scalar = left.matmul(right);
        assertEquals(new TensorDescriptor(DataType.FLOAT64, Shape.scalar()), scalar.descriptor());
        assertEquals(0.0, readDoubles(execute(List.of(left,right), List.of(scalar),
                List.of(doubles(-0.0,-0.0), doubles(1,1))).getFirst())[0], 0.0);
        Tensor batch = input(DataType.INT64,2,1,2), matrix = input(DataType.INT64,1,2,2);
        Tensor product = batch.matmul(matrix);
        assertEquals(new TensorDescriptor(DataType.INT64, Shape.of(2,1,2)), product.descriptor());
        assertArrayEquals(longs(7,10,15,22), execute(List.of(batch,matrix), List.of(product),
                List.of(longs(1,2,3,4),longs(1,2,3,4))).getFirst());
    }

    @Test
    void vectorMatrixProductsRemoveOnlyVectorAxesAndPromoteBeforeMultiplication() {
        Tensor vector = input(DataType.INT32, 3);
        Tensor left = input(DataType.INT64, 2, 2, 3), right = input(DataType.INT64, 2, 3, 2);
        Tensor matrixVector = left.matmul(vector), vectorMatrix = vector.matmul(right);
        assertEquals(new TensorDescriptor(DataType.INT64, Shape.of(2,2)), matrixVector.descriptor());
        assertEquals(new TensorDescriptor(DataType.INT64, Shape.of(2,2)), vectorMatrix.descriptor());
        var results = execute(List.of(vector,left,right), List.of(matrixVector,vectorMatrix),
                List.of(ints(1,2,3), longs(1,2,3,4,5,6,2,4,6,8,10,12),
                        longs(1,2,3,4,5,6,2,4,6,8,10,12)));
        assertArrayEquals(longs(14,32,28,64), results.get(0));
        assertArrayEquals(longs(22,28,44,56), results.get(1));
        Tensor narrow = input(DataType.INT32, 2), wide = input(DataType.INT64, 2);
        assertArrayEquals(longs(8589934588L), execute(List.of(narrow,wide), List.of(narrow.matmul(wide)),
                List.of(ints(Integer.MAX_VALUE,Integer.MAX_VALUE), longs(2,2))).getFirst());
    }

    @Test
    void matmulBroadcastsUnequalBatchRanksRightAligned() {
        Tensor left = input(DataType.FLOAT64, 2, 1, 2, 3), right = input(DataType.FLOAT64, 3, 3, 2);
        Tensor product = left.matmul(right);
        assertEquals(new TensorDescriptor(DataType.FLOAT64, Shape.of(2,3,2,2)), product.descriptor());
        assertArrayEquals(doubles(4,5,10,11,8,10,20,22,12,15,30,33,
                        8,10,20,22,16,20,40,44,24,30,60,66),
                execute(List.of(left,right), List.of(product),
                        List.of(doubles(1,2,3,4,5,6,2,4,6,8,10,12),
                                doubles(1,0,0,1,1,1,2,0,0,2,2,2,3,0,0,3,3,3))).getFirst());
    }

    @Test
    void sharedMatrixContractsRankThreeAndFourInputsWithPromotedDtypes() {
        for (long[] shape : new long[][]{{2, 2, 3}, {2, 1, 2, 3}}) {
            Tensor left = input(DataType.FLOAT64, shape), right = input(DataType.FLOAT64, 3, 2);
            Tensor product = left.cast(DataType.FLOAT16).matmul(right.cast(DataType.BFLOAT16));
            long[] expectedShape = shape.clone();
            expectedShape[expectedShape.length - 1] = 2;
            assertEquals(new TensorDescriptor(DataType.FLOAT32, Shape.of(expectedShape)), product.descriptor());
            assertArrayEquals(floats(4,5,10,11,16,17,22,23),
                    execute(List.of(left,right), List.of(product),
                            List.of(doubles(1,2,3,4,5,6,7,8,9,10,11,12),
                                    doubles(1,0,0,1,1,1))).getFirst());
        }
        Tensor narrow = input(DataType.INT32, 2, 1, 2), wide = input(DataType.INT64, 2, 1);
        assertArrayEquals(longs(8589934588L,-8589934592L),
                execute(List.of(narrow,wide), List.of(narrow.matmul(wide)),
                        List.of(ints(Integer.MAX_VALUE,Integer.MAX_VALUE,Integer.MIN_VALUE,Integer.MIN_VALUE),
                                longs(2,2))).getFirst());
    }

    @Test
    void sharedMatrixEmptyContractionsRowsAndBatchesRetainTypedZeros() {
        Tensor emptyFeatures = input(DataType.FLOAT64, 2, 2, 0), emptyWeights = input(DataType.FLOAT64, 0, 3);
        Tensor emptyRows = input(DataType.FLOAT64, 2, 1, 0, 3), weights = input(DataType.FLOAT64, 3, 2);
        Tensor emptyBatch = input(DataType.FLOAT64, 0, 2, 3);
        var results = execute(List.of(emptyFeatures,emptyWeights,emptyRows,weights,emptyBatch),
                List.of(emptyFeatures.matmul(emptyWeights),emptyRows.matmul(weights),emptyBatch.matmul(weights)),
                List.of(new byte[0],new byte[0],new byte[0],doubles(1,2,3,4,5,6),new byte[0]));
        assertArrayEquals(new byte[2 * 2 * 3 * 8], results.get(0));
        assertEquals(0, results.get(1).length);
        assertEquals(0, results.get(2).length);
    }

    @Test
    void matmulIntegralProductsAndSumsWrapAtThePromotedWidth() {
        Tensor left32 = input(DataType.INT32, 2, 2), right32 = input(DataType.INT32, 2);
        Tensor left64 = input(DataType.INT64, 2, 2), right64 = input(DataType.INT64, 2);
        var results = execute(List.of(left32,right32,left64,right64),
                List.of(left32.matmul(right32),left64.matmul(right64)),
                List.of(ints(Integer.MAX_VALUE,Integer.MIN_VALUE,-1,1), ints(2,-1),
                        longs(Long.MAX_VALUE,Long.MIN_VALUE,-1,1), longs(2,-1)));
        assertArrayEquals(ints(Integer.MAX_VALUE-1,-3), results.get(0));
        assertArrayEquals(longs(Long.MAX_VALUE-1,-3), results.get(1));
    }

    @Test
    void matmulRetainsEveryFloatingDtypeWithoutPrescribingWorkingPrecision() {
        Tensor left = input(DataType.FLOAT64, 2, 2), right = input(DataType.FLOAT64, 2, 2);
        for (DataType type : DataType.values()) {
            if (!type.isFloating()) continue;
            Tensor product = left.cast(type).matmul(right.cast(type));
            assertEquals(new TensorDescriptor(type, Shape.of(2,2)), product.descriptor());
            assertArrayEquals(doubles(1,4,2,5), execute(List.of(left,right),
                    List.of(product.cast(DataType.FLOAT64)), List.of(doubles(1,2,2,1),doubles(1,2,0,1))).getFirst(), type.name());
        }
        Tensor promoted = left.cast(DataType.FLOAT16).matmul(right.cast(DataType.BFLOAT16));
        assertEquals(new TensorDescriptor(DataType.FLOAT32, Shape.of(2,2)), promoted.descriptor());
        assertArrayEquals(floats(1,4,2,5), execute(List.of(left,right), List.of(promoted),
                List.of(doubles(1,2,2,1),doubles(1,2,0,1))).getFirst());
    }

    @Test
    void emptyMatmulContractionsProduceTypedPositiveZeros() {
        for (DataType type : DataType.values()) {
            if (type.isBoolean()) continue;
            Tensor left = input(type, 2, 0), right = input(type, 0, 3), vector = input(type, 0);
            Tensor matrix = left.matmul(right), scalar = vector.matmul(vector);
            assertEquals(new TensorDescriptor(type, Shape.of(2,3)), matrix.descriptor());
            assertEquals(new TensorDescriptor(type, Shape.scalar()), scalar.descriptor());
            var results = execute(List.of(left,right,vector), List.of(matrix,scalar),
                    List.of(new byte[0],new byte[0],new byte[0]));
            assertArrayEquals(new byte[6 * type.bitWidth() / 8], results.get(0), type.name());
            assertArrayEquals(new byte[type.bitWidth() / 8], results.get(1), type.name());
        }
    }

    @Test
    void matmulBroadcastsSingletonBatchesToZeroExtentsInEitherOperand() {
        Tensor emptyLeft = input(DataType.FLOAT64, 0, 1, 2, 3), right = input(DataType.FLOAT64, 1, 5, 3, 4);
        Tensor left = input(DataType.FLOAT64, 1, 5, 2, 3), emptyRight = input(DataType.FLOAT64, 0, 1, 3, 4);
        Tensor first = emptyLeft.matmul(right), second = left.matmul(emptyRight);
        var descriptor = new TensorDescriptor(DataType.FLOAT64, Shape.of(0,5,2,4));
        assertEquals(descriptor, first.descriptor());
        assertEquals(descriptor, second.descriptor());
        var results = execute(List.of(emptyLeft,right,left,emptyRight), List.of(first,second),
                List.of(new byte[0],new byte[5 * 3 * 4 * 8],new byte[5 * 2 * 3 * 8],new byte[0]));
        assertEquals(0, results.get(0).length);
        assertEquals(0, results.get(1).length);
    }

    @Test
    void binary32CountDivisionRoundsTheExactRationalRatherThanTheDivisor() {
        for (long count : new long[]{16777217, 33554431, (1L << 54) + 1, Long.MAX_VALUE}) {
            for (float value : new float[]{1, -1, Float.MIN_VALUE, Float.MIN_NORMAL, Float.MAX_VALUE, -0.0f, Float.POSITIVE_INFINITY}) {
                MlirContext c = new MlirContext();
                c.line("module {"); c.indent(); c.line("func.func @main() -> tensor<f32> {"); c.indent();
                MlirContext.Value quotient = SpatialWindowLowering.divideByCount(c, c.scalar(ScalarValue.float32(value)), count);
                c.line("return " + quotient.name() + " : tensor<f32>");
                c.dedent(); c.line("}"); c.dedent(); c.line("}");
                TensorDescriptor scalar = new TensorDescriptor(DataType.FLOAT32, Shape.scalar());
                byte[] actual = NativeExecution.execute(new StableHloModule(c.contents(), List.of(), List.of(scalar), List.of(0),
                        List.of(), java.util.OptionalInt.empty(), List.of(), StableHloTarget.PORTABLE), List.of()).getFirst();
                float expected = Float.isFinite(value) ? new java.math.BigDecimal((double) value)
                        .divide(new java.math.BigDecimal(count), new java.math.MathContext(200, java.math.RoundingMode.HALF_EVEN)).floatValue() : value;
                if (Float.floatToRawIntBits(value) == Integer.MIN_VALUE) expected = -0.0f;
                assertArrayEquals(floats(expected), actual, value + " / " + count);
            }
        }
    }

    @Test
    void oneHotKeepsLeadingBatchAxesScalarIndicesAndEmptyDomains() {
        Tensor indices = input(DataType.INT32, 2, 2);
        Tensor scalar = input(DataType.INT64);
        Tensor empty = input(DataType.INT64, 0, 2);
        var results = execute(List.of(indices, scalar, empty),
                List.of(indices.oneHot(3), scalar.oneHot(3), empty.oneHot(3)),
                List.of(ints(0, 2, 1, 0), longs(2), new byte[0]));
        assertArrayEquals(new byte[]{1,0,0, 0,0,1, 0,1,0, 1,0,0}, results.get(0));
        assertArrayEquals(new byte[]{0,0,1}, results.get(1));
        assertEquals(0, results.get(2).length);
    }

    @Test
    void axisGatherInsertsTheWholeIndexShapeAndElementsKeepsCoordinates() {
        Tensor data = input(DataType.INT64, 2, 3), indices = input(DataType.INT64, 2, 2);
        Tensor scalar = input(DataType.INT32), elements = input(DataType.INT32, 2, 2);
        Tensor gathered = data.gather(indices, -1);
        assertEquals(Shape.of(2, 2, 2), gathered.descriptor().shape());
        var result = execute(List.of(data, indices, scalar, elements),
                List.of(gathered, data.gather(scalar, 0), data.gatherElements(elements, 1)),
                List.of(longs(Long.MIN_VALUE, 2, Long.MAX_VALUE, 4, 5, 6), longs(2, 0, 1, 2),
                        ints(1), ints(2, 0, 1, 2)));
        assertArrayEquals(longs(Long.MAX_VALUE, Long.MIN_VALUE, 2, Long.MAX_VALUE, 6, 4, 5, 6), result.get(0));
        assertArrayEquals(longs(4, 5, 6), result.get(1));
        assertArrayEquals(longs(Long.MAX_VALUE, Long.MIN_VALUE, 5, 6), result.get(2));
    }

    @Test
    void narrowerElementIndicesAndAdjointsUseDataStrides() {
        Tensor data = input(DataType.FLOAT32, 3, 3, 3);
        Tensor indices = input(DataType.INT32, 2, 2, 2);
        Tensor updates = input(DataType.FLOAT32, 2, 2, 2);
        Tensor gathered = data.gatherElements(indices, -2);
        Tensor scattered = data.scatterElements(indices, updates, -2);
        var dScatter = scattered.mul(scattered).sum().mul(ScalarValue.float32(0.5f)).backward();
        var result = execute(List.of(data, indices, updates),
                List.of(gathered, scattered, gathered.mul(updates).sum().backward().get(data),
                        dScatter.get(data), dScatter.get(updates)),
                List.of(floats(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
                                19, 20, 21, 22, 23, 24, 25, 26, 27),
                        ints(2, 1, 0, 2, 1, 0, 2, 1), floats(101, 102, 103, 104, 105, 106, 107, 108)));
        assertArrayEquals(floats(7, 5, 1, 8, 13, 11, 16, 14), result.get(0));
        assertArrayEquals(floats(103, 2, 3, 4, 102, 6, 101, 104, 9, 10, 106, 12, 105, 108, 15, 107, 17, 18,
                19, 20, 21, 22, 23, 24, 25, 26, 27), result.get(1));
        assertArrayEquals(floats(103, 0, 0, 0, 102, 0, 101, 104, 0, 0, 106, 0, 105, 108, 0, 107, 0, 0,
                0, 0, 0, 0, 0, 0, 0, 0, 0), result.get(2));
        assertArrayEquals(floats(0, 2, 3, 4, 0, 6, 0, 0, 9, 10, 0, 12, 0, 0, 15, 0, 17, 18,
                19, 20, 21, 22, 23, 24, 25, 26, 27), result.get(3));
        assertArrayEquals(floats(101, 102, 103, 104, 105, 106, 107, 108), result.get(4));
    }

    @Test
    void ndBatchingKeepsTuplesInTheirOwnBatchForGatherAndScatter() {
        Tensor base = input(DataType.INT64, 2, 2, 2, 2), indices = input(DataType.INT64, 2, 2, 2);
        Tensor updates = input(DataType.INT64, 2, 2, 2);
        var result = execute(List.of(base, indices, updates),
                List.of(base.gatherNd(indices, 1),
                        base.scatterNd(indices, updates, ScatterReduction.ADD, 1),
                        base.scatterNd(indices, updates, ScatterReduction.NONE, 1)),
                List.of(longs(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
                        longs(1, 0, 0, 1, 1, 0, 0, 1), longs(20, 21, 22, 23, 24, 25, 26, 27)));
        assertArrayEquals(longs(4, 5, 2, 3, 12, 13, 10, 11), result.get(0));
        assertArrayEquals(longs(0, 1, 24, 26, 24, 26, 6, 7, 8, 9, 36, 38, 36, 38, 14, 15), result.get(1));
        assertArrayEquals(longs(0, 1, 22, 23, 20, 21, 6, 7, 8, 9, 26, 27, 24, 25, 14, 15), result.get(2));
    }

    @Test
    void longCollisionGroupsWrapWithoutNarrowingAndKeepUntouchedBits() {
        Tensor base = input(DataType.INT64, 4), indices = input(DataType.INT32, 7), updates = input(DataType.INT64, 7);
        var reductions = List.of(ScatterReduction.ADD, ScatterReduction.MUL, ScatterReduction.MIN, ScatterReduction.MAX);
        var result = execute(List.of(base, indices, updates),
                reductions.stream().map(r -> base.scatterElements(indices, updates, 0, r)).toList(),
                List.of(longs(Long.MAX_VALUE, 3, Long.MIN_VALUE, 0x123456789abcdef0L),
                        ints(1, 0, 1, 2, 0, 1, 0), longs(2, 1, -4, -1, 2, 5, 3)));
        assertArrayEquals(longs(Long.MIN_VALUE + 5, 6, Long.MAX_VALUE, 0x123456789abcdef0L), result.get(0));
        assertArrayEquals(longs(-6, -120, Long.MIN_VALUE, 0x123456789abcdef0L), result.get(1));
        assertArrayEquals(longs(1, -4, Long.MIN_VALUE, 0x123456789abcdef0L), result.get(2));
        assertArrayEquals(longs(Long.MAX_VALUE, 5, -1, 0x123456789abcdef0L), result.get(3));
    }

    @Test
    void axisScatterAddsEveryIndexBlockAndFloatingReductionsPreserveExceptionalValues() {
        Tensor base = input(DataType.FLOAT32, 2, 3), indices = input(DataType.INT64, 2, 2);
        Tensor updates = input(DataType.FLOAT32, 2, 2, 2);
        assertArrayEquals(floats(9, 2, 5, 24, 5, 13),
                execute(List.of(base, indices, updates), List.of(base.scatterAdd(indices, updates, 1)),
                        List.of(floats(1, 2, 3, 4, 5, 6), longs(0, 2, 0, 0), floats(1, 2, 3, 4, 5, 7, 6, 9))).getFirst());
        Tensor exceptional = input(DataType.FLOAT32, 4), elementIndices = input(DataType.INT32, 2);
        Tensor elementUpdates = input(DataType.FLOAT32, 2);
        var result = execute(List.of(exceptional, elementIndices, elementUpdates),
                List.of(exceptional.scatterElements(elementIndices, elementUpdates, 0, ScatterReduction.MIN),
                        exceptional.scatterElements(elementIndices, elementUpdates, 0, ScatterReduction.MAX)),
                List.of(floats(Float.NaN, -0.0f, 2, -0.0f), ints(0, 2), floats(1, Float.NaN)));
        for (byte[] bytes : result) {
            var buffer = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder());
            assertTrue(Float.isNaN(buffer.getFloat()));
            assertEquals(Float.floatToRawIntBits(-0.0f), buffer.getInt());
            assertTrue(Float.isNaN(buffer.getFloat()));
            assertEquals(Float.floatToRawIntBits(-0.0f), buffer.getInt());
        }
    }

    @Test
    void lowFloatScatterAccumulatesBeforeNarrowingAndDoesNotRewriteUntouchedPayloads() {
        Tensor base = input(DataType.FLOAT16, 3), indices = input(DataType.INT32, 2), updates = input(DataType.FLOAT16, 2);
        byte[] baseBytes = ByteBuffer.allocate(6).order(ByteOrder.nativeOrder())
                .putShort((short) 0x6800).putShort((short) 0x8000).putShort((short) 0x7e35).array();
        byte[] updateBytes = ByteBuffer.allocate(4).order(ByteOrder.nativeOrder())
                .putShort((short) 0x3c00).putShort((short) 0x3c00).array();
        byte[] expected = ByteBuffer.allocate(6).order(ByteOrder.nativeOrder())
                .putShort((short) 0x6801).putShort((short) 0x8000).putShort((short) 0x7e35).array();
        assertArrayEquals(expected, execute(List.of(base, indices, updates),
                List.of(base.scatterElements(indices, updates, 0, ScatterReduction.ADD)),
                List.of(baseBytes, ints(0, 0), updateBytes)).getFirst());
    }

    @Test
    void signedStridedSlicesUpdatesSelectAndTilesPreserveLogicalOrder() {
        Tensor base = input(DataType.INT64, 3, 4), updates = input(DataType.INT64, 2, 2);
        Tensor sliced = base.sliceByLength(new long[]{3, 2}, new long[]{2, 2}, new int[]{1, 0}, new long[]{-2, -1});
        var result = execute(List.of(base, updates),
                List.of(sliced, base.sliceUpdate(updates, new long[]{3, 2}, new int[]{1, 0}, new long[]{-2, -1}),
                        base.select(-1, -1), sliced.tile(2, 2),
                        base.sliceUpdate(updates, new long[]{3, 2}, new int[]{1, 0}, new long[]{-1, -1})),
                List.of(longs(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), longs(20, 21, 22, 23)));
        assertArrayEquals(longs(11, 9, 7, 5), result.get(0));
        assertArrayEquals(longs(0, 1, 2, 3, 4, 23, 6, 22, 8, 21, 10, 20), result.get(1));
        assertArrayEquals(longs(3, 7, 11), result.get(2));
        assertArrayEquals(longs(11, 9, 11, 9, 7, 5, 7, 5, 11, 9, 11, 9, 7, 5, 7, 5), result.get(3));
        assertArrayEquals(longs(0, 1, 2, 3, 4, 5, 23, 22, 8, 9, 21, 20), result.get(4));
    }

    @Test
    void emptyMovementAndBatchedEmptySuffixUniquenessRetainTheirChecks() {
        Tensor empty = input(DataType.INT64, 0, 3), index = input(DataType.INT64, 1);
        Tensor emptyUpdate = input(DataType.INT64, 0, 2);
        var result = execute(List.of(empty, index, emptyUpdate),
                List.of(empty.gather(index, 1), empty.sliceByLength(new long[]{2}, new long[]{2}, new int[]{1}, new long[]{-1}),
                        empty.sliceUpdate(emptyUpdate, new long[]{2}, new int[]{1}, new long[]{-1}), empty.tile(2, 3)),
                List.of(new byte[0], longs(2), new byte[0]));
        for (byte[] bytes : result) assertEquals(0, bytes.length);
        assertThrows(RuntimeException.class, () -> execute(List.of(empty, index), List.of(empty.gather(index, 1)),
                List.of(new byte[0], longs(Long.MAX_VALUE))));
        Tensor base = input(DataType.FLOAT32, 2, 3, 0), tuples = input(DataType.INT64, 2, 2, 1);
        Tensor updates = input(DataType.FLOAT32, 2, 2, 0);
        assertEquals(0, execute(List.of(base, tuples, updates),
                List.of(base.scatterNd(tuples, updates, ScatterReduction.NONE, 1)),
                List.of(new byte[0], longs(1, 2, 1, 2), new byte[0])).getFirst().length);
        assertThrows(RuntimeException.class, () -> execute(List.of(base, tuples, updates),
                List.of(base.scatterNd(tuples, updates, ScatterReduction.NONE, 1)),
                List.of(new byte[0], longs(1, 1, 1, 2), new byte[0])));
    }

    @Test
    void ndDuplicateReductionsIncludeTheBaseExactlyOnceWithinEachBatch() {
        Tensor base = input(DataType.INT64, 2, 2), indices = input(DataType.INT64, 2, 3, 1);
        Tensor updates = input(DataType.INT64, 2, 3);
        var reductions = List.of(ScatterReduction.ADD, ScatterReduction.MUL, ScatterReduction.MIN, ScatterReduction.MAX);
        var result = execute(List.of(base, indices, updates),
                reductions.stream().map(r -> base.scatterNd(indices, updates, r, 1)).toList(),
                List.of(longs(2, 4, 6, 8), longs(1, 1, 0, 0, 0, 1), longs(3, -2, 5, 2, -3, 4)));
        assertArrayEquals(longs(7, 5, 5, 12), result.get(0));
        assertArrayEquals(longs(10, -24, -36, 32), result.get(1));
        assertArrayEquals(longs(2, -2, -3, 4), result.get(2));
        assertArrayEquals(longs(5, 4, 6, 8), result.get(3));
    }

    @Test
    void floatingScatterExtremaOrderStoredSubnormalsAndSignedZerosWithoutRewritingUntouchedNaNs() {
        for (DataType type : DataType.values()) {
            if (!type.isFloating()) continue;
            int width = switch (type) {
                case FLOAT64 -> 8;
                case FLOAT32 -> 4;
                case FLOAT16, BFLOAT16 -> 2;
                default -> 1;
            };
            long sign = 1L << (width * 8 - 1);
            long lastOrdered = switch (type) {
                case FLOAT64 -> 0x7ff0000000000000L;
                case FLOAT32 -> 0x7f800000L;
                case FLOAT16 -> 0x7c00L;
                case BFLOAT16 -> 0x7f80L;
                case FLOAT8_E4M3 -> 0x7eL;
                case FLOAT8_E5M2 -> 0x7cL;
                default -> throw new AssertionError(type);
            };
            long nan = lastOrdered + 1;
            Tensor base = input(type, 6), indices = input(DataType.INT32, 5), updates = input(type, 5);
            var result = execute(List.of(base, indices, updates),
                    List.of(base.scatterElements(indices, updates, 0, ScatterReduction.MIN),
                            base.scatterElements(indices, updates, 0, ScatterReduction.MAX)),
                    List.of(rawBits(width, sign, 0, 1, sign | 1, nan, nan), ints(0, 1, 2, 3, 4),
                            rawBits(width, 0, sign, 0, sign, 0)));
            long[][] expected = {{sign, sign, 0, sign | 1}, {0, 0, 1, sign}};
            for (int reduction = 0; reduction < 2; reduction++) {
                ByteBuffer actual = ByteBuffer.wrap(result.get(reduction)).order(ByteOrder.nativeOrder());
                byte[] prefix = new byte[width * 4], untouched = new byte[width];
                actual.get(prefix);
                assertArrayEquals(rawBits(width, expected[reduction]), prefix, type.name());
                long representedNaN = switch (width) {
                    case 8 -> actual.getLong();
                    case 4 -> Integer.toUnsignedLong(actual.getInt());
                    case 2 -> Short.toUnsignedLong(actual.getShort());
                    default -> Byte.toUnsignedLong(actual.get());
                };
                assertTrue((representedNaN & (sign - 1)) > lastOrdered, type.name());
                actual.get(untouched);
                assertArrayEquals(rawBits(width, nan), untouched, type.name());
            }
        }
    }

    @Test
    void floatingMovementAndReplacementCopyOpaqueRepresentations() {
        for (DataType type : DataType.values()) {
            if (!type.isFloating()) continue;
            int width = switch (type) {
                case FLOAT64 -> 8;
                case FLOAT32 -> 4;
                case FLOAT16, BFLOAT16 -> 2;
                default -> 1;
            };
            long sign = 1L << (width * 8 - 1);
            long nan = switch (type) {
                case FLOAT64 -> 0x7ff0000000000001L;
                case FLOAT32 -> 0x7f800001L;
                case FLOAT16 -> 0x7c01L;
                case BFLOAT16 -> 0x7f81L;
                case FLOAT8_E4M3 -> 0x7fL;
                case FLOAT8_E5M2 -> 0x7dL;
                default -> throw new AssertionError(type);
            };
            Tensor base = input(type, 4), indices = input(DataType.INT64, 4);
            Tensor ndIndices = input(DataType.INT64, 4, 1), replacementIndices = input(DataType.INT32, 2);
            Tensor ndReplacementIndices = input(DataType.INT32, 2, 1), updates = input(type, 2);
            var result = execute(List.of(base, indices, ndIndices, replacementIndices, ndReplacementIndices, updates),
                    List.of(base.gather(indices, 0), base.gatherElements(indices, 0), base.gatherNd(ndIndices),
                            base.scatterElements(replacementIndices, updates, 0), base.scatterNd(ndReplacementIndices, updates),
                            base.sliceByLength(new long[]{3}, new long[]{2}, new int[]{0}, new long[]{-2}),
                            base.select(0, 0), base.tile(2),
                            base.sliceUpdate(updates, new long[]{3}, new int[]{0}, new long[]{-2}),
                            base.sliceUpdate(updates, new long[]{3}, new int[]{0}, new long[]{-1})),
                    List.of(rawBits(width, nan, sign | nan, sign, 1), longs(3, 0, 1, 2), longs(3, 0, 1, 2),
                            ints(0, 2), ints(0, 2), rawBits(width, sign | nan, nan)));
            for (int output = 0; output < 3; output++)
                assertArrayEquals(rawBits(width, 1, nan, sign | nan, sign), result.get(output), type.name());
            for (int output = 3; output < 5; output++)
                assertArrayEquals(rawBits(width, sign | nan, sign | nan, nan, 1), result.get(output), type.name());
            assertArrayEquals(rawBits(width, 1, sign | nan), result.get(5), type.name());
            assertArrayEquals(rawBits(width, nan), result.get(6), type.name());
            assertArrayEquals(rawBits(width, nan, sign | nan, sign, 1, nan, sign | nan, sign, 1), result.get(7), type.name());
            assertArrayEquals(rawBits(width, nan, nan, sign, sign | nan), result.get(8), type.name());
            assertArrayEquals(rawBits(width, nan, sign | nan, nan, sign | nan), result.get(9), type.name());
        }
    }

    @Test
    void packedFloatSlicesKeepBitsWhenPublishedButStayFloatForArithmetic() {
        Tensor x = input(DataType.FLOAT32, 2, 6);
        Tensor raw = x.sliceAxis(1, 0, 2);
        Tensor doubled = x.sliceAxis(1, 2, 4).mul(Tensor.scalar(ScalarValue.float32(2)));
        var graph = GraphCapture.capture(CaptureRequest.forward(List.of(raw, doubled)).withInputs(List.of(x)));
        var module = StableHloLowering.lower(graph);
        assertTrue(module.text().lines().anyMatch(line -> line.contains("\"stablehlo.slice\"")
                && line.contains("(tensor<2x6xi32>) -> (tensor<2x2xi32>)")));
        assertTrue(module.text().lines().anyMatch(line -> line.contains("\"stablehlo.slice\"")
                && line.contains("(tensor<2x6xf32>) -> (tensor<2x2xf32>)")));
        long nan = 0x7f800123L, negNan = 0xff800321L, negZero = 0x80000000L;
        var data = rawBits(4, nan, negZero, 0x3f800000L, 0xc0000000L, 0, 0,
                1, negNan, 0x40400000L, 0xc0800000L, 0, 0);
        var results = NativeExecution.execute(module, List.of(data));
        assertArrayEquals(rawBits(4, nan, negZero, 1, negNan), results.get(module.forwardResults().getFirst()));
        assertArrayEquals(rawBits(4, 0x40000000L, 0xc0800000L, 0x40c00000L, 0xc1000000L),
                results.get(module.forwardResults().getLast()));
    }

    private static byte[] rawBits(int width, long... values) {
        ByteBuffer bytes = ByteBuffer.allocate(width * values.length).order(ByteOrder.nativeOrder());
        for (long value : values) {
            switch (width) {
                case 8 -> bytes.putLong(value);
                case 4 -> bytes.putInt((int) value);
                case 2 -> bytes.putShort((short) value);
                case 1 -> bytes.put((byte) value);
                default -> throw new AssertionError(width);
            }
        }
        return bytes.array();
    }

    private static Tensor input(DataType type, long... dims) { return Tensor.input(type, Shape.of(dims)); }
    private static List<byte[]> execute(List<Tensor> inputs, List<Tensor> outputs, List<byte[]> arguments) {
        return NativeExecution.execute(StableHloLowering.lower(GraphCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs))), arguments);
    }
    private static byte[] doubles(double... values) {
        ByteBuffer bytes = ByteBuffer.allocate(values.length * 8).order(ByteOrder.nativeOrder());
        for (double value : values) bytes.putDouble(value);
        return bytes.array();
    }
    private static byte[] floats(float... values) {
        ByteBuffer bytes = ByteBuffer.allocate(values.length * 4).order(ByteOrder.nativeOrder());
        for (float value : values) bytes.putFloat(value);
        return bytes.array();
    }
    private static byte[] longs(long... values) {
        ByteBuffer bytes = ByteBuffer.allocate(values.length * 8).order(ByteOrder.nativeOrder());
        for (long value : values) bytes.putLong(value);
        return bytes.array();
    }
    private static byte[] ints(int... values) {
        ByteBuffer bytes = ByteBuffer.allocate(values.length * 4).order(ByteOrder.nativeOrder());
        for (int value : values) bytes.putInt(value);
        return bytes.array();
    }
    private static double[] readDoubles(byte[] bytes) {
        ByteBuffer buffer = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder());
        double[] result = new double[bytes.length / 8];
        for (int i = 0; i < result.length; i++) result[i] = buffer.getDouble();
        return result;
    }
}
