package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation;
import io.github.pho001.synaptik.tensor.ops.QuantizationOps;
import io.github.pho001.synaptik.tensor.ops.QuantizedConvolutionOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.xla.XlaBackend;
import org.junit.jupiter.api.Test;

import java.lang.foreign.MemorySegment;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class QuantizationExecutionTest {
    @Test
    void roundsBeforeAddingOddZeroPointAndClampsBeforeConversion() {
        Shape shape = Shape.of(8);
        Tensor input = Tensor.input(DataType.FLOAT32, shape);
        Tensor output = QuantizationOps.quantizeLinear(input, scalar(2), narrow(integer(32767), NarrowInteger.UINT16),
                NarrowInteger.UINT16, 1, 0, null);
        assertEquals(new TensorDescriptor(NarrowInteger.UINT16, shape), output.descriptor());
        try (var runtime = XlaBackend.open()) {
            HostValue result = Execution.on(runtime).compute(output, Map.of(input, HostValue.floats(shape,
                    Float.NEGATIVE_INFINITY, -3, -1, 1, 3, 5, 65536, Float.POSITIVE_INFINITY)));
            assertArrayEquals(new int[]{0, 32765, 32767, 32767, 32769, 32769, 65535, 65535}, result.toIntArray());
        }
    }

    @Test
    void allPortableFormatsUseTheirLogicalBounds() {
        Shape shape = Shape.of(3);
        Tensor input = Tensor.input(DataType.FLOAT32, shape);
        var formats = List.of(NarrowInteger.INT2, NarrowInteger.UINT2, NarrowInteger.INT4, NarrowInteger.UINT4,
                NarrowInteger.INT8, NarrowInteger.UINT8, NarrowInteger.INT16, NarrowInteger.UINT16);
        var outputs = formats.stream().map(format -> QuantizationOps.quantizeLinear(input, scalar(1),
                null, format, 0, 0, null)).toList();
        int[][] expected = {{-2, 1, 1}, {0, 2, 3}, {-8, 2, 7}, {0, 2, 15},
                {-128, 2, 127}, {0, 2, 255}, {-32768, 2, 32767}, {0, 2, 65535}};
        try (var runtime = XlaBackend.open()) {
            var results = Execution.on(runtime).compute(outputs, Map.of(input, HostValue.floats(shape, -1e30f, 2.5f, 1e30f)));
            for (int i = 0; i < formats.size(); i++) {
                assertEquals(Optional.of(formats.get(i)), outputs.get(i).descriptor().narrowInteger());
                assertArrayEquals(expected[i], results.get(i).toIntArray(), formats.get(i).name());
            }
        }
    }

    @Test
    void perAxisAndBlockedLayoutsHandleNegativeAxesTailsAndEmptyExtents() {
        Shape shape = Shape.of(2, 5), parameterShape = Shape.of(2, 3);
        Tensor input = Tensor.input(DataType.FLOAT32, shape);
        Tensor scale = Tensor.input(DataType.FLOAT32, parameterShape);
        Tensor zero = Tensor.input(DataType.INT32, parameterShape);
        Tensor zeroPoint = narrow(zero, NarrowInteger.INT4);
        Tensor blocked = QuantizationOps.quantizeLinear(input, scale, zeroPoint, NarrowInteger.INT4, -1, 2, null);
        Tensor dequantized = QuantizationOps.dequantizeLinear(blocked, scale, zeroPoint, -1, 2, null);

        Shape perAxisShape = Shape.of(2, 2, 3);
        Tensor perAxisScale = Tensor.input(DataType.FLOAT32, Shape.of(2));
        Tensor perAxis = QuantizationOps.quantizeLinear(Tensor.full(perAxisShape, ScalarValue.float32(6)), perAxisScale,
                null, NarrowInteger.UINT4, -2, 0, null);
        Shape emptyShape = Shape.of(2, 0);
        Tensor empty = Tensor.full(emptyShape, ScalarValue.float32(0));
        Tensor emptyBlocked = QuantizationOps.quantizeLinear(empty, empty, null, NarrowInteger.INT2, -1, 4, null);
        try (var runtime = XlaBackend.open()) {
            var results = Execution.on(runtime).compute(List.of(blocked, dequantized, perAxis, emptyBlocked), Map.of(
                    input, HostValue.floats(shape, 1, 3, 6, 10, 20, -4, -2, 1, 3, 22),
                    scale, HostValue.floats(parameterShape, 2, 4, 8, 1, 2, 4),
                    zero, HostValue.ints(parameterShape, 1, 2, 3, 4, 5, 6),
                    perAxisScale, HostValue.floats(Shape.of(2), 2, 4)));
            assertArrayEquals(new int[]{1, 3, 4, 4, 5, 0, 2, 5, 7, 7}, results.get(0).toIntArray());
            assertArrayEquals(new float[]{0, 4, 8, 8, 16, -4, -2, 0, 4, 4}, results.get(1).toFloatArray());
            assertArrayEquals(new int[]{3, 3, 3, 2, 2, 2, 3, 3, 3, 2, 2, 2}, results.get(2).toIntArray());
            assertEquals(new TensorDescriptor(NarrowInteger.INT2, emptyShape), emptyBlocked.descriptor());
            assertArrayEquals(new int[0], results.get(3).toIntArray());
        }
    }

    @Test
    void divisionPrecisionAndDequantizationOutputDtypeAreExplicit() {
        Shape shape = Shape.of(4);
        Tensor x = Tensor.input(DataType.FLOAT32, shape);
        Tensor integers = Tensor.input(DataType.INT32, shape);
        Tensor half = Tensor.scalar(ScalarValue.float16(1));
        Tensor intScale = integer(2_000_000_000);
        Tensor defaultHalf = QuantizationOps.quantizeLinear(x, half, null, NarrowInteger.INT8, 0, 0, null);
        Tensor floatPrecision = QuantizationOps.quantizeLinear(x, half, null, NarrowInteger.INT8, 0, 0, DataType.FLOAT32);
        Tensor integerScale = QuantizationOps.quantizeLinear(integers, intScale, null, NarrowInteger.INT8, 0, 0, null);
        Tensor narrowed = QuantizationOps.dequantizeLinear(integer(65536), Tensor.scalar(ScalarValue.float16(1f / 1024)),
                null, 0, 0, null);
        assertEquals(DataType.FLOAT16, narrowed.descriptor().dataType());
        try (var runtime = XlaBackend.open()) {
            var results = Execution.on(runtime).compute(List.of(defaultHalf, floatPrecision, integerScale, narrowed.cast(DataType.FLOAT32)), Map.of(
                    x, HostValue.floats(shape, .5001f, .4999f, 1.5001f, 1.4999f),
                    integers, HostValue.ints(shape, 1_000_000_001, 999_999_999, -1_000_000_001, -999_999_999)));
            assertArrayEquals(new int[]{0, 0, 2, 2}, results.get(0).toIntArray());
            assertArrayEquals(new int[]{1, 0, 2, 1}, results.get(1).toIntArray());
            assertArrayEquals(new int[]{1, 0, -1, 0}, results.get(2).toIntArray());
            assertArrayEquals(new float[]{64}, results.get(3).toFloatArray());
        }
    }

    @Test void blockedIntegerQuantizationAcceptsLogicalExponentScalesAndShortTail() {
        var shape = Shape.of(5);
        var input = Tensor.input(DataType.FLOAT32, shape);
        var scales = Tensor.input(new TensorDescriptor(EncodedDataType.FLOAT8E8M0, Shape.of(3)));
        var zeros = narrow(Tensor.full(Shape.of(3), ScalarValue.int32(3)), NarrowInteger.UINT4);
        var quantized = QuantizationOps.quantizeLinear(input, scales, zeros, NarrowInteger.UINT4, 0, 2, null);
        var dequantized = QuantizationOps.dequantizeLinear(quantized, scales, zeros, 0, 2, null);
        var scalarScale = scales.select(0, 1);
        var unitZero = narrow(Tensor.full(Shape.of(1), ScalarValue.int32(3)), NarrowInteger.UINT4);
        var scalarCodes = QuantizationOps.quantizeLinear(input, scalarScale, unitZero, NarrowInteger.UINT4, 0, 0, null);
        assertEquals(new TensorDescriptor(DataType.FLOAT32, shape), dequantized.descriptor());
        for (var backend : List.of("xla", "iree"))
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
                var results = Execution.on(runtime).compute(List.of(quantized, dequantized, scalarCodes), Map.of(
                        input, HostValue.floats(shape, -.25f, 1.5f, 2.5f, 3.5f, 30),
                        scales, HostValue.copyOf(scales.descriptor(), MemorySegment.ofArray(new int[]{126, 127, 128}))));
                assertArrayEquals(new int[]{3, 6, 5, 7, 15}, results.get(0).toIntArray(), backend);
                assertArrayEquals(new float[]{0, 1.5f, 2, 4, 24}, results.get(1).toFloatArray(), 0f, backend);
                assertArrayEquals(new int[]{3, 5, 5, 7, 15}, results.get(2).toIntArray(), backend);
            }
    }

    @Test void perTensorAndPerAxisQuantizationAcceptRuntimeRankedParameters() {
        var shape = Shape.of(2, 3);
        var x = Tensor.input(DataType.FLOAT32, shape);
        var lanes = Shape.ofDimensions(new DynamicDimension("lanes"));
        var scales = Tensor.input(DataType.FLOAT32, lanes);
        var offsets = Tensor.input(DataType.INT32, Shape.ofDimensions(new DynamicDimension("offsets")));
        var scaleLayout = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("scaleRank")));
        var zeroLayout = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("zeroRank")));
        var scale = RuntimeShapeOps.reshape(scales, scaleLayout, true);
        var zero = narrow(RuntimeShapeOps.reshape(offsets, zeroLayout, true), NarrowInteger.INT8);
        var q = QuantizationOps.quantizeLinear(x, scale, zero, NarrowInteger.INT8, -2, 0, null);
        var dq = QuantizationOps.dequantizeLinear(q, scale, zero, -2, 0, null);
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(q, dq))
                .withInputs(List.of(x, scales, offsets, scaleLayout, zeroLayout)), schema, Map.of(), Map.of());
        var model = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()), StateSnapshot.of(schema, Map.of()));

        var input = HostValue.floats(shape, .5f, 1.5f, 4, 2, 6, 9);
        var perAxis = HostValue.floats(Shape.of(2), .5f, 2);
        var bias = HostValue.ints(Shape.of(2), 1, 3);
        var vector = HostValue.longs(Shape.of(1), 2);
        var singleton = HostValue.longs(Shape.of(1), 1);
        var scalar = HostValue.longs(Shape.of(0));
        var matrix = HostValue.longs(Shape.of(2), 1, 2);
        for (var backend : List.of("xla", "iree"))
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var axis = session.run(List.of(input, perAxis, bias, vector, vector));
                assertArrayEquals(new int[]{2, 4, 9, 4, 6, 7}, axis.getFirst().toIntArray(), backend);
                assertArrayEquals(new float[]{.5f, 1.5f, 4, 2, 6, 8}, axis.getLast().toFloatArray(), 0f, backend);
                var tensor = session.run(List.of(input, HostValue.floats(Shape.of(1), 2),
                        HostValue.ints(Shape.of(1), 1), scalar, singleton));
                assertArrayEquals(new int[]{1, 2, 3, 2, 4, 5}, tensor.getFirst().toIntArray(), backend);
                assertArrayEquals(new float[]{0, 2, 4, 2, 6, 8}, tensor.getLast().toFloatArray(), 0f, backend);
                assertThrows(IllegalArgumentException.class,
                        () -> session.run(List.of(input, perAxis, bias, matrix, matrix)), backend);
                assertThrows(IllegalArgumentException.class,
                        () -> session.run(List.of(input, perAxis, bias, vector, matrix)), backend);
            }
    }

    @Test void blockedQuantizationUsesActualRankAndChecksEachBlockExtent() {
        var x = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("values")));
        var xLayout = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("rank")));
        var scales = Tensor.input(DataType.FLOAT32, Shape.of(4));
        var scaleLayout = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("scaleRank")));
        var input = RuntimeShapeOps.reshape(x, xLayout, true);
        var scale = RuntimeShapeOps.reshape(scales, scaleLayout, true);
        var zero = narrow(RuntimeShapeOps.reshape(Tensor.full(Shape.of(4), ScalarValue.int32(3)),
                scaleLayout, true), NarrowInteger.INT8);
        var q = QuantizationOps.quantizeLinear(input, scale, zero, NarrowInteger.INT8, -1, 2, null);
        var dq = QuantizationOps.dequantizeLinear(q, scale, zero, -1, 2, null);
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(q, dq))
                .withInputs(List.of(x, xLayout, scales, scaleLayout)), schema, Map.of(), Map.of());
        var model = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()), StateSnapshot.of(schema, Map.of()));

        var weights = HostValue.floats(Shape.of(4), .5f, 2, 1, 4);
        var values = HostValue.floats(Shape.of(6), 1, 2, 4, 3, 5, 10);
        var matrix = HostValue.longs(Shape.of(2), 2, 3);
        for (var backend : List.of("xla", "iree"))
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var rows = session.run(List.of(values, matrix, weights, HostValue.longs(Shape.of(2), 2, 2)));
                assertEquals(Shape.of(2, 3), rows.getFirst().descriptor().shape(), backend);
                assertArrayEquals(new int[]{5, 7, 5, 6, 8, 5}, rows.getFirst().toIntArray(), backend);
                assertArrayEquals(new float[]{1, 2, 4, 3, 5, 8}, rows.getLast().toFloatArray(), 0f, backend);
                var vector = session.run(List.of(HostValue.floats(Shape.of(7), 1, 2, 4, 3, 5, 10, 11),
                        HostValue.longs(Shape.of(1), 7), weights, HostValue.longs(Shape.of(1), 4)));
                assertEquals(Shape.of(7), vector.getFirst().descriptor().shape(), backend);
                assertArrayEquals(new int[]{5, 7, 5, 5, 8, 13, 6}, vector.getFirst().toIntArray(), backend);
                assertArrayEquals(new float[]{1, 2, 4, 4, 5, 10, 12}, vector.getLast().toFloatArray(), 0f, backend);
                assertThrows(IllegalArgumentException.class,
                        () -> session.run(List.of(values, matrix, weights, HostValue.longs(Shape.of(2), 1, 4))), backend);
            }
    }

    @Test void integerConvolutionDerivesOperandRankFromGeometry() {
        var values = Tensor.input(DataType.INT32, Shape.of(3));
        var filter = Tensor.input(DataType.INT32, Shape.of(2));
        var offset = Tensor.input(DataType.INT32, Shape.of(1));
        var dataLayout = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("dataRank")));
        var filterLayout = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("filterRank")));
        var biasLayout = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("biasRank")));
        var data = narrow(RuntimeShapeOps.reshape(values, dataLayout, true), NarrowInteger.UINT8);
        var weights = narrow(RuntimeShapeOps.reshape(filter, filterLayout, true), NarrowInteger.INT8);
        var bias = RuntimeShapeOps.reshape(offset, biasLayout, true);
        var dataZero = narrow(integer(2), NarrowInteger.UINT8);
        var filterZero = narrow(integer(1), NarrowInteger.INT8);
        var axes = List.of(new SpatialOperation.ConvolutionAxis(1, 1, 0, 0, 0));
        var geometry = new SpatialOperation.Convolution(axes, SpatialOperation.PoolPadding.EXPLICIT, 1, false);
        var withBias = new SpatialOperation.Convolution(axes, geometry.padding(), geometry.groups(), true);
        var sum = QuantizedConvolutionOps.convolutionInteger(data, weights, dataZero, filterZero, geometry);
        var output = QuantizedConvolutionOps.qLinearConvolution(data, scalar(.5f), dataZero, weights, scalar(2),
                filterZero, scalar(1), dataZero, bias, withBias);
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(sum, output))
                .withInputs(List.of(values, filter, offset, dataLayout, filterLayout, biasLayout)), schema, Map.of(), Map.of());
        var model = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()), StateSnapshot.of(schema, Map.of()));
        var x = HostValue.ints(Shape.of(3), 2, 4, 6);
        var w = HostValue.ints(Shape.of(2), 1, 3);
        var b = HostValue.ints(Shape.of(1), -1);
        var xShape = HostValue.longs(Shape.of(3), 1, 1, 3);
        var wShape = HostValue.longs(Shape.of(3), 1, 1, 2);
        var bShape = HostValue.longs(Shape.of(1), 1);
        for (var backend : List.of("xla", "iree"))
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var result = session.run(List.of(x, w, b, xShape, wShape, bShape));
                assertEquals(Shape.of(1, 1, 2), result.getFirst().descriptor().shape(), backend);
                assertArrayEquals(new int[]{4, 8}, result.getFirst().toIntArray(), backend);
                assertArrayEquals(new int[]{5, 9}, result.getLast().toIntArray(), backend);
                assertThrows(IllegalArgumentException.class,
                        () -> session.run(List.of(x, w, b, xShape, HostValue.longs(Shape.of(2), 1, 2), bShape)), backend);
            }
    }

    @Test void convolutionQuantizationAcceptsRuntimeScalarAndChannelParameters() {
        var x = Tensor.input(DataType.INT32, Shape.of(1, 1, 3));
        var rawWeights = Tensor.input(DataType.INT32, Shape.of(2, 1, 2));
        var weights = narrow(rawWeights, NarrowInteger.INT8);
        var scales = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("scales")));
        var offsets = Tensor.input(DataType.INT32, Shape.ofDimensions(new DynamicDimension("offsets")));
        var scaleLayout = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("scaleRank")));
        var offsetLayout = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("offsetRank")));
        var scalarLayout = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("scalarRank")));
        var scale = RuntimeShapeOps.reshape(scales, scaleLayout, true);
        var zero = narrow(RuntimeShapeOps.reshape(offsets, offsetLayout, true), NarrowInteger.INT8);
        var dataZero = narrow(RuntimeShapeOps.reshape(integer(2), scalarLayout, true), NarrowInteger.UINT8);
        var geometry = new SpatialOperation.Convolution(List.of(new SpatialOperation.ConvolutionAxis(1, 1, 0, 0, 0)),
                SpatialOperation.PoolPadding.EXPLICIT, 1, false);
        var result = QuantizedConvolutionOps.qLinearConvolution(narrow(x, NarrowInteger.UINT8),
                RuntimeShapeOps.reshape(scalar(.5f), scalarLayout, true), dataZero, weights, scale, zero,
                RuntimeShapeOps.reshape(scalar(1), scalarLayout, true), dataZero, null, geometry);
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(result))
                .withInputs(List.of(x, rawWeights, scales, offsets, scaleLayout, offsetLayout, scalarLayout)), schema, Map.of(), Map.of());
        var model = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()), StateSnapshot.of(schema, Map.of()));
        var input = HostValue.ints(Shape.of(1, 1, 3), 2, 4, 6);
        var filter = HostValue.ints(Shape.of(2, 1, 2), 1, 3, 3, 2);
        var channelScales = HostValue.floats(Shape.of(2), 2, 4);
        var channelOffsets = HostValue.ints(Shape.of(2), 1, 2);
        var channels = HostValue.longs(Shape.of(1), 2);
        var scalar = HostValue.longs(Shape.of(0));
        for (var backend : List.of("xla", "iree"))
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                assertArrayEquals(new int[]{6, 10, 2, 6},
                        session.run(List.of(input, filter, channelScales, channelOffsets, channels, channels, scalar))
                                .getFirst().toIntArray(), backend);
                assertArrayEquals(new int[]{6, 10, 4, 10}, session.run(List.of(input, filter,
                        HostValue.floats(Shape.of(1), 2), HostValue.ints(Shape.of(1), 1), scalar, scalar, scalar))
                                .getFirst().toIntArray(), backend);
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(input, filter, channelScales,
                        channelOffsets, HostValue.longs(Shape.of(2), 1, 2), channels, scalar)), backend);
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(input, filter, channelScales,
                        channelOffsets, channels, channels, HostValue.longs(Shape.of(2), 1, 1))), backend);
            }
    }

    @Test
    void dynamicU8IncludesZeroAndHasDefinedZeroAndEmptyRanges() {
        Shape shape = Shape.of(3);
        Tensor input = Tensor.input(DataType.FLOAT32, shape);
        var negative = QuantizationOps.dynamicQuantizeLinear(input);
        var zeros = QuantizationOps.dynamicQuantizeLinear(Tensor.full(shape, ScalarValue.float32(0)));
        var empty = QuantizationOps.dynamicQuantizeLinear(Tensor.full(Shape.of(0), ScalarValue.float32(0)));
        try (var runtime = XlaBackend.open()) {
            var results = Execution.on(runtime).compute(List.of(negative.output(), negative.scale(), negative.zeroPoint(),
                    zeros.output(), zeros.scale(), zeros.zeroPoint(), empty.output(), empty.scale(), empty.zeroPoint()),
                    Map.of(input, HostValue.floats(shape, -255, -128, -1)));
            assertArrayEquals(new int[]{0, 127, 254}, results.get(0).toIntArray());
            assertArrayEquals(new float[]{1}, results.get(1).toFloatArray());
            assertArrayEquals(new int[]{255}, results.get(2).toIntArray());
            assertArrayEquals(new int[3], results.get(3).toIntArray());
            assertArrayEquals(new float[]{1}, results.get(4).toFloatArray());
            assertArrayEquals(new int[]{0}, results.get(5).toIntArray());
            assertArrayEquals(new int[0], results.get(6).toIntArray());
            assertArrayEquals(new float[]{1}, results.get(7).toFloatArray());
            assertArrayEquals(new int[]{0}, results.get(8).toIntArray());
        }
    }

    @Test
    void matrixProductsBroadcastRowAndColumnParametersAndRequantizeIndependently() {
        Shape shapeA = Shape.of(2, 2), shapeB = Shape.of(2, 3);
        Tensor a = Tensor.input(DataType.INT32, shapeA), b = Tensor.input(DataType.INT32, shapeB);
        Tensor aZero = Tensor.input(DataType.INT32, Shape.of(2)), bZero = Tensor.input(DataType.INT32, Shape.of(3));
        Tensor aScale = Tensor.input(DataType.FLOAT32, Shape.of(2)), bScale = Tensor.input(DataType.FLOAT32, Shape.of(3));
        Tensor au = narrow(a, NarrowInteger.UINT8), as = narrow(aZero, NarrowInteger.UINT8);
        Tensor bi = narrow(b, NarrowInteger.INT8), bs = narrow(bZero, NarrowInteger.INT8);
        Tensor accum = QuantizationOps.matMulInteger(au, bi, as, bs);
        Tensor requantized = QuantizationOps.qLinearMatMul(au, aScale.cast(DataType.BFLOAT16), as,
                bi, bScale.cast(DataType.BFLOAT16), bs, Tensor.full(Shape.of(1), ScalarValue.bfloat16(1)),
                narrow(Tensor.full(Shape.of(1), ScalarValue.int32(1)), NarrowInteger.UINT8));
        Tensor batchedB = narrow(b.expand(2, 2, 3), NarrowInteger.INT8);
        Tensor batchedBScale = bScale.reshape(1, 1, 3).expand(2, 1, 3);
        Tensor batchedBZero = narrow(bZero.reshape(1, 1, 3).expand(2, 1, 3), NarrowInteger.INT8);
        Tensor vector = QuantizationOps.qLinearMatMul(narrow(a.select(0, 0), NarrowInteger.UINT8), scalar(.5f),
                narrow(integer(3), NarrowInteger.UINT8), batchedB, batchedBScale, batchedBZero,
                scalar(1), narrow(integer(1), NarrowInteger.UINT8));
        Tensor rowOffsets = aZero.reshape(1, 2, 1);
        Tensor batchedAZero = narrow(Tensor.concat(0, rowOffsets, rowOffsets.add(integer(1))), NarrowInteger.UINT8);
        Tensor batchedA = narrow(a.expand(2, 2, 2), NarrowInteger.UINT8);
        Tensor batchedAScale = aScale.reshape(1, 2, 1).expand(2, 2, 1);
        Tensor otherVector = QuantizationOps.qLinearMatMul(batchedA, batchedAScale, batchedAZero,
                narrow(b.select(1, 0), NarrowInteger.INT8), scalar(.5f), narrow(integer(1), NarrowInteger.INT8),
                scalar(1), narrow(integer(1), NarrowInteger.UINT8));
        assertEquals(new TensorDescriptor(DataType.INT32, Shape.of(2, 3)), accum.descriptor());
        assertEquals(new TensorDescriptor(NarrowInteger.UINT8, Shape.of(2, 3)), vector.descriptor());
        assertEquals(new TensorDescriptor(NarrowInteger.UINT8, Shape.of(2, 2)), otherVector.descriptor());
        try (var runtime = XlaBackend.open()) {
            var results = Execution.on(runtime).compute(List.of(accum, requantized, vector, otherVector), Map.of(
                    a, HostValue.ints(shapeA, 5, 7, 8, 10), b, HostValue.ints(shapeB, 2, 4, 6, 8, 7, 5),
                    aZero, HostValue.ints(Shape.of(2), 3, 7), bZero, HostValue.ints(Shape.of(3), 1, 2, 3),
                    aScale, HostValue.floats(Shape.of(2), .5f, .25f), bScale, HostValue.floats(Shape.of(3), .5f, 1, 2)));
            assertArrayEquals(new int[]{30, 24, 14, 22, 17, 9}, results.get(0).toIntArray());
            assertArrayEquals(new int[]{9, 13, 15, 4, 5, 5}, results.get(1).toIntArray());
            assertArrayEquals(new int[]{9, 13, 15, 9, 13, 15}, results.get(2).toIntArray());
            assertArrayEquals(new int[]{9, 4, 7, 3}, results.get(3).toIntArray());
        }
    }

    @Test
    void qLinearMatMulSpecializesOperandAndParameterRanks() {
        var a = Tensor.input(DataType.INT32, Shape.unranked());
        var aScale = Tensor.input(DataType.FLOAT32, Shape.unranked());
        var aZero = Tensor.input(DataType.INT32, Shape.unranked());
        var b = Tensor.input(DataType.INT32, Shape.unranked());
        var bScale = Tensor.input(DataType.FLOAT32, Shape.unranked());
        var bZero = Tensor.input(DataType.INT32, Shape.unranked());
        var yScale = Tensor.input(DataType.FLOAT32, Shape.unranked());
        var yZero = Tensor.input(DataType.INT32, Shape.unranked());
        var result = QuantizationOps.qLinearMatMul(narrow(a, NarrowInteger.UINT8), aScale, narrow(aZero, NarrowInteger.UINT8),
                narrow(b, NarrowInteger.INT8), bScale, narrow(bZero, NarrowInteger.INT8), yScale, narrow(yZero, NarrowInteger.UINT8));
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(result))
                .withInputs(List.of(a, aScale, aZero, b, bScale, bZero, yScale, yZero)), schema, Map.of(), Map.of());
        var model = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()), StateSnapshot.of(schema, Map.of()));

        var matrixA = HostValue.ints(Shape.of(2, 2), 5, 7, 8, 10);
        var rows = HostValue.floats(Shape.of(2), .5f, .25f);
        var rowOffsets = HostValue.ints(Shape.of(2), 3, 7);
        var matrixB = HostValue.ints(Shape.of(2, 3), 2, 4, 6, 8, 7, 5);
        var columns = HostValue.floats(Shape.of(3), .5f, 1, 2);
        var columnOffsets = HostValue.ints(Shape.of(3), 1, 2, 3);
        var outputScale = HostValue.floats(Shape.scalar(), 1);
        var outputZero = HostValue.ints(Shape.scalar(), 1);
        for (var backend : List.of("xla", "iree"))
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var matrix = session.run(List.of(matrixA, rows, rowOffsets, matrixB, columns, columnOffsets, outputScale, outputZero))
                        .getFirst();
                assertEquals(Shape.of(2, 3), matrix.descriptor().shape(), backend);
                assertArrayEquals(new int[]{9, 13, 15, 4, 5, 5}, matrix.toIntArray(), backend);

                var vector = session.run(List.of(
                        HostValue.ints(Shape.of(2), 5, 7), HostValue.floats(Shape.of(1), .5f), HostValue.ints(Shape.of(1), 3),
                        HostValue.ints(Shape.of(2, 2, 3), 2, 4, 6, 8, 7, 5, 2, 4, 6, 8, 7, 5),
                        HostValue.floats(Shape.of(2, 1, 3), .5f, 1, 2, 1, .5f, .25f),
                        HostValue.ints(Shape.of(2, 1, 3), 1, 2, 3, 0, 1, 2), outputScale, outputZero)).getFirst();
                assertEquals(Shape.of(2, 3), vector.descriptor().shape(), backend);
                assertArrayEquals(new int[]{9, 13, 15, 19, 9, 3}, vector.toIntArray(), backend);

                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(matrixA, rows,
                        HostValue.ints(Shape.of(2, 1), 3, 7), matrixB, columns, columnOffsets, outputScale, outputZero)), backend);
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(matrixA,
                        HostValue.floats(Shape.of(1, 2), .5f, .25f), HostValue.ints(Shape.of(1, 2), 3, 7),
                        matrixB, columns, columnOffsets, outputScale, outputZero)), backend);
            }
    }

    @Test
    void matrixAccumulationWrapsAndAnEmptyContractionProducesZero() {
        int terms = 33026;
        Tensor value = Tensor.input(DataType.INT32, Shape.scalar());
        Tensor a = narrow(value.expand(1, terms), NarrowInteger.UINT8);
        Tensor b = narrow(value.expand(terms, 1), NarrowInteger.UINT8);
        Tensor accum = QuantizationOps.matMulInteger(a, b, null, null);
        Tensor empty = QuantizationOps.matMulInteger(
                narrow(Tensor.full(Shape.of(2, 0), ScalarValue.int32(0)), NarrowInteger.INT8),
                narrow(Tensor.full(Shape.of(0, 3), ScalarValue.int32(0)), NarrowInteger.INT8), null, null);
        try (var runtime = XlaBackend.open()) {
            var results = Execution.on(runtime).compute(List.of(accum, empty), Map.of(value, HostValue.ints(Shape.scalar(), 255)));
            assertArrayEquals(new int[]{(int) (255L * 255 * terms)}, results.get(0).toIntArray());
            assertArrayEquals(new int[6], results.get(1).toIntArray());
        }
    }

    @Test
    void incompatibleKnownParameterShapesAndDtypesAreRejected() {
        Tensor input = Tensor.input(DataType.FLOAT32, Shape.of(2, 5));
        Tensor wrongAxisScale = Tensor.input(DataType.FLOAT32, Shape.of(4));
        Tensor wrongBlockScale = Tensor.input(DataType.FLOAT32, Shape.of(2, 2));
        assertThrows(IllegalArgumentException.class, () -> QuantizationOps.quantizeLinear(input, wrongAxisScale,
                null, NarrowInteger.INT8, -1, 0, null));
        assertThrows(IllegalArgumentException.class, () -> QuantizationOps.quantizeLinear(input, wrongBlockScale,
                null, NarrowInteger.INT8, -1, 2, null));
        assertThrows(IllegalArgumentException.class, () -> QuantizationOps.quantizeLinear(input, scalar(1),
                narrow(integer(1), NarrowInteger.UINT8), NarrowInteger.INT8, -1, 0, null));
        assertThrows(IllegalArgumentException.class, () -> QuantizationOps.dequantizeLinear(integer(8), scalar(1),
                integer(1), 0, 0, null));
        Tensor a = Tensor.input(new TensorDescriptor(NarrowInteger.INT8, Shape.of(2, 3)));
        Tensor b = Tensor.input(new TensorDescriptor(NarrowInteger.UINT8, Shape.of(3, 4)));
        Tensor alongContract = Tensor.input(new TensorDescriptor(NarrowInteger.UINT8, Shape.of(3, 4)));
        assertThrows(IllegalArgumentException.class, () -> QuantizationOps.matMulInteger(a, b, null, alongContract));
    }

    private static Tensor scalar(float value) { return Tensor.scalar(ScalarValue.float32(value)); }

    private static Tensor integer(int value) { return Tensor.scalar(ScalarValue.int32(value)); }

    private static Tensor narrow(Tensor value, NarrowInteger format) {
        return new TensorProducer(new IndexOperation.NarrowIntegerCast(format), List.of(value)).output(0);
    }
}
