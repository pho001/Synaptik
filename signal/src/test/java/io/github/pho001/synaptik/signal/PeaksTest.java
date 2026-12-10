package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.ReductionOperation;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.stream.LongStream;
import java.util.stream.Stream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;

class PeaksTest {
    @Test void order32ExtremaCompileOnIreeAndPreserveStrictNeighborComparisons() {
        int length = 16384;
        var shape = Shape.of(length);
        var input = Tensor.input(DataType.FLOAT32, shape);
        var samples = new float[length];
        samples[0] = 8;
        samples[100] = 4;
        samples[132] = 5;
        samples[200] = samples[201] = 7;
        samples[400] = Float.NaN;
        samples[432] = 10;
        samples[600] = Float.POSITIVE_INFINITY;
        samples[800] = Float.NEGATIVE_INFINITY;
        samples[length - 1] = 3;
        var values = HostValue.floats(shape, samples);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("iree"))) {
            var clipped = detect(runtime, input, values, Peaks.relativeMaxima(input, 0, 32, false));
            assertArrayEquals(new long[]{132, 600}, clipped.getFirst().toLongArray());
            var wrapped = detect(runtime, input, values, Peaks.relativeMaxima(input, -1, 32, true),
                    Peaks.relativeMinima(input, -1, 32, true));
            assertArrayEquals(new long[]{0, 132, 600}, wrapped.getFirst().toLongArray());
            assertArrayEquals(new long[]{800}, wrapped.get(1).toLongArray());
            var threshold = Tensor.input(DataType.FLOAT32, Shape.scalar());
            var mask = Peaks.relativeExtremaMask(input, 0, 32, false,
                    (center, neighbor) -> center.greaterThan(neighbor.add(threshold)));
            var expected = new byte[length];
            expected[600] = 1;
            var result = Execution.on(runtime).compute(mask, Map.of(input, values,
                    threshold, HostValue.floats(Shape.scalar(), 1)));
            assertArrayEquals(expected, result.toByteArray());
        }
    }

    @Test void relativeExtremaRespectTheAxisWhenOrderExceedsItsLength() {
        var shape = Shape.of(3, 2);
        var input = Tensor.input(DataType.FLOAT64, shape);
        var data = HostValue.doubles(shape, 1, 0, 3, -2, 0, 4);
        try (var iree = Runtimes.open(RuntimeConfiguration.cpu("iree"))) {
            var result = Execution.on(iree).compute(List.of(
                    Peaks.relativeExtremaMask(input, 0, 32, false, Tensor::greaterThan),
                    Peaks.relativeExtremaMask(input, -2, 32, false, Tensor::lessThan),
                    Peaks.relativeExtremaMask(input, 0, 32, true, Tensor::greaterThan)), Map.of(input, data));
            assertArrayEquals(new byte[]{0, 0, 1, 0, 0, 0}, result.get(0).toByteArray());
            assertArrayEquals(new byte[]{0, 0, 0, 1, 0, 0}, result.get(1).toByteArray());
            assertArrayEquals(new byte[6], result.get(2).toByteArray());
        }
    }

    @Test void distanceUsesOnlyAcceptedPeaksAndAllowsTheExactGap() {
        var shape = Shape.of(22);
        var input = Tensor.input(DataType.FLOAT64, shape);
        var samples = new double[22];
        Arrays.fill(samples, -5);
        samples[2] = 4;
        samples[4] = 5;
        samples[6] = 7;
        samples[9] = 2;
        samples[11] = 1;
        samples[15] = +0.0;
        samples[17] = -0.0;
        samples[20] = 7;
        var outputs = LongStream.of(3, 4, Long.MAX_VALUE)
                .mapToObj(d -> Peaks.findPeaks(input, new Peaks.Options(d, 0, 0)).indices()).toArray(Tensor[]::new);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var function = Execution.on(runtime).function(outputs).inputs(input).compilePolymorphic()) {
                var result = function.run(List.of(HostValue.doubles(shape, samples)));
                assertArrayEquals(new long[]{2, 6, 9, 17, 20}, result.get(0).toLongArray(), provider);
                assertArrayEquals(new long[]{2, 6, 11, 15, 20}, result.get(1).toLongArray(), provider);
                assertArrayEquals(new long[]{20}, result.get(2).toLongArray(), provider);
                for (var out : function.run(List.of(HostValue.doubles(shape, new double[22])))) {
                    assertArrayEquals(new long[0], out.toLongArray(), provider);
                }
            }
        }
    }

    @Test void densePeakSelectionDoesNotReduceTheWholeSignalPerWinner() {
        int length = 16384;
        var shape = Shape.of(length);
        var input = Tensor.input(DataType.FLOAT64, shape);
        var indices = Peaks.findPeaks(input, new Peaks.Options(3, 0, 0)).indices();
        var graph = new FunctionBody(List.of(input), List.of(indices));
        for (var producer : graph.producers()) {
            if (producer.operation() instanceof StructuredOperation.While loop) {
                var steps = Stream.concat(loop.condition().producers().stream(), loop.body().producers().stream());
                assertFalse(steps.anyMatch(p -> p.operation() instanceof ReductionOperation
                        && p.inputs().getFirst().descriptor().shape().equals(shape)), "Full signal reduction in distance loop");
            }
        }
        var samples = new double[length];
        for (int i = 1; i < length; i += 2) samples[i] = 1;
        var expected = LongStream.iterate(1, i -> i < length - 1, i -> i + 4).toArray();
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            assertArrayEquals(expected, detect(runtime, input, HostValue.doubles(shape, samples), indices).getFirst().toLongArray());
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"iree", "xla"})
    void flatPeakMidpointUsesTheInputPrecision(String provider) {
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            for (var type : List.of(DataType.FLOAT32, DataType.FLOAT64, DataType.FLOAT16, DataType.BFLOAT16)) {
                var samples = HostValue.fromNestedArray(type, new float[]{0, 2, 2, 2, 0});
                var input = Tensor.input(type, Shape.of(5));
                var indices = Peaks.findPeaks(input).indices();
                var graph = new FunctionBody(List.of(input), List.of(indices));
                assertFalse(graph.producers().stream().flatMap(p -> p.inputs().stream())
                        .map(t -> t.descriptor().dataType()).anyMatch(t -> t.isFloating() && t != type),
                        "Peak detection should use " + type);
                var result = detect(runtime, input, samples, indices).getFirst();
                assertEquals(DataType.INT64, result.descriptor().dataType());
                assertArrayEquals(new long[]{2}, result.toLongArray(), type.name());
            }
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"iree", "xla"})
    void prominenceExceedingFloat32RangeIsFiniteInFloat64(String provider) {
        float height = 3e38f;
        var shape = Shape.of(3);
        var input = Tensor.input(DataType.FLOAT32, shape);
        var peaks = Peaks.findPeaks(input);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            var result = detect(runtime, input, HostValue.floats(shape, -height, height, -height),
                    peaks.indices(), peaks.prominences());
            assertArrayEquals(new long[]{1}, result.getFirst().toLongArray());
            assertEquals(DataType.FLOAT64, result.get(1).descriptor().dataType());
            assertArrayEquals(new double[]{2.0 * height}, result.get(1).toDoubleArray());
        }
    }

    @Test void matchesScipyForPlateausProminenceAndFractionalWidthOnBothBackends() {
        var shape = Shape.of(14);
        var input = Tensor.input(DataType.FLOAT32, shape);
        var peaks = Peaks.findPeaks(input, new Peaks.Options(3, 2, 1, .75));
        var samples = HostValue.floats(shape, 0, 1, 1, 0, 4, 4, 4, 2, 2, 3, 1, 0, 5, 0);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var result = detect(runtime, input, samples, peaks.indices(), peaks.heights(), peaks.prominences(),
                        peaks.widths(), peaks.leftBases(), peaks.rightBases(), peaks.widthHeights(),
                        peaks.leftIntersections(), peaks.rightIntersections());
                assertArrayEquals(new long[]{5, 12}, result.get(0).toLongArray(), provider);
                assertArrayEquals(new double[]{4, 5}, result.get(1).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{4, 5}, result.get(2).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{6.75, 1.5}, result.get(3).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new long[]{3, 11}, result.get(4).toLongArray(), provider);
                assertArrayEquals(new long[]{11, 13}, result.get(5).toLongArray(), provider);
                assertArrayEquals(new double[]{1, 1.25}, result.get(6).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{3.25, 11.25}, result.get(7).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{10, 12.75}, result.get(8).toDoubleArray(), 1e-12, provider);
            }
        }
    }

    @Test void equalHeightDoesNotStopProminenceAndFlatTopsRoundDown() {
        var shape = Shape.of(11);
        var input = Tensor.input(DataType.FLOAT64, shape);
        var peaks = Peaks.findPeaks(input);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var actual = detect(runtime, input, HostValue.doubles(shape, 0, 1, 1, 0, 3, 1, 3, 0, 4, 0, 0),
                    peaks.indices(), peaks.prominences(), peaks.leftBases(), peaks.rightBases(), peaks.widths());
            assertArrayEquals(new long[]{1, 4, 6, 8}, actual.get(0).toLongArray());
            assertArrayEquals(new double[]{1, 3, 3, 4}, actual.get(1).toDoubleArray());
            assertArrayEquals(new long[]{0, 3, 3, 7}, actual.get(2).toLongArray());
            assertArrayEquals(new long[]{3, 7, 7, 9}, actual.get(3).toLongArray());
            assertArrayEquals(new double[]{2, 1.25, 1.25, 1}, actual.get(4).toDoubleArray());
        }
    }

    @Test void distanceSuppressesByHeightBeforeWidthAndBreaksTiesAtTheRight() {
        var shape = Shape.of(11);
        var input = Tensor.input(DataType.FLOAT64, shape);
        var filtered = Peaks.findPeaks(input, new Peaks.Options(4, 0, 2));
        var tiedShape = Shape.of(5);
        var tied = Tensor.input(DataType.FLOAT64, tiedShape);
        var distant = Peaks.findPeaks(tied, new Peaks.Options(3, 0, 0));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var empty = detect(runtime, input, HostValue.doubles(shape, 0, 0, 6, 0, 3, 4, 3, 0, 0, 2, 0),
                    filtered.indices(), filtered.widths());
            assertEquals(Shape.of(0), empty.get(0).descriptor().shape());
            assertEquals(Shape.of(0), empty.get(1).descriptor().shape());
            assertArrayEquals(new long[]{3}, detect(runtime, tied, HostValue.doubles(tiedShape, 0, 2, 0, 2, 0),
                    distant.indices()).getFirst().toLongArray());
            var noPeaks = Peaks.findPeaks(tied);
            var actual = detect(runtime, tied, HostValue.doubles(tiedShape, 1, 2, Double.NaN, 4, 5),
                    noPeaks.indices(), noPeaks.widths());
            assertArrayEquals(new long[0], actual.get(0).toLongArray());
            assertArrayEquals(new double[0], actual.get(1).toDoubleArray());
        }
        assertEquals(Shape.of(0), Peaks.findPeaks(Tensor.input(DataType.FLOAT64, Shape.of(0))).indices().descriptor().shape());
        assertThrows(IllegalArgumentException.class, () -> new Peaks.Options(0, 0, 0));
        assertThrows(IllegalArgumentException.class, () -> new Peaks.Options(1, 0, Double.NaN));
    }

    private static List<HostValue> detect(DeviceRuntime runtime, Tensor input, HostValue samples, Tensor... outputs) {
        try (var function = Execution.on(runtime).function(outputs).inputs(input).compilePolymorphic()) {
            return function.run(List.of(samples));
        }
    }
}
