package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.stablehlo.StableHloLowering;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import io.github.pho001.synaptik.trace.TraceContext;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ResamplingTest {
    @Test void zeroFilledDownsamplingUsesStrideAndIncludesOnlyTheSampledFilterTail() {
        var shape = Shape.of(4);
        var input = Tensor.input(DataType.FLOAT64, shape);
        var taps = Tensor.input(input.descriptor());
        var aligned = Resampling.upFirDown(input, taps, 1, 3);
        var betweenSteps = Resampling.upFirDown(input, taps, 1, 4);
        var single = Resampling.upFirDown(input, taps, 1, 8);
        var filled = Resampling.upFirDown(input, taps, -1, 1, 3, SignalBoundary.CONSTANT, 2);
        var centered = Resampling.polyphase(input, -1, 1, 3, taps, SignalBoundary.CONSTANT, 0);
        var graph = GraphCapture.capture(List.of(aligned));
        var data = Map.of(input, HostValue.doubles(shape, 1, 2, -1, 3), taps, HostValue.doubles(shape, 2, -1, 4, 3));
        for (String provider : List.of("iree", "xla")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var outputs = Execution.on(runtime).compute(List.of(aligned, betweenSteps, single, filled, centered), data);
                // Full FIR output is [2, 3, 0, 18, -1, 9, 9]. Its last sample is at index 6.
                assertArrayEquals(new double[]{2, 18, 9}, outputs.get(0).toDoubleArray(), 0, provider);
                assertArrayEquals(new double[]{2, -1}, outputs.get(1).toDoubleArray(), 0, provider);
                assertArrayEquals(new double[]{2}, outputs.get(2).toDoubleArray(), 0, provider);
                assertArrayEquals(new double[]{14, 18, 19}, outputs.get(3).toDoubleArray(), 0, provider);
                assertArrayEquals(new double[]{3, -1}, outputs.get(4).toDoubleArray(), 0, provider);
                var hlo = StableHloLowering.lower(graph, ShapeBindings.empty(), runtime.device().target(),
                        TraceContext.disabled()).text();
                var convolutions = hlo.lines().filter(line -> line.contains("\"stablehlo.convolution\"")).toList();
                assertEquals(1, convolutions.size(), provider);
                assertTrue(convolutions.getFirst().matches(".*window_strides = array<i64: (1, )?3>.*"), provider);
            }
        }
    }

    @Test void singleSampleOnAnInnerAxisRetainsTheFirTailForEachBatchAndChannel() {
        var shape = Shape.ofDimensions(new DynamicDimension("batch"), new StaticDimension(1), new StaticDimension(2));
        var input = Tensor.input(DataType.FLOAT32, shape);
        var taps = Tensor.input(DataType.FLOAT32, Shape.of(7));
        var filtered = Autocast.to(DataType.BFLOAT16).call(() ->
                Resampling.upFirDown(input, taps, 1, 1, 3, SignalBoundary.CONSTANT, 0));
        var weights = HostValue.floats(Shape.of(7), 1, -3, 5, 2, 4, -1, 7);
        for (String provider : List.of("iree", "xla")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var function = Execution.on(runtime).function(filtered).inputs(input, taps).compilePolymorphic()) {
                var result = function.run(List.of(HostValue.floats(Shape.of(2, 1, 2), 2, 3, -1, 4), weights)).getFirst();
                assertEquals(Shape.of(2, 3, 2), result.descriptor().shape(), provider);
                assertEquals(DataType.FLOAT32, result.descriptor().dataType(), provider);
                assertArrayEquals(new float[]{2, 3, 4, 6, 14, 21, -1, 4, -2, 8, -7, 28}, result.toFloatArray(), 0, provider);
                var empty = function.run(List.of(HostValue.floats(Shape.of(0, 1, 2)), weights)).getFirst();
                assertEquals(Shape.of(0, 3, 2), empty.descriptor().shape(), provider);
            }
        }
    }

    @Test void boundaryExtensionKeepsInBoundsSamplesWhenAnEndpointIsNotFinite() {
        var shape = Shape.of(2, 4);
        var input = Tensor.input(DataType.FLOAT64, shape);
        var samples = new double[]{1, 2, 3, Double.NaN, Double.POSITIVE_INFINITY, 4, 5, 6};
        var tap = Zpk.tensor(new double[]{1});
        var outputs = List.of(SignalBoundary.SMOOTH, SignalBoundary.LINE, SignalBoundary.ANTISYMMETRIC_REFLECT).stream()
                .map(boundary -> Resampling.upFirDown(input, tap, -1, 1, 1, boundary, 0)).toList();
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var result = Execution.on(runtime).compute(outputs, Map.of(input, HostValue.doubles(shape, samples)));
                for (var output : result) assertArrayEquals(samples, output.toDoubleArray(), 0, provider);
            }
        }
    }

    @Test void oddReflectionUsesOnlyTheNearEndpointUntilItCrossesTheSignal() {
        var input = Tensor.input(DataType.FLOAT64, Shape.of(4));
        var indices = Zpk.tensor(new double[]{-7, -2, -1, 4, 5, 10}).cast(DataType.INT64);
        var padded = SignalBoundary.ANTISYMMETRIC_REFLECT.gather(input, indices, 4, 0);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var execution = Execution.on(runtime);
            var finite = execution.compute(padded, Map.of(input, HostValue.doubles(Shape.of(4), 1, 2, 3, 4)));
            assertArrayEquals(new double[]{-6, -1, 0, 5, 6, 11}, finite.toDoubleArray(), 0);
            var missing = execution.compute(padded, Map.of(input, HostValue.doubles(Shape.of(4), 1, 2, 3, Double.NaN)));
            assertArrayEquals(new double[]{Double.NaN, -1, 0, Double.NaN, Double.NaN, Double.NaN},
                    missing.toDoubleArray(), 0);
        }
    }

    @Test void polyphaseKeepsAlignmentAndUpFirDownIncludesTheTail() {
        var shape = Shape.of(9);
        var input = Tensor.input(DataType.FLOAT64, shape);
        var taps = Tensor.input(DataType.FLOAT64, Shape.of(4));
        var up = Resampling.polyphase(input, 6, 4);
        var down = Resampling.polyphase(Tensor.stack(0, input, input), 2, 3);
        var raw = Resampling.upFirDown(input, taps, 2, 3);
        assertSame(input, Resampling.polyphase(input, 3, 3));
        assertThrows(IllegalArgumentException.class, () -> Resampling.polyphase(input, 0, 3));
        assertThrows(IllegalArgumentException.class, () -> Resampling.upFirDown(input, Tensor.input(DataType.FLOAT32, Shape.of(4)), 2, 3));

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var actual = Execution.on(runtime).compute(List.of(up, down, raw), Map.of(
                    input, HostValue.doubles(shape, 2, 1, 3, 7, 5, 0, 4, 8, 3),
                    taps, HostValue.doubles(Shape.of(4), 1, 2, 3, 4)));
            // SciPy resample_poly with the default Kaiser window and zero-padded boundaries.
            assertArrayEquals(new double[]{2.0012123471076, 1.4556140590668, 1.0117738344975, 3.0018185206613,
                    6.0270695992575, 7.2230227600707, 5.0030308677689, 1.0881737965037, 0.1927661213266,
                    4.0024246942151, 7.8105754950399, 6.9229322746609, 3.0018185206613, .3982273984391},
                    actual.get(0).toDoubleArray(), 1e-11);
            assertEquals(Shape.of(2, 6), actual.get(1).descriptor().shape());
            var oneRow = new double[]{1.6396244510098, 1.4706690701222, 7.0629460779913,
                    1.8899899163989, 3.9261813225184, 6.3186536970562};
            var samples = actual.get(1).toDoubleArray();
            assertArrayEquals(oneRow, java.util.Arrays.copyOfRange(samples, 0, 6), 1e-11);
            assertArrayEquals(oneRow, java.util.Arrays.copyOfRange(samples, 6, 12), 1e-11);
            assertArrayEquals(new double[]{2, 10, 16, 38, 4, 32, 9}, actual.get(2).toDoubleArray(), 1e-12);
        }
    }
}
