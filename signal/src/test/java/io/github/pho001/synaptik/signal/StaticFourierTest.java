package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.RuntimeDescriptor;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.signal.Fourier.Mode;
import io.github.pho001.synaptik.stablehlo.StableHloLowering;
import io.github.pho001.synaptik.stablehlo.StableHloModule;
import io.github.pho001.synaptik.stablehlo.StableHloTarget;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import java.lang.foreign.MemorySegment;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

import static java.lang.foreign.ValueLayout.JAVA_FLOAT_UNALIGNED;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class StaticFourierTest {
    @Test void fourPointRfftUsesDeclaredCpuTargetsAndRejectsAnIncompatibleModule() {
        var input = Tensor.input(DataType.FLOAT32, Shape.of(4, 1));
        var graph = GraphCapture.capture(List.of(Fourier.transform(input, 0, 4, Mode.RFFT)));
        var catalog = Runtimes.catalog();
        var xlaProfiles = declaredCpuProfiles(catalog, "xla");
        var xlaTarget = xlaProfiles.getFirst().target();
        var ireeTarget = declaredCpuProfiles(catalog, "iree").getFirst().target();
        var xlaO2 = xlaProfiles.stream()
                .filter(profile -> "2".equals(profile.parameters().get("optimization-level")))
                .findFirst().orElseThrow().target();
        var bindings = ShapeBindings.empty();
        var trace = TraceContext.disabled();
        var xlaModule = StableHloLowering.lower(graph, bindings, xlaTarget, trace);
        var ireeModule = StableHloLowering.lower(graph, bindings, ireeTarget, trace);
        var xlaO2Module = StableHloLowering.lower(graph, bindings, xlaO2, trace);
        assertTrue(xlaModule.text().contains("stablehlo.fft") && xlaModule.text().contains("#stablehlo<fft_type RFFT>"));
        assertFalse(ireeModule.text().contains("stablehlo.fft"));

        try (var xla = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var iree = Runtimes.open(RuntimeConfiguration.cpu("iree"))) {
            assertEquals(xlaTarget, xla.device().target());
            assertEquals(ireeTarget, iree.device().target());
            assertImpulseSpectrum(xla, xlaModule);
            assertImpulseSpectrum(iree, ireeModule);
            assertIncompatibleTarget(iree, xlaModule, xlaTarget);
            assertIncompatibleTarget(xla, ireeModule, ireeTarget);
            assertIncompatibleTarget(xla, xlaO2Module, xlaO2);
        }
    }

    private static List<RuntimeDescriptor.Profile> declaredCpuProfiles(List<RuntimeDescriptor> catalog, String provider) {
        return catalog.stream().filter(entry -> entry.id().equals(provider))
                .flatMap(entry -> entry.targets().stream()).filter(entry -> entry.deviceType().equals("cpu"))
                .findFirst().orElseThrow().profiles();
    }

    private static void assertIncompatibleTarget(DeviceRuntime runtime, StableHloModule module, StableHloTarget loweredFor) {
        var rejection = assertThrows(IllegalArgumentException.class, () -> runtime.compile(module).close());
        assertTrue(rejection.getMessage().contains(loweredFor.toString()), rejection::getMessage);
        assertTrue(rejection.getMessage().contains(runtime.device().target().toString()), rejection::getMessage);
    }

    private static void assertImpulseSpectrum(DeviceRuntime runtime, StableHloModule module) {
        try (var function = runtime.compile(module);
             var input = runtime.upload(module.inputs().getFirst(), MemorySegment.ofArray(new float[]{1, 0, 0, 0}));
             var result = function.execute(List.of(input))) {
            var output = result.forwardOutputs().getFirst();
            assertEquals(Shape.of(3, 2), output.descriptor().shape());
            assertArrayEquals(new float[]{1, 0, 1, 0, 1, 0},
                    MemorySegment.ofArray(output.toHost()).toArray(JAVA_FLOAT_UNALIGNED), 1e-6f);
        }
    }

    @Test void xlaUsesNativeTransformsAndMatchesTheDftAndItsTranspose() {
        try (var xla = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var iree = Runtimes.open(RuntimeConfiguration.cpu("iree"))) {
            for (var mode : Mode.values()) {
                for (int n : new int[]{1, 2, 256, 257}) check(xla, iree, mode, n);
            }
        }
    }

    private static void check(DeviceRuntime xla, DeviceRuntime iree, Mode mode, int n) {
        boolean rfft = mode == Mode.RFFT, irfft = mode == Mode.IRFFT;
        boolean inverse = irfft || mode == Mode.INVERSE;
        int source = irfft ? n / 2 + 1 : n;
        // Exercise the resize pullback as well as an unmodified transform.
        int supplied = n == 257 ? source + (irfft ? -1 : 1) : source;
        int frequencies = rfft ? n / 2 + 1 : n;
        int inWidth = rfft ? 1 : 2, outWidth = irfft ? 1 : 2;
        var shape = Shape.of(supplied, inWidth);
        var input = Tensor.input(DataType.FLOAT64, shape);
        var transform = Fourier.transform(input, 0, n, mode);
        var weights = Tensor.input(transform.descriptor());
        var gradient = Autograd.grad(transform.mul(weights).sum(), input);
        var forward = GraphCapture.capture(List.of(transform));
        String kind = switch (mode) {
            case FORWARD -> "FFT";
            case INVERSE -> "IFFT";
            case RFFT, IRFFT -> mode.name();
        };
        String context = mode + " n=" + n;
        var bindings = ShapeBindings.empty();
        var trace = TraceContext.disabled();
        var xlaModule = StableHloLowering.lower(forward, bindings, xla.device().target(), trace);
        var ireeModule = StableHloLowering.lower(forward, bindings, iree.device().target(), trace);
        assertTrue(xlaModule.text().contains("#stablehlo<fft_type " + kind + ">"), context);
        assertFalse(ireeModule.text().contains("stablehlo.fft"), context);

        double[] x = new double[supplied * inWidth], w = new double[frequencies * outWidth];
        Arrays.setAll(x, i -> Math.sin(.37 * i + .8) - .3 * Math.cos(.57 * i));
        Arrays.setAll(w, i -> Math.cos(.21 * i + .6) + .4 * Math.sin(.67 * i));
        var actual = Execution.on(xla).compute(List.of(transform, gradient), Map.of(
                input, HostValue.doubles(shape, x), weights, HostValue.doubles(weights.descriptor().shape(), w)));

        // Apply the defining real DFT matrix and its transpose independently of Synaptik.
        double[] expected = new double[w.length], adjoint = new double[x.length];
        for (int k = 0; k < frequencies; k++) {
            for (int j = 0; j < Math.min(source, supplied); j++) {
                boolean paired = j != 0 && 2 * j != n;
                double scale = (irfft && paired ? 2.0 : 1.0) / (inverse ? n : 1);
                double angle = (inverse ? 2 : -2) * Math.PI * ((k * j) % n) / n;
                double c = scale * Math.cos(angle), s = scale * Math.sin(angle);
                if (irfft && !paired) s = 0;
                int a = j * inWidth, b = k * outWidth;
                expected[b] += c * x[a];
                adjoint[a] += c * w[b];
                if (!rfft) {
                    expected[b] -= s * x[a + 1];
                    adjoint[a + 1] -= s * w[b];
                }
                if (!irfft) {
                    expected[b + 1] += s * x[a];
                    adjoint[a] += s * w[b + 1];
                    if (!rfft) {
                        expected[b + 1] += c * x[a + 1];
                        adjoint[a + 1] += c * w[b + 1];
                    }
                }
            }
        }
        assertArrayEquals(expected, actual.getFirst().toDoubleArray(), 1e-11, context);
        assertArrayEquals(adjoint, actual.getLast().toDoubleArray(), 1e-11, context + " gradient");
    }
}
