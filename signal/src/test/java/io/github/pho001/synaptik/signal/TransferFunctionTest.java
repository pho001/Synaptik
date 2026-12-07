package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class TransferFunctionTest {
    @Test void oscillatorConversionsAndFrequencyResponsesMatchScipyOnBothBackends() {
        var oscillator = new Lti.Continuous(vector(0, 1, -64, -6.4).reshape(2, 2), vector(0, 64).reshape(2, 1),
                vector(1, 0).reshape(1, 2), vector(0).reshape(1, 1));
        var fromState = oscillator.toTransferFunction();
        var transfer = new TransferFunction.Continuous(vector(128), vector(2, 12.8, 128));
        var realization = transfer.toStateSpace();
        var sampled = oscillator.discretize(.01).toTransferFunction();
        var frequency = Tensor.input(DataType.FLOAT64, Shape.of(5));
        var analog = transfer.frequencyResponse(frequency);
        var digital = sampled.frequencyResponse(frequency);
        assertEquals(.01, sampled.toStateSpace().samplePeriod());
        var originalImpulse = oscillator.discretize(.01).impulseResponse(6).output();
        var convertedImpulse = sampled.toStateSpace().impulseResponse(6).output();
        var inputs = Map.of(frequency, HostValue.doubles(Shape.of(5), 0, .5, 1, 2, 10));

        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var result = Execution.on(runtime).compute(List.of(fromState.numerator(), fromState.denominator(),
                        realization.a(), realization.b(), realization.c(), sampled.numerator(), sampled.denominator(),
                        analog.real(), analog.imaginary(), analog.magnitudeDb(), analog.phaseDegrees(), digital.real(),
                        digital.unwrappedPhaseDegrees(), originalImpulse, convertedImpulse), inputs);
                assertArrayEquals(new double[]{0, 0, 64}, result.get(0).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{1, 6.4, 64}, result.get(1).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{-6.4, -64, 1, 0}, result.get(2).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{1, 0}, result.get(3).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{0, 64}, result.get(4).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{0, .0031311484543712, .0030650461234415}, result.get(5).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{1, -1.9318088049529165, .9380049995307295}, result.get(6).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{1, 1.03898398616589, .707456229343202, -.39315187048928, -.016303752269815},
                        result.get(7).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{0, -.385920189589231, -1.16014140072050, -.336683140784064, -.00168805224158635},
                        result.get(8).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{0, .893476267838031, 2.66331056912019, -5.7198849413762, -35.7079398538033},
                        result.get(9).toDoubleArray(), 1e-10, provider);
                assertArrayEquals(new double[]{0, -20.3770095582126, -58.6250891172851, -139.424269514970, -174.088792233697},
                        result.get(10).toDoubleArray(), 1e-10, provider);
                assertArrayEquals(new double[]{1, 1.03275159302474, .670556009763398, -.413244139044368, -.0157550387961516},
                        result.get(11).toDoubleArray(), 1e-11, provider);
                assertArrayEquals(new double[]{0, -21.2770099508602, -60.4250861114144, -143.024233120356, -192.083513117515},
                        result.get(12).toDoubleArray(), 1e-9, provider);
                assertArrayEquals(result.get(13).toDoubleArray(), result.get(14).toDoubleArray(), 1e-12, provider);
            }
        }
    }

    @Test void selectedChannelsPreserveFeedthroughAndStaticGainsAndDelaysRemainValid() {
        var a = Tensor.input(DataType.FLOAT32, Shape.of(3, 3));
        var b = vector(1, 4, 2, -1, 3, 2).reshape(3, 2).cast(DataType.FLOAT32);
        var c = vector(1, -2, 3, 2, -3, 1).reshape(2, 3).cast(DataType.FLOAT32);
        var d = vector(0, 1, 2, 3).reshape(2, 2).cast(DataType.FLOAT32);
        var mimo = new Lti.Continuous(a, b, c, d);
        var transfer = mimo.toTransferFunction(1, 1);
        var canonical = transfer.toStateSpace().toTransferFunction();
        var gain = new TransferFunction.Continuous(vector(-6), vector(2)).toStateSpace().toTransferFunction();
        var delay = new TransferFunction.Discrete(vector(1), vector(1, 0), .25);
        var delayed = delay.frequencyResponse(vector(0, 1, 2, 3));
        var zero = new TransferFunction.Continuous(vector(0), vector(1)).frequencyResponse(vector(0));
        var derivative = new TransferFunction.Continuous(vector(1, 0), vector(1));
        assertThrows(IllegalArgumentException.class, derivative::toStateSpace);
        assertThrows(IllegalArgumentException.class, () -> mimo.toTransferFunction(0, 2));
        assertThrows(IllegalArgumentException.class, () -> derivative.frequencyResponse(vector(1).reshape(1, 1)));
        assertThrows(IllegalArgumentException.class, () -> new TransferFunction.Discrete(vector(1), vector(1), 0));
        var inputs = Map.of(a, HostValue.floats(Shape.of(3, 3), -1, 1, 0, 0, -2, 2, 0, 0, -3));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var result = Execution.on(runtime).compute(List.of(transfer.numerator(), transfer.denominator(), canonical.numerator(),
                    gain.numerator(), gain.denominator(), gain.frequencyResponse(vector(1)).phaseDegrees(),
                    delay.toStateSpace().impulseResponse(3).output(), delayed.magnitude(), delayed.unwrappedPhaseDegrees(),
                    zero.magnitudeDb(), zero.phaseDegrees(), derivative.frequencyResponse(vector(1)).imaginary()), inputs);
            assertArrayEquals(new float[]{3, 31, 77, 69}, result.get(0).toFloatArray());
            assertArrayEquals(new float[]{1, 6, 11, 6}, result.get(1).toFloatArray());
            assertArrayEquals(result.get(0).toFloatArray(), result.get(2).toFloatArray());
            assertArrayEquals(new double[]{-3}, result.get(3).toDoubleArray());
            assertArrayEquals(new double[]{1}, result.get(4).toDoubleArray());
            assertArrayEquals(new double[]{180}, result.get(5).toDoubleArray(), 1e-12);
            assertArrayEquals(new double[]{0, 1, 0}, result.get(6).toDoubleArray());
            assertArrayEquals(new double[]{1, 1, 1, 1}, result.get(7).toDoubleArray(), 1e-12);
            assertArrayEquals(new double[]{0, -90, -180, -270}, result.get(8).toDoubleArray(), 1e-12);
            assertEquals(Double.NEGATIVE_INFINITY, result.get(9).toDoubleArray()[0]);
            assertArrayEquals(new double[]{0}, result.get(10).toDoubleArray());
            assertArrayEquals(new double[]{2 * Math.PI}, result.get(11).toDoubleArray(), 1e-12);
        }
    }

    private static Tensor vector(double... values) {
        return Tensor.stack(0, Arrays.stream(values).mapToObj(v -> Tensor.scalar(ScalarValue.float64(v))).toArray(Tensor[]::new));
    }
}
