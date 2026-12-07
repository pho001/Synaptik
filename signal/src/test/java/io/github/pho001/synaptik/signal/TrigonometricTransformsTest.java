package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.signal.Fourier.Normalization;
import io.github.pho001.synaptik.signal.TrigonometricTransforms.Type;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class TrigonometricTransformsTest {
    // scipy.fft.dct and scipy.fft.dst, type I–IV for [1.25, -2, .5, 3, -1].
    private static final double[][] DCT_BACKWARD = {
            {3.25, -4.82106781186548, -.75, 9.32106781186548, -.75},
            {3.5, -1.59809819959654, -1.21352549156242, 12.1555987982677, -.463525491562421},
            {1.16346845419928, -5.49846311256587, -1.75, 10.6164971013158, 1.71849755705083},
            {2.02337560427774, -4.12347737496829, 6.7175144212722, 8.51345623153409, -4.40726088357517}
    };
    private static final double[][] DST_BACKWARD = {
            {2.98205080756888, -4.76313972081441, -.5, 12.5573683548744, -.482050807568878},
            {2.77254248593737, -6.86553152763541, .0225424859373682, 10.1576068462529, -.5},
            {3.93675756891334, -3.99937809862314, .5, 10.6624970592478, -2.77363860828871},
            {2.65289340876887, -1.26526407370979, -7.42462120245875, 8.98025843249522, 3.70354180091012}
    };
    private static final double[][] DCT_ORTHO = {
            {.838388347648318, -1.375, -.228553390593274, 3.625, -.161611652351682},
            {.782623792124926, -.505363023533945, -.383750455201269, 3.84393785257314, -.146579630688641},
            {.531653316956402, -1.57503441975879, -.389666303675567, 3.52096344812722, .707168930225477},
            {.639847547153719, -1.3039580385072, 2.1242645786248, 2.69219124518015, -1.39369826346637}
    };
    private static final double[][] DST_ORTHO = {
            {.860843918243516, -1.375, -.144337567297406, 3.625, -.139156081756484},
            {.876754916514744, -2.17107169750231, .00712855996843986, 3.2121173210679, -.111803398874989},
            {1.11392622188422, -1.13372857210114, .027128053525299, 3.50276345469015, -1.00808737032031},
            {.838918556135773, -.40011163145061, -2.34787137637478, 2.83980706236183, 1.17116275005178}
    };

    @Test void allTypesAndNormalizationsMatchReferenceAndInvert() {
        var shape = Shape.of(5);
        var signal = Tensor.input(DataType.FLOAT64, shape);
        double[] input = {1.25, -2, .5, 3, -1};
        var bindings = Map.of(signal, HostValue.doubles(shape, input));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var execution = Execution.on(runtime);
            for (Type type : Type.values()) {
                for (Normalization norm : Normalization.values()) {
                    var dct = TrigonometricTransforms.dct(signal, -1, type, norm);
                    var dst = TrigonometricTransforms.dst(signal, -1, type, norm);
                    var actual = execution.compute(List.of(dct, dst, TrigonometricTransforms.idct(dct, -1, type, norm),
                            TrigonometricTransforms.idst(dst, -1, type, norm)), bindings);
                    var dctReference = norm == Normalization.ORTHO ? DCT_ORTHO : DCT_BACKWARD;
                    var dstReference = norm == Normalization.ORTHO ? DST_ORTHO : DST_BACKWARD;
                    double dctScale = norm == Normalization.FORWARD ? (type == Type.I ? 8 : 10) : 1;
                    double dstScale = norm == Normalization.FORWARD ? (type == Type.I ? 12 : 10) : 1;
                    assertArrayEquals(divide(dctReference[type.ordinal()], dctScale), actual.get(0).toDoubleArray(),
                            1e-12, "DCT " + type + " " + norm);
                    assertArrayEquals(divide(dstReference[type.ordinal()], dstScale), actual.get(1).toDoubleArray(),
                            1e-12, "DST " + type + " " + norm);
                    assertArrayEquals(input, actual.get(2).toDoubleArray(), 1e-12, "IDCT " + type + " " + norm);
                    assertArrayEquals(input, actual.get(3).toDoubleArray(), 1e-12, "IDST " + type + " " + norm);
                }
            }
        }
    }

    @Test void separableTransformsPreserveBatchAxesOnBothBackends() {
        var shape = Shape.of(1, 2, 3);
        var signal = Tensor.input(DataType.FLOAT32, shape);
        var dct = TrigonometricTransforms.dctn(signal, Type.II, Normalization.ORTHO, -2, -1);
        var dst = TrigonometricTransforms.dstn(signal, Type.IV, Normalization.ORTHO, 2, 1);
        var dctBack = TrigonometricTransforms.idctn(dct, Type.II, Normalization.ORTHO, 1, 2);
        var dstBack = TrigonometricTransforms.idstn(dst, Type.IV, Normalization.ORTHO, 1, 2);
        float[] input = {1, -2, 3, 4, 5, -1};
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var actual = Execution.on(runtime).compute(List.of(dct, dst, dctBack, dstBack),
                        Map.of(signal, HostValue.floats(shape, input)));
                assertEquals(shape, actual.get(0).descriptor().shape());
                assertEquals(shape, actual.get(1).descriptor().shape());
                assertArrayEquals(new float[]{4.08248290f, 1.5f, .28867513f, -2.44948974f, -3.5f, 4.33012702f},
                        actual.get(0).toFloatArray(), 1e-5f, provider);
                assertArrayEquals(new float[]{3.26374902f, 4.45025144f, 1.03862330f, .18797586f, -4.34303221f, 2.35949197f},
                        actual.get(1).toFloatArray(), 1e-5f, provider);
                assertArrayEquals(input, actual.get(2).toFloatArray(), 1e-5f, provider);
                assertArrayEquals(input, actual.get(3).toFloatArray(), 1e-5f, provider);
            }
        }
        assertThrows(IllegalArgumentException.class, () -> TrigonometricTransforms.dctn(signal, Type.I, Normalization.BACKWARD));
        assertThrows(IllegalArgumentException.class, () -> TrigonometricTransforms.dstn(signal, Type.II, Normalization.ORTHO, 1, -2));
    }

    @Test void defaultTransformsAndSineTypeOneHandleASingleSample() {
        var shape = Shape.of(1);
        var sample = Tensor.input(DataType.FLOAT64, shape);
        var dct = TrigonometricTransforms.dct(sample);
        var dst = TrigonometricTransforms.dst(sample);
        var dstOne = TrigonometricTransforms.dst(sample, 0, Type.I, Normalization.ORTHO);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var actual = Execution.on(runtime).compute(List.of(dct, dst, dstOne, TrigonometricTransforms.idct(dct),
                    TrigonometricTransforms.idst(dst)), Map.of(sample, HostValue.doubles(shape, 3)));
            assertEquals(6, actual.get(0).toDoubleArray()[0], 1e-12);
            assertEquals(6, actual.get(1).toDoubleArray()[0], 1e-12);
            for (int i = 2; i < actual.size(); i++) assertEquals(3, actual.get(i).toDoubleArray()[0], 1e-12);
        }
    }

    private static double[] divide(double[] values, double scale) {
        return Arrays.stream(values).map(value -> value / scale).toArray();
    }
}
