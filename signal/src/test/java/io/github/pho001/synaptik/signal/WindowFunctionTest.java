package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class WindowFunctionTest {
    @Test void kaiserAndFlatTopMatchReferenceWeights() {
        var kaiser = WindowFunction.kaiser(8.6);
        var flatTop = WindowFunction.FLAT_TOP;
        var values = List.of(kaiser.samples(5, false), kaiser.samples(4, true),
                WindowFunction.kaiser(50).samples(5, false), flatTop.samples(5, false),
                WindowFunction.kaiser(0).samples(3, false), flatTop.samples(1, true));
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var actual = Execution.on(runtime).compute(values, Map.of());
                // Kaiser reference values from NumPy i0 at the symmetric coordinates −1, −0.5, 0, 0.5, 1.
                double edge = 0.0013325139979024198;
                double shoulder = 0.34039362244018856;
                assertArrayEquals(new double[]{edge, shoulder, 1, shoulder, edge}, actual.get(0).toDoubleArray(), 1e-13);
                assertArrayEquals(new double[]{edge, shoulder, 1, shoulder}, actual.get(1).toDoubleArray(), 1e-13);
                assertEquals(0.0013249058037932944, actual.get(2).toDoubleArray()[1], 1e-13);
                assertArrayEquals(new double[]{-0.000421051, -0.05473684, 1.000000003, -0.05473684, -0.000421051},
                        actual.get(3).toDoubleArray(), 1e-13);
                assertArrayEquals(new double[]{1, 1, 1}, actual.get(4).toDoubleArray());
                assertArrayEquals(new double[]{1}, actual.get(5).toDoubleArray());
            }
        }
        assertThrows(IllegalArgumentException.class, () -> WindowFunction.kaiser(-1));
        assertThrows(IllegalArgumentException.class, () -> WindowFunction.kaiser(Double.NaN));
    }
}
