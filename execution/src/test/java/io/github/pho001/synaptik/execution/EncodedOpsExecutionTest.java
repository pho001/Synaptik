package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation.CastRounding;
import io.github.pho001.synaptik.tensor.ops.EncodedOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;

class EncodedOpsExecutionTest {
    @Test void unsignedMeanAndPowerKeepTheBitsThatDoNotFitInSignedOrFloatingArithmetic() {
        var input = Tensor.input(DataType.INT64, Shape.of(4));
        var values = EncodedOps.cast(input, EncodedDataType.UINT64, null, true, CastRounding.UP);
        var mean = EncodedOps.unsignedMean(values, Tensor.scalar(ScalarValue.int64(4)), Tensor::sum);
        var power = EncodedOps.unsignedPower(Tensor.scalar(ScalarValue.float64(-1)), values);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var outputs = Execution.on(runtime).compute(List.of(mean, power), Map.of(input,
                        HostValue.longs(Shape.of(4), -1, -2, Long.MAX_VALUE, Long.MIN_VALUE)));
                // floor(((2^64-1)+(2^64-2)+(2^63-1)+2^63)/4) = 3*2^62-1.
                assertArrayEquals(new long[]{0xbfffffffffffffffL}, outputs.getFirst().toLongArray(), provider);
                assertArrayEquals(new double[]{-1, 1, -1, 1}, outputs.getLast().toDoubleArray(), provider);
            }
        }
    }
}
