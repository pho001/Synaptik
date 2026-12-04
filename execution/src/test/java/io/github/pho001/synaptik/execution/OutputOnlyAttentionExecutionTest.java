package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.NeuralOperation;
import io.github.pho001.synaptik.tensor.operation.ScaledDotProductAttentionParameters;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class OutputOnlyAttentionExecutionTest {
    @Test void explicitlyOutputOnlyPrimitiveStillHasMathematicalQueryKeyAndValueGradients() {
        Tensor q = Tensor.input(new TensorDescriptor(DataType.FLOAT64, Shape.of(1, 1)));
        Tensor k = Tensor.input(new TensorDescriptor(DataType.FLOAT64, Shape.of(2, 1)));
        Tensor v = Tensor.input(new TensorDescriptor(DataType.FLOAT64, Shape.of(2, 1)));
        Tensor output = new TensorProducer(new NeuralOperation.ScaledDotProductAttention(
                new ScaledDotProductAttentionParameters(Optional.empty(), false), false), List.of(q, k, v)).output(0);
        try (var runtime = XlaBackend.open()) {
            var result = Execution.on(runtime).backward(output.sum(), List.of(q, k, v), Map.of(
                    q, HostValue.doubles(Shape.of(1, 1), 1),
                    k, HostValue.doubles(Shape.of(2, 1), 0, Math.log(3)),
                    v, HostValue.doubles(Shape.of(2, 1), 2, 6)));
            assertEquals(5, result.objective().toDoubleArray()[0], 1e-12);
            assertArrayEquals(new double[]{.75 * Math.log(3)}, result.gradients().get(0).toDoubleArray(), 1e-12);
            assertArrayEquals(new double[]{-.75, .75}, result.gradients().get(1).toDoubleArray(), 1e-12);
            assertArrayEquals(new double[]{.25, .75}, result.gradients().get(2).toDoubleArray(), 1e-12);
        }
    }
}
