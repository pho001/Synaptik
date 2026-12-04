package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.Gradients;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.List;
import java.util.Map;
import java.util.concurrent.Executors;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** End-to-end checks of Tensor.backward() and the symbolic gradient bindings. */
class BackwardTest {
    @Test
    void returnsMatrixBiasAndIntermediateGradients() {
        Tensor x = input(2, 3);
        Tensor bias = input(3);
        Tensor shifted = x.add(bias);
        Tensor loss = shifted.mul(x).sum();
        Gradients gradients = loss.backward();
        var values = Map.of(x, new double[] {1, 2, 3, 4, 5, 6}, bias, new double[] {10, 20, 30});

        assertSame(loss, gradients.output());
        assertArrayEquals(new double[] {12, 24, 36, 18, 30, 42}, evaluate(gradients.get(x), values));
        assertArrayEquals(new double[] {5, 7, 9}, evaluate(gradients.get(bias), values));
        assertArrayEquals(new double[] {1, 2, 3, 4, 5, 6}, evaluate(gradients.get(shifted), values));
        assertArrayEquals(new double[] {1}, evaluate(gradients.get(loss), Map.of()));
        assertSame(gradients.get(x), gradients.get(x));
        assertSame(gradients.get(bias), gradients.asMap().get(bias));
        assertArrayEquals(new double[] {2, 2, 2, 2, 2, 2},
                evaluate(gradients.get(x).sum().backward().get(x), values));
        assertArrayEquals(new double[] {2, 2, 2},
                evaluate(gradients.get(x).sum().backward().get(bias), values));
    }

    @Test
    void propagatesAnExplicitCotangentThroughBroadcasting() {
        var x = input(2, 2);
        var bias = input(2);
        var shifted = x.add(bias);
        var seed = input(2, 2);
        var output = shifted.mul(shifted);
        var gradients = Autograd.vjp(output, seed);
        var values = Map.of(x, new double[]{1, 2, 3, 4}, bias, new double[]{5, 6},
                seed, new double[]{2, -1, 3, 4});
        assertArrayEquals(new double[]{24, -16, 48, 80}, evaluate(gradients.get(x), values));
        assertArrayEquals(new double[]{72, 64}, evaluate(gradients.get(bias), values));
        assertThrows(IllegalArgumentException.class, () -> Autograd.vjp(output, input(4)));
    }

    @Test
    void accumulatesSharedBranchesAndKeepsRepeatedCallsIndependent() {
        Tensor x = input();
        Tensor square = x.mul(x);
        Tensor loss = square.add(square.mul(x));
        Gradients first = loss.backward();
        Gradients second = loss.backward();
        var values = Map.of(x, new double[] {2});

        assertArrayEquals(new double[] {16}, evaluate(first.get(x), values));
        assertArrayEquals(new double[] {3}, evaluate(first.get(square), values));
        assertArrayEquals(new double[] {14}, evaluate(first.get(x).backward().get(x), values));
        assertArrayEquals(evaluate(first.get(x), values), evaluate(second.get(x), values));
        assertNotSame(first, second);
        assertNotSame(first.get(x), second.get(x));
        assertThrows(UnsupportedOperationException.class, () -> first.asMap().clear());
    }

    @Test
    void supportsConcurrentCallsWithoutAccumulatingIntoSharedTensors() throws Exception {
        Tensor x = input();
        Tensor loss = x.mul(x).mul(x);
        try (var executor = Executors.newFixedThreadPool(2)) {
            var left = executor.submit(loss::backward);
            var right = executor.submit(loss::backward);
            Gradients first = left.get();
            Gradients second = right.get();
            assertNotSame(first.get(x), second.get(x));
            assertArrayEquals(new double[] {12}, evaluate(first.get(x), Map.of(x, new double[] {2})));
            assertArrayEquals(new double[] {12}, evaluate(second.get(x), Map.of(x, new double[] {2})));
        }
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"INT32", "INT64", "BOOL"}, mode = EnumSource.Mode.EXCLUDE)
    void preservesFloatingTypesAndAgreesWithTheExplicitEntryPoint(DataType type) {
        Tensor x = Tensor.input(type, Shape.of(2, 2));
        Tensor bias = input(2);
        Tensor loss = x.add(bias).mul(x).sum();
        Gradients gradients = loss.backward();
        var values = Map.of(x, new double[] {1, 2, 3, 4}, bias, new double[] {2, 4});

        assertEquals(x.descriptor(), gradients.get(x).descriptor());
        assertArrayEquals(new double[] {4, 8, 8, 12}, evaluate(gradients.get(x), values));
        assertArrayEquals(evaluate(Autograd.grad(loss, x), values), evaluate(gradients.get(x), values));
        assertArrayEquals(evaluate(Autograd.backward(loss).get(bias), values), evaluate(gradients.get(bias), values));
    }

    @Test
    void constructsSymbolicHugeAndEmptyGradients() {
        Shape symbolic = Shape.ofDimensions(new DynamicDimension("N"), new StaticDimension(3));
        for (Shape shape : List.of(symbolic, Shape.of(Long.MAX_VALUE, 2, 3), Shape.of(0, 3))) {
            Tensor x = Tensor.input(DataType.FLOAT64, shape);
            Tensor bias = input(3);
            Gradients gradients = x.add(bias).mul(x).sum().backward();
            assertEquals(x.descriptor(), gradients.get(x).descriptor());
            assertEquals(bias.descriptor(), gradients.get(bias).descriptor());
            assertEquals(x.descriptor(), gradients.get(x).sum().backward().get(x).descriptor());
            if (shape.equals(Shape.of(0, 3))) {
                var values = Map.of(x, new double[0], bias, new double[] {Double.NaN, 1, 2});
                assertArrayEquals(new double[0], evaluate(gradients.get(x), values));
                assertArrayEquals(new double[] {0, 0, 0}, evaluate(gradients.get(bias), values));
            }
        }
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"INT32", "INT64", "BOOL"})
    void stopsAtDiscreteBoundariesAndReturnsZerosForOtherTargets(DataType discreteType) {
        Tensor x = input(2, 3);
        Tensor discrete = x.cast(discreteType);
        Tensor restored = discrete.cast(DataType.FLOAT64);
        Tensor unrelated = Tensor.input(DataType.FLOAT32, Shape.of(3));
        Gradients gradients = restored.sum().backward();

        assertFalse(gradients.asMap().containsKey(x));
        assertFalse(gradients.asMap().containsKey(discrete));
        assertTrue(gradients.asMap().containsKey(restored));
        assertArrayEquals(new double[] {0, 0, 0, 0, 0, 0}, evaluate(gradients.get(x), Map.of()));
        assertArrayEquals(new double[] {0, 0, 0}, evaluate(gradients.get(unrelated), Map.of()));
        assertEquals(unrelated.descriptor(), gradients.get(unrelated).descriptor());
        assertFalse(gradients.asMap().containsKey(unrelated));
        assertThrows(IllegalArgumentException.class, () -> gradients.get(discrete));
    }

    @Test
    void validatesRootsInFluentAndExplicitEntryPoints() {
        for (Tensor invalid : List.of(input(1), Tensor.input(DataType.BOOL, Shape.scalar()))) {
            assertThrows(IllegalArgumentException.class, invalid::backward);
            assertThrows(IllegalArgumentException.class, () -> Autograd.backward(invalid));
        }
        assertThrows(NullPointerException.class, () -> Autograd.backward(null));
    }

    private static Tensor input(long... dimensions) {
        return Tensor.input(DataType.FLOAT64, Shape.of(dimensions));
    }

    private static double[] evaluate(Tensor tensor, Map<Tensor, double[]> values) {
        return TensorEvaluator.evaluate(tensor, values);
    }
}
