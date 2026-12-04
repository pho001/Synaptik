package io.github.pho001.synaptik.tensor;

import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.ops.CreationOps;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

class GradientsTest {
    @Test
    void snapshotsIdentityBindingsAndRetainsTheOutputEvenForConstantDerivatives() {
        Tensor x = scalar();
        Tensor equalDescriptor = scalar();
        Tensor output = x.add(equalDescriptor);
        Tensor seed = CreationOps.onesLike(output);
        Tensor dx = CreationOps.onesLike(x);
        Tensor other = CreationOps.zerosLike(equalDescriptor);
        var source = new IdentityHashMap<Tensor, Tensor>();
        source.put(output, seed);
        source.put(x, dx);
        source.put(equalDescriptor, other);
        var gradients = new Gradients(output, source);
        source.clear();

        assertSame(output, gradients.output());
        assertSame(seed, gradients.get(output));
        assertSame(dx, gradients.get(x));
        assertSame(other, gradients.get(equalDescriptor));
        assertEquals(3, gradients.asMap().size());
        assertThrows(UnsupportedOperationException.class, () -> gradients.asMap().clear());
        assertThrows(UnsupportedOperationException.class, () -> gradients.asMap().put(x, other));
        assertThrows(UnsupportedOperationException.class,
                () -> gradients.asMap().entrySet().iterator().next().setValue(other));
    }

    @Test
    void disconnectedQueriesConstructTypedZerosWithoutChangingTheSnapshot() {
        Tensor output = scalar();
        var gradients = new Gradients(output, Map.of(output, CreationOps.onesLike(output)));
        for (Shape shape : List.of(Shape.scalar(), Shape.of(0, 3), Shape.of(Long.MAX_VALUE, 2),
                Shape.ofDimensions(new DynamicDimension("N"), new StaticDimension(3)))) {
            Tensor disconnected = Tensor.input(DataType.FLOAT16, shape);
            Tensor zero = gradients.get(disconnected);

            assertEquals(disconnected.descriptor(), zero.descriptor());
            assertSame(shape, zero.descriptor().shape());
            assertEquals(new Operation.Full(shape, ScalarValue.zero(DataType.FLOAT16)),
                    zero.provenance().orElseThrow().producer().operation());
            assertFalse(gradients.asMap().containsKey(disconnected));
        }
        assertEquals(1, gradients.asMap().size());
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"INT32", "INT64", "BOOL"})
    void rejectsDiscreteRootsAndTargets(DataType type) {
        Tensor output = scalar();
        Tensor discrete = Tensor.input(type, Shape.scalar());
        var gradients = new Gradients(output, Map.of(output, CreationOps.onesLike(output)));

        assertThrows(IllegalArgumentException.class, () -> new Gradients(discrete, Map.of()));
        assertThrows(IllegalArgumentException.class, () -> gradients.get(discrete));
        assertThrows(IllegalArgumentException.class, () -> new Gradients(output,
                Map.of(output, CreationOps.onesLike(output), discrete, CreationOps.zerosLike(discrete))));
    }

    @Test
    void rejectsMissingSeedsAndMismatchedDescriptors() {
        Tensor output = scalar();
        Tensor seed = CreationOps.onesLike(output);
        Tensor vector = Tensor.input(DataType.FLOAT64, Shape.of(2));
        Tensor differentType = Tensor.input(DataType.FLOAT32, Shape.scalar());

        assertThrows(IllegalArgumentException.class, () -> new Gradients(output, Map.of()));
        assertThrows(IllegalArgumentException.class, () -> new Gradients(output, Map.of(output, vector)));
        assertThrows(IllegalArgumentException.class, () -> new Gradients(output, Map.of(output, differentType)));
        assertThrows(IllegalArgumentException.class,
                () -> new Gradients(output, Map.of(output, seed, vector, seed)));
    }

    @Test
    void rejectsNullArgumentsAndBindings() {
        Tensor output = scalar();
        Tensor seed = CreationOps.onesLike(output);
        var gradients = new Gradients(output, Map.of(output, seed));
        var nullTarget = new IdentityHashMap<Tensor, Tensor>();
        nullTarget.put(null, seed);
        var nullDerivative = new IdentityHashMap<Tensor, Tensor>();
        nullDerivative.put(output, null);

        assertThrows(NullPointerException.class, () -> new Gradients(null, Map.of()));
        assertThrows(NullPointerException.class, () -> new Gradients(output, null));
        assertThrows(NullPointerException.class, () -> new Gradients(output, nullTarget));
        assertThrows(NullPointerException.class, () -> new Gradients(output, nullDerivative));
        assertThrows(NullPointerException.class, () -> gradients.get(null));
    }

    private static Tensor scalar() {
        return Tensor.input(DataType.FLOAT64, Shape.scalar());
    }
}
