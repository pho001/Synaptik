package io.github.pho001.synaptik.tensor;

import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.OperationInference;
import io.github.pho001.synaptik.tensor.ops.ReductionOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.*;

/** Adapted numeric SUM and multi-axis cases from the original Model's reduction tests. */
class TensorReductionTest {
    @ParameterizedTest
    @EnumSource(value = DataType.class, names = "BOOL", mode = EnumSource.Mode.EXCLUDE)
    void preservesNumericTypesAndSupportsFullSingleMultiAndEmptyAxes(DataType type) {
        Tensor x = Tensor.input(type, Shape.of(2, 3, 4));
        Tensor all = x.sum();
        Tensor last = x.sum(-1, true);
        Tensor multi = x.sum(new int[] {2, 0}, false);
        Tensor identity = x.sum(new int[0]);

        assertEquals(new TensorDescriptor(type, Shape.scalar()), all.descriptor());
        assertEquals(new Operation.Sum(List.of(0, 1, 2), false), operation(all));
        assertEquals(new TensorDescriptor(type, Shape.of(2, 3, 1)), last.descriptor());
        assertEquals(new Operation.Sum(List.of(2), true), operation(last));
        assertEquals(new TensorDescriptor(type, Shape.of(3)), multi.descriptor());
        assertEquals(new Operation.Sum(List.of(2, 0), false), operation(multi));
        assertEquals(x.descriptor(), identity.descriptor());
        assertNotSame(x, identity);
        for (Tensor value : List.of(all, last, multi, identity)) {
            TensorProducer producer = value.provenance().orElseThrow().producer();
            assertEquals(List.of(x), producer.inputs());
            assertSame(value, producer.output(0));
            assertEquals(List.of(value.descriptor()), OperationInference.infer(producer.operation(), List.of(x.descriptor())));
        }
    }

    @Test
    void normalizesAxesWithoutSortingAndDefensivelyOwnsParameters() {
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(2, 3, 4));
        int[] request = {-1, -3};
        Tensor y = x.sum(request, true);
        request[0] = 1;
        var sum = (Operation.Sum) operation(y);
        var axes = new ArrayList<>(List.of(2, 0));
        var direct = new Operation.Sum(axes, true);
        axes.clear();

        assertEquals(Shape.of(1, 3, 1), y.descriptor().shape());
        assertEquals(List.of(2, 0), sum.axes());
        assertEquals(sum, direct);
        assertEquals(sum.hashCode(), direct.hashCode());
        assertThrows(UnsupportedOperationException.class, () -> sum.axes().clear());
    }

    @Test
    void retainsUnreducedSymbolicDimensionsAndDoesNotCountElements() {
        Dimension n = new DynamicDimension("N");
        Dimension k = DimensionExpressions.addConstant(new DynamicDimension("K"), 2);
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(n, new StaticDimension(3), k));
        Shape reduced = x.sum(1).descriptor().shape();

        assertSame(n, reduced.dimension(0));
        assertSame(k, reduced.dimension(1));
        assertEquals(Shape.scalar(), x.sum().descriptor().shape());
        Tensor huge = Tensor.input(DataType.FLOAT64, Shape.of(Long.MAX_VALUE, 2));
        assertEquals(Shape.scalar(), huge.sum().descriptor().shape());
        assertEquals(Shape.of(1, 2), huge.sum(0, true).descriptor().shape());
        assertEquals(Shape.scalar(), Tensor.input(DataType.INT64, Shape.of(2, 0, 3)).sum().descriptor().shape());
    }

    @Test
    void distinguishesFullAndExplicitEmptyAxesForScalarsAndMatrices() {
        Tensor scalar = Tensor.input(DataType.FLOAT32, Shape.scalar());
        Tensor matrix = Tensor.input(DataType.FLOAT32, Shape.of(2, 3));

        assertEquals(Shape.scalar(), scalar.sum().descriptor().shape());
        assertEquals(Shape.scalar(), scalar.sum(new int[0], true).descriptor().shape());
        assertEquals(Shape.scalar(), matrix.sum().descriptor().shape());
        assertEquals(Shape.of(2, 3), matrix.sum(new int[0]).descriptor().shape());
        assertThrows(IndexOutOfBoundsException.class, () -> scalar.sum(0));
    }

    @ParameterizedTest
    @ValueSource(ints = {-3, 2, Integer.MIN_VALUE, Integer.MAX_VALUE})
    void rejectsOutOfRangeAxes(int axis) {
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(2, 3));
        assertThrows(IndexOutOfBoundsException.class, () -> x.sum(axis));
    }

    @Test
    void rejectsBooleanInputsRepeatedAxesAndInvalidCanonicalParameters() {
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(2, 3));
        Tensor bool = Tensor.input(DataType.BOOL, Shape.scalar());

        assertThrows(IllegalArgumentException.class, bool::sum);
        assertThrows(IllegalArgumentException.class, () -> bool.sum(0));
        assertThrows(IllegalArgumentException.class, () -> bool.sum(new int[0]));
        assertThrows(IllegalArgumentException.class, () -> bool.sumToShape(Shape.scalar()));
        assertThrows(IllegalArgumentException.class, () -> x.sum(new int[] {-1, 1}, false));
        assertThrows(IllegalArgumentException.class, () -> x.sum(new int[] {0, -2}, true));
        assertThrows(IllegalArgumentException.class, () -> new Operation.Sum(List.of(-1), false));
        assertThrows(IllegalArgumentException.class, () -> new Operation.Sum(List.of(1, 1), false));
        assertThrows(NullPointerException.class, () -> new Operation.Sum(Arrays.asList(0, null), false));
        assertThrows(NullPointerException.class, () -> new Operation.Sum(null, false));
        assertThrows(NullPointerException.class, () -> x.sum((int[]) null));
        assertThrows(NullPointerException.class, () -> ReductionOps.sum(null));
        assertThrows(IndexOutOfBoundsException.class, () -> OperationInference.infer(
                new Operation.Sum(List.of(2), false), List.of(x.descriptor())));
    }

    private static Operation operation(Tensor tensor) {
        return tensor.provenance().orElseThrow().producer().operation();
    }
}
