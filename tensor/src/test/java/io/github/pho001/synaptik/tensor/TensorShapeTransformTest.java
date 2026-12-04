package io.github.pho001.synaptik.tensor;

import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.OperationInference;
import io.github.pho001.synaptik.tensor.ops.ReductionOps;
import io.github.pho001.synaptik.tensor.ops.TransformOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.List;
import java.util.Optional;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import static org.junit.jupiter.api.Assertions.*;

/** Logical cases adapted from the original reshape, expand, rank-editing and sumToShape tests. */
class TensorShapeTransformTest {
    @ParameterizedTest
    @EnumSource(DataType.class)
    void preservesAllTypesAndCanonicalOutputsForLogicalTransforms(DataType type) {
        Tensor x = Tensor.input(type, Shape.of(1, 3));
        Shape target = Shape.of(2, 4, 3);
        Tensor expanded = x.expand(target);
        Tensor reshaped = x.reshape(3, 1);
        Tensor inserted = x.expandDims(-1);
        Tensor squeezed = x.squeeze(0);

        assertSame(target, expanded.descriptor().shape());
        assertEquals(new Operation.Expand(target), operation(expanded));
        assertEquals(Shape.of(3, 1), reshaped.descriptor().shape());
        assertEquals(Shape.of(1, 3, 1), inserted.descriptor().shape());
        assertEquals(new Operation.ExpandDims(2), operation(inserted));
        assertEquals(Shape.of(3), squeezed.descriptor().shape());
        for (Tensor value : List.of(expanded, reshaped, inserted, squeezed)) {
            var producer = value.provenance().orElseThrow().producer();
            assertSame(type, value.descriptor().dataType());
            assertEquals(List.of(x), producer.inputs());
            assertSame(value, producer.output(0));
            assertEquals(List.of(value.descriptor()), OperationInference.infer(producer.operation(), List.of(x.descriptor())));
        }
    }

    @Test
    void resolvesOneReshapeSentinelWithoutRetainingOrMutatingArrays() {
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(2, 3, 4));
        long[] request = {3, -1, 2};
        Tensor middle = x.reshape(request);

        assertArrayEquals(new long[] {3, -1, 2}, request);
        request[0] = 99;
        assertEquals(Shape.of(3, 4, 2), middle.descriptor().shape());
        assertEquals(Shape.of(4, 3, 2), x.reshape(-1, 3, 2).descriptor().shape());
        assertEquals(Shape.of(2, 3, 4), x.reshape(2, 3, -1).descriptor().shape());
        assertEquals(Shape.scalar(), Tensor.input(DataType.INT64, Shape.of(1)).reshape().descriptor().shape());
    }

    @Test
    void handlesZerosOverflowAndAmbiguousOrInvalidReshapeRequests() {
        Tensor empty = Tensor.input(DataType.INT32, Shape.of(0, 3));
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(2, 3));

        assertEquals(Shape.of(0, 2), empty.reshape(-1, 2).descriptor().shape());
        assertThrows(IllegalArgumentException.class, () -> empty.reshape(0, -1));
        assertThrows(IllegalArgumentException.class, () -> empty.reshape(Long.MAX_VALUE, 2, 0, -1));
        assertThrows(IllegalArgumentException.class, () -> x.reshape(-2, -1, -1));
        assertThrows(IllegalArgumentException.class, () -> x.reshape(-1, 6, -1));
        assertThrows(IllegalArgumentException.class, () -> x.reshape(4, -1));
        assertThrows(IllegalArgumentException.class, () -> x.reshape(Shape.of(5)));
        Tensor huge = Tensor.input(DataType.FLOAT32, Shape.of(Long.MAX_VALUE, 2));
        assertThrows(ArithmeticException.class, () -> huge.reshape(Shape.of(2, Long.MAX_VALUE)));
        Tensor hugeEmpty = Tensor.input(DataType.FLOAT32, Shape.of(Long.MAX_VALUE, 2, 0));
        assertEquals(Shape.of(0, 1), hugeEmpty.reshape(0, 1).descriptor().shape());
    }

    @Test
    void validatesDirectionalStaticExpansionAndReverseSumIncludingZeros() {
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(1, 3));
        long[] request = {2, 0, 3};
        Tensor expanded = x.expand(request);
        request[1] = 99;

        assertEquals(Shape.of(2, 0, 3), expanded.descriptor().shape());
        assertEquals(Shape.of(1, 3), expanded.sumToShape(Shape.of(1, 3)).descriptor().shape());
        assertEquals(Shape.of(3), expanded.sumToShape(Shape.of(3)).descriptor().shape());
        assertEquals(Shape.scalar(), expanded.sumToShape(Shape.scalar()).descriptor().shape());
        assertEquals(Shape.of(2, 0, 4), Tensor.input(DataType.FLOAT32, Shape.scalar()).expand(2, 0, 4).descriptor().shape());
        assertThrows(IllegalArgumentException.class, () -> x.expand(3));
        assertThrows(IllegalArgumentException.class, () -> x.expand(-1, 3));
        assertThrows(IllegalArgumentException.class, () -> expanded.expand(2, 1, 3));
        assertThrows(IllegalArgumentException.class, () -> x.sumToShape(Shape.of(2, 1, 3)));
        assertThrows(IllegalArgumentException.class, () -> Tensor.input(DataType.FLOAT32, Shape.of(2)).sumToShape(Shape.of(0)));
        assertThrows(IllegalArgumentException.class, () -> Tensor.input(DataType.FLOAT32, Shape.of(2, 3)).expand(1, 3));
    }

    @Test
    void preservesTargetsAndDefersUnresolvedCompatibilityAsInTheOriginalModel() {
        Dimension named = new DynamicDimension("N");
        Dimension expression = DimensionExpressions.addConstant(new DynamicDimension("K"), 2);
        Dimension unknown = DimensionExpressions.unknown(0, Optional.empty());
        Shape unresolved = Shape.ofDimensions(named, new StaticDimension(3));
        Tensor dynamic = Tensor.input(DataType.FLOAT64, unresolved);
        Tensor known = Tensor.input(DataType.FLOAT64, Shape.of(4, 3));

        for (Dimension dimension : List.of(new DynamicDimension("M"), expression, unknown, new StaticDimension(7))) {
            Shape target = Shape.ofDimensions(dimension, new StaticDimension(3));
            assertSame(target, dynamic.expand(target).descriptor().shape());
            assertSame(target, dynamic.sumToShape(target).descriptor().shape());
            assertSame(target, dynamic.reshape(target).descriptor().shape());
        }
        assertSame(unresolved, known.expand(unresolved).descriptor().shape());
        assertSame(unresolved, known.sumToShape(unresolved).descriptor().shape());
        assertSame(unresolved, known.reshape(unresolved).descriptor().shape());
        assertThrows(IllegalArgumentException.class, () -> dynamic.reshape(-1, 3));
        assertThrows(IllegalArgumentException.class, () -> dynamic.squeeze(0));
    }

    @Test
    void editsAxesWithoutCountingElementsAndRequiresProvenSingletonsForSqueeze() {
        Tensor huge = Tensor.input(DataType.FLOAT64, Shape.of(Long.MAX_VALUE, 2));
        for (int axis : new int[] {0, 1, 2, -1, -2, -3}) {
            Tensor inserted = huge.expandDims(axis);
            int normalized = ((Operation.ExpandDims) operation(inserted)).axis();
            assertEquals(huge.descriptor(), inserted.squeeze(normalized).descriptor());
        }
        assertEquals(Shape.of(1), Tensor.input(DataType.BOOL, Shape.scalar()).expandDims(-1).descriptor().shape());
        assertThrows(IllegalArgumentException.class, () -> huge.squeeze(0));
        assertThrows(IllegalArgumentException.class, () -> Tensor.input(DataType.FLOAT32, Shape.of(0)).squeeze(0));
        for (int invalid : new int[] {-4, 3, Integer.MIN_VALUE, Integer.MAX_VALUE}) {
            assertThrows(IndexOutOfBoundsException.class, () -> huge.expandDims(invalid));
        }
    }

    @Test
    void keepsEqualShapeOperationsExplicitAndRejectsNullTargetsAndInvalidArities() {
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(2, 3));
        for (Tensor value : List.of(x.reshape(x.descriptor().shape()), x.expand(x.descriptor().shape()),
                x.sumToShape(x.descriptor().shape()))) {
            assertNotSame(x, value);
            assertSame(x, value.provenance().orElseThrow().producer().inputs().getFirst());
        }
        for (Operation operation : List.of(new Operation.Sum(List.of(1), false),
                new Operation.Reshape(Shape.of(6)), new Operation.Expand(Shape.of(2, 3)),
                new Operation.SumToShape(Shape.of(3)), new Operation.ExpandDims(0), new Operation.Squeeze(0))) {
            assertThrows(IllegalArgumentException.class, () -> OperationInference.infer(operation, List.of()));
            assertThrows(IllegalArgumentException.class, () -> OperationInference.infer(operation, List.of(x.descriptor(), x.descriptor())));
        }
        assertThrows(NullPointerException.class, () -> x.reshape((Shape) null));
        assertThrows(NullPointerException.class, () -> x.reshape((long[]) null));
        assertThrows(NullPointerException.class, () -> x.expand((Shape) null));
        assertThrows(NullPointerException.class, () -> x.expand((long[]) null));
        assertThrows(NullPointerException.class, () -> x.sumToShape(null));
        assertThrows(NullPointerException.class, () -> TransformOps.reshape(null, Shape.scalar()));
        assertThrows(NullPointerException.class, () -> TransformOps.expand(null, Shape.scalar()));
        assertThrows(NullPointerException.class, () -> ReductionOps.sumToShape(null, Shape.scalar()));
        assertThrows(IllegalArgumentException.class, () -> new Operation.ExpandDims(-1));
        assertThrows(IllegalArgumentException.class, () -> new Operation.Squeeze(-1));
    }

    private static Operation operation(Tensor tensor) {
        return tensor.provenance().orElseThrow().producer().operation();
    }
}
