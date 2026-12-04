package io.github.pho001.synaptik.graph.specialization;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.*;
import org.junit.jupiter.api.Test;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import static org.junit.jupiter.api.Assertions.*;

class ShapeInferenceTest {
    @Test void infersSharedNamedAndIdentityDimensionsAndPreservesFixedBindings() {
        var n = new DynamicDimension("N");
        var bounded = DimensionExpressions.unknown(1, Optional.of(n));
        var fixed = new DynamicDimension("fixed");
        var symbolic = List.of(descriptor(Shape.ofDimensions(n, bounded)), descriptor(Shape.ofDimensions(bounded)));
        var actual = List.of(descriptor(Shape.of(5, 3)), descriptor(Shape.of(3)));
        var result = ShapeBindings.infer(symbolic, actual, new ShapeBindings(Map.of(fixed, 7L)));
        assertEquals(Map.of(n, 5L, bounded, 3L, fixed, 7L), result.dimensions());
        assertThrows(IllegalArgumentException.class, () -> ShapeBindings.infer(symbolic,
                List.of(descriptor(Shape.of(5, 3)), descriptor(Shape.of(4))), ShapeBindings.empty()));
        assertThrows(IllegalArgumentException.class, () -> ShapeBindings.infer(symbolic,
                List.of(descriptor(Shape.of(2, 3)), descriptor(Shape.of(3))), ShapeBindings.empty()));
        assertThrows(IllegalArgumentException.class, () -> ShapeBindings.infer(symbolic, actual, new ShapeBindings(Map.of(n, 6L))));
    }

    @Test void solvesSingleUnknownLinearProductsAndExactPowersWithoutGuessingAmbiguity() {
        var n = new DynamicDimension("N");
        var m = new DynamicDimension("M");
        var linear = DimensionExpressions.addConstant(DimensionExpressions.multiply(n, 3), -2);
        assertEquals(5L, infer(linear, 13).dimensions().get(n));
        assertEquals(7L, infer(DimensionExpressions.multiply(n, n), 49).dimensions().get(n));
        assertThrows(IllegalArgumentException.class, () -> infer(DimensionExpressions.multiply(n, n), 48));
        assertThrows(IllegalArgumentException.class, () -> infer(DimensionExpressions.floorDivide(n, 2), 3));
        assertThrows(IllegalArgumentException.class, () -> infer(DimensionExpressions.multiply(n, m), 12));
        var result = ShapeBindings.infer(List.of(descriptor(Shape.ofDimensions(DimensionExpressions.multiply(n, m)))),
                List.of(descriptor(Shape.of(12))), new ShapeBindings(Map.of(m, 3L)));
        assertEquals(4L, result.dimensions().get(n));
        var bounded = DimensionExpressions.unknown(7, Optional.of(new StaticDimension(7)));
        assertEquals(7L, infer(DimensionExpressions.floorDivide(bounded, 2), 3).dimensions().get(bounded));
    }

    @Test void intersectsAmbiguousSingleUnknownConstraintsAndHonorsNonnegativeSubexpressions() {
        var n = new DynamicDimension("N");
        var half = DimensionExpressions.floorDivide(n, 2);
        var third = DimensionExpressions.floorDivide(n, 3);
        var result = ShapeBindings.infer(List.of(descriptor(Shape.ofDimensions(half, third))),
                List.of(descriptor(Shape.of(1, 1))), ShapeBindings.empty());
        assertEquals(3L, result.dimensions().get(n));
        var shifted = DimensionExpressions.addConstant(n, -4);
        assertEquals(5L, infer(DimensionExpressions.multiply(shifted, shifted), 1).dimensions().get(n));
        var square = DimensionExpressions.multiply(n, n);
        assertThrows(ArithmeticException.class, () -> infer(DimensionExpressions.floorDivide(square, 2),
                8_000_000_000_000_000_000L));
    }

    @Test void intersectsClampedPlateausAndChecksIntermediateExtentValidity() {
        var n = new DynamicDimension("N");
        var shifted = DimensionExpressions.clampedShift(DimensionExpressions.addConstant(n, -4), -3);
        assertEquals(Map.of(n, 9L), infer(shifted, 2).dimensions());
        assertThrows(IllegalArgumentException.class, () -> infer(shifted, 0));

        var symbolic = List.of(descriptor(Shape.ofDimensions(shifted, DimensionExpressions.floorDivide(n, 7))));
        assertEquals(Map.of(n, 7L), ShapeBindings.infer(symbolic,
                List.of(descriptor(Shape.of(0, 1))), ShapeBindings.empty()).dimensions());
        assertThrows(IllegalArgumentException.class, () -> ShapeBindings.infer(symbolic,
                List.of(descriptor(Shape.of(0, 2))), ShapeBindings.empty()));
        var belowDomain = List.of(descriptor(Shape.ofDimensions(shifted, DimensionExpressions.floorDivide(n, 4))));
        assertThrows(IllegalArgumentException.class, () -> ShapeBindings.infer(belowDomain,
                List.of(descriptor(Shape.of(0, 0))), ShapeBindings.empty()));

        var square = DimensionExpressions.multiply(n, n);
        var wideOffset = DimensionExpressions.clampedShift(square, -Long.MAX_VALUE);
        // The mathematical solution is n = 3_037_000_500, but n squared is not a legal extent.
        assertThrows(ArithmeticException.class, () -> infer(wideOffset, 145_474_193L));
        assertThrows(IllegalArgumentException.class, () -> infer(DimensionExpressions.clampedShift(n, Long.MIN_VALUE), 1));
    }

    @Test void validatesPiecewiseBroadcastAfterIndependentInferenceButDoesNotInvertIt() {
        var n = new DynamicDimension("N");
        var m = new DynamicDimension("M");
        var axis = DimensionExpressions.broadcast(n, new StaticDimension(0));
        assertThrows(IllegalArgumentException.class, () -> infer(axis, 0));

        var shifted = DimensionExpressions.addConstant(n, 1);
        var symbolic = List.of(descriptor(Shape.ofDimensions(axis, shifted)));
        var result = ShapeBindings.infer(symbolic, List.of(descriptor(Shape.of(0, 2))), ShapeBindings.empty());
        assertEquals(Map.of(n, 1L), result.dimensions());
        assertThrows(IllegalArgumentException.class, () -> ShapeBindings.infer(symbolic,
                List.of(descriptor(Shape.of(0, 3))), ShapeBindings.empty()));

        var sum = DimensionExpressions.add(axis, m);
        var nested = List.of(descriptor(Shape.ofDimensions(sum, shifted)));
        var derived = ShapeBindings.infer(nested, List.of(descriptor(Shape.of(7, 2))), ShapeBindings.empty());
        assertEquals(Map.of(n, 1L, m, 7L), derived.dimensions());
    }

    @Test void checksExactQuotientEqualityAndRangeAfterInferenceRatherThanInvertingThem() {
        var n = new DynamicDimension("N");
        var two = new StaticDimension(2);
        var quotient = DimensionExpressions.exactDivide(n, two);
        var equality = DimensionExpressions.equalityCheck(n, new StaticDimension(6));
        var range = DimensionExpressions.rangeLength(two, 0, n, 0, 3);
        assertThrows(IllegalArgumentException.class, () -> infer(quotient, 3));
        assertThrows(IllegalArgumentException.class, () -> infer(equality, 0));
        assertThrows(IllegalArgumentException.class, () -> infer(range, 2));

        var shifted = DimensionExpressions.addConstant(n, 1);
        var symbolic = List.of(descriptor(Shape.ofDimensions(quotient, equality, range, shifted)));
        assertEquals(Map.of(n, 6L), ShapeBindings.infer(symbolic,
                List.of(descriptor(Shape.of(3, 0, 2, 7))), ShapeBindings.empty()).dimensions());
        var partial = new ShapeBindings(Map.of(equality, 0L));
        assertThrows(IllegalArgumentException.class, () -> ShapeBindings.infer(symbolic,
                List.of(descriptor(Shape.of(4, 0, 2, 9))), partial));
    }

    @Test void rejectsNonconcreteInputsWrongDtypesRanksAndStaticExtents() {
        var symbolic = List.of(descriptor(Shape.ofDimensions(new DynamicDimension("N"), new StaticDimension(2))));
        assertThrows(IllegalArgumentException.class, () -> ShapeBindings.infer(symbolic, symbolic, ShapeBindings.empty()));
        assertThrows(IllegalArgumentException.class, () -> ShapeBindings.infer(symbolic,
                List.of(new TensorDescriptor(DataType.FLOAT32, Shape.of(3, 2))), ShapeBindings.empty()));
        assertThrows(IllegalArgumentException.class, () -> ShapeBindings.infer(symbolic,
                List.of(descriptor(Shape.of(3))), ShapeBindings.empty()));
        assertThrows(IllegalArgumentException.class, () -> ShapeBindings.infer(symbolic,
                List.of(descriptor(Shape.of(3, 4))), ShapeBindings.empty()));
    }

    private static ShapeBindings infer(Dimension dimension, long extent) {
        return ShapeBindings.infer(List.of(descriptor(Shape.ofDimensions(dimension))),
                List.of(descriptor(Shape.of(extent))), ShapeBindings.empty());
    }
    private static TensorDescriptor descriptor(Shape shape) { return new TensorDescriptor(DataType.FLOAT64, shape); }
}
