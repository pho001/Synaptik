package io.github.pho001.synaptik.graph.specialization;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.ShapeBroadcast;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import org.junit.jupiter.api.Test;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.*;

class ShapeBindingsTest {
    private static final Dimension N = new DynamicDimension("N");
    private static final Dimension M = new DynamicDimension("M");

    @Test void snapshotsExplicitBindingsAndUsesNamedDimensionEquality() {
        var source = new HashMap<Dimension, Long>();
        source.put(new DynamicDimension(" N "), 7L);
        var bindings = new ShapeBindings(source);
        source.put(N, 9L);
        assertEquals(7L, bindings.dimensions().get(N));
        assertThrows(UnsupportedOperationException.class, () -> bindings.dimensions().put(M, 1L));
        assertEquals(Shape.of(7), specialize(Shape.ofDimensions(N), bindings));
        assertTrue(ShapeBindings.empty().dimensions().isEmpty());
        assertThrows(IllegalArgumentException.class, () -> new ShapeBindings(Map.of(N, -1L)));
        assertThrows(NullPointerException.class, () -> new ShapeBindings(null));
        assertThrows(IllegalArgumentException.class,
                () -> new ShapeBindings(Map.of(new StaticDimension(3), 4L)));
    }

    @Test void evaluatesAllExactExpressionFormsWithoutIntermediateOverflow() {
        Dimension sum = DimensionExpressions.addConstant(DimensionExpressions.multiply(N, 2), -3);
        Dimension product = DimensionExpressions.multiply(DimensionExpressions.multiply(N, M), N);
        Dimension floor = DimensionExpressions.floorDivide(sum, 4);
        Dimension ceiling = DimensionExpressions.ceilingDivide(sum, 4);
        assertEquals(Shape.of(7, 75, 1, 2), specialize(
                Shape.ofDimensions(sum, product, floor, ceiling), new ShapeBindings(Map.of(N, 5L, M, 3L))));

        Dimension cancellation = DimensionExpressions.addConstant(DimensionExpressions.multiply(N, 2), -Long.MAX_VALUE);
        assertEquals(Shape.of(Long.MAX_VALUE), specialize(Shape.ofDimensions(cancellation),
                new ShapeBindings(Map.of(N, Long.MAX_VALUE))));
        assertEquals(Shape.of(Long.MAX_VALUE / 2 + 1), specialize(
                Shape.ofDimensions(DimensionExpressions.ceilingDivide(N, 2)),
                new ShapeBindings(Map.of(N, Long.MAX_VALUE))));
    }

    @Test void zeroProductsAnnihilateHugeAndUnboundFactorsWithoutGuessingThoseFactors() {
        Dimension square = DimensionExpressions.multiply(N, N);
        Dimension product = DimensionExpressions.multiply(DimensionExpressions.multiply(square, M),
                new DynamicDimension("unbound"));
        assertEquals(Shape.of(0), specialize(Shape.ofDimensions(product),
                new ShapeBindings(Map.of(N, Long.MAX_VALUE, M, 0L))));
        assertEquals(Shape.of(Long.MAX_VALUE, Long.MAX_VALUE, 0), specialize(
                Shape.ofDimensions(N, N, M), new ShapeBindings(Map.of(N, Long.MAX_VALUE, M, 0L))));
        assertThrows(IllegalArgumentException.class, () -> specialize(
                Shape.ofDimensions(product, new DynamicDimension("unbound")),
                new ShapeBindings(Map.of(N, Long.MAX_VALUE, M, 0L))));
    }

    @Test void rejectsOverflowNegativeResultsAndUnboundSymbolsBeforeEmission() {
        assertThrows(ArithmeticException.class, () -> specialize(
                Shape.ofDimensions(DimensionExpressions.multiply(N, N)),
                new ShapeBindings(Map.of(N, Long.MAX_VALUE))));
        assertThrows(ArithmeticException.class, () -> specialize(Shape.ofDimensions(N, M),
                new ShapeBindings(Map.of(N, Long.MAX_VALUE, M, 2L))));
        assertThrows(IllegalArgumentException.class, () -> specialize(
                Shape.ofDimensions(DimensionExpressions.addConstant(N, -4)), new ShapeBindings(Map.of(N, 3L))));
        var failure = assertThrows(IllegalArgumentException.class,
                () -> specialize(Shape.ofDimensions(N), ShapeBindings.empty()));
        assertTrue(failure.getMessage().contains("N"));
    }

    @Test void explicitExpressionBindingsCannotOverrideDerivableAlgebra() {
        Dimension expression = DimensionExpressions.addConstant(N, 2);
        assertEquals(Shape.of(5), specialize(Shape.ofDimensions(expression), new ShapeBindings(Map.of(expression, 5L))));
        assertEquals(Shape.of(5), specialize(Shape.ofDimensions(expression), new ShapeBindings(Map.of(N, 3L, expression, 5L))));
        assertThrows(IllegalArgumentException.class, () -> new ShapeBindings(Map.of(N, 3L, expression, 6L)));
        assertThrows(IllegalArgumentException.class, () -> new ShapeBindings(Map.of(expression, 1L)));
        assertThrows(IllegalArgumentException.class,
                () -> new ShapeBindings(Map.of(DimensionExpressions.multiply(N, 2), 3L)));
        assertThrows(IllegalArgumentException.class, () -> new ShapeBindings(
                Map.of(DimensionExpressions.floorDivide(N, 2), Long.MAX_VALUE)));
        Dimension product = DimensionExpressions.multiply(N, M);
        assertThrows(IllegalArgumentException.class, () -> new ShapeBindings(Map.of(N, 0L, product, 1L)));
        Dimension square = DimensionExpressions.multiply(N, N);
        assertThrows(IllegalArgumentException.class, () -> new ShapeBindings(Map.of(square, 3L)));
        assertEquals(Shape.of(9), specialize(Shape.ofDimensions(square), new ShapeBindings(Map.of(square, 9L))));
        Dimension bounded = DimensionExpressions.unknown(0, Optional.of(new StaticDimension(2)));
        assertThrows(IllegalArgumentException.class,
                () -> new ShapeBindings(Map.of(DimensionExpressions.addConstant(bounded, 1), 4L)));
        assertThrows(IllegalArgumentException.class,
                () -> new ShapeBindings(Map.of(DimensionExpressions.multiply(bounded, bounded), 9L)));
    }

    @Test void observedExtentsDoNotBindTheirUnobservedOperands() {
        var width = DimensionExpressions.multiply(N, 2);
        var symbolic = List.of(new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(width)));
        var actual = List.of(new TensorDescriptor(DataType.FLOAT32, Shape.of(8)));
        assertEquals(Map.of(N, 4L), ShapeBindings.infer(symbolic, actual, ShapeBindings.empty()).dimensions());
        assertEquals(Map.of(width, 8L), ShapeBindings.inferResults(symbolic, actual, ShapeBindings.empty()).dimensions());
        assertThrows(IllegalArgumentException.class, () -> ShapeBindings.inferResults(symbolic, actual,
                new ShapeBindings(Map.of(N, 5L))));
    }

    @Test void evaluatesClampedShiftsAndValidatesTheirInputAndExplicitBindings() {
        var expression = DimensionExpressions.clampedShift(N, -3);
        var shape = Shape.ofDimensions(expression);
        assertEquals(Shape.of(0), specialize(shape, new ShapeBindings(Map.of(N, 2L))));
        assertEquals(Shape.of(2), specialize(shape, new ShapeBindings(Map.of(N, 5L))));
        assertEquals(Shape.of(0), specialize(Shape.ofDimensions(DimensionExpressions.clampedShift(N, Long.MIN_VALUE)),
                new ShapeBindings(Map.of(N, Long.MAX_VALUE))));
        assertThrows(IllegalArgumentException.class, () -> new ShapeBindings(Map.of(N, 2L, expression, 1L)));
        assertThrows(IllegalArgumentException.class, () -> new ShapeBindings(Map.of(expression, Long.MAX_VALUE)));
        var bounded = DimensionExpressions.unknown(4, Optional.of(new StaticDimension(7)));
        var boundedShift = DimensionExpressions.clampedShift(bounded, -3);
        assertThrows(IllegalArgumentException.class, () -> new ShapeBindings(Map.of(boundedShift, 0L)));
        assertThrows(IllegalArgumentException.class, () -> new ShapeBindings(Map.of(boundedShift, 5L)));
        var invalidInput = DimensionExpressions.clampedShift(DimensionExpressions.addConstant(N, -4), -3);
        assertThrows(IllegalArgumentException.class, () -> specialize(Shape.ofDimensions(invalidInput),
                new ShapeBindings(Map.of(N, 3L))));
    }

    @Test void resolvesBroadcastAgainstFixedExtentsAndChecksExplicitBindings() {
        var four = new StaticDimension(4);
        var axis = DimensionExpressions.broadcast(N, four);
        var shape = Shape.ofDimensions(axis);
        assertEquals(Shape.of(4), specialize(shape, new ShapeBindings(Map.of(N, 1L))));
        assertEquals(Shape.of(4), specialize(shape, new ShapeBindings(Map.of(N, 4L))));
        assertThrows(IllegalArgumentException.class, () -> specialize(shape, new ShapeBindings(Map.of(N, 0L))));
        assertThrows(IllegalArgumentException.class, () -> new ShapeBindings(Map.of(axis, 3L)));
        assertThrows(IllegalArgumentException.class, () -> new ShapeBindings(Map.of(N, 2L, axis, 4L)));
        assertThrows(IllegalArgumentException.class, () -> new ShapeBindings(
                Map.of(DimensionExpressions.broadcast(N, M), 2L, N, 3L)));
    }

    @Test void exactDivisionAndEqualityValidateExplicitBindingsWhenOperandsBecomeKnown() {
        var quotient = DimensionExpressions.exactDivide(N, M);
        var equality = DimensionExpressions.equalityCheck(N, DimensionExpressions.addConstant(M, 2));
        var shape = Shape.ofDimensions(quotient, DimensionExpressions.add(M, equality));
        assertEquals(Shape.of(2, 2), specialize(shape, new ShapeBindings(Map.of(N, 4L, M, 2L))));
        assertThrows(IllegalArgumentException.class, () -> specialize(shape, new ShapeBindings(Map.of(N, 6L, M, 2L))));
        assertThrows(IllegalArgumentException.class, () -> specialize(shape, new ShapeBindings(Map.of(N, 5L, M, 2L))));
        assertThrows(IllegalArgumentException.class, () -> specialize(shape, new ShapeBindings(Map.of(N, 2L, M, 0L))));
        assertThrows(IllegalArgumentException.class, () -> new ShapeBindings(Map.of(equality, 1L)));
        assertEquals(0L, new ShapeBindings(Map.of(equality, 0L, N, 4L)).dimensions().get(equality));
        assertThrows(IllegalArgumentException.class, () -> new ShapeBindings(Map.of(equality, 0L, N, 6L, M, 2L)));
        assertThrows(IllegalArgumentException.class, () -> new ShapeBindings(Map.of(quotient, 3L, N, 4L, M, 2L)));
        var uncancelled = DimensionExpressions.exactDivide(N, N);
        assertThrows(IllegalArgumentException.class,
                () -> specialize(Shape.ofDimensions(uncancelled), new ShapeBindings(Map.of(N, 0L))));
    }

    @Test void rangeLengthAllowsSignedRootsAndRejectsEndpointAndCountOverflow() {
        var start = DimensionExpressions.addConstant(N, -5);
        var limit = DimensionExpressions.addConstant(M, -4);
        var range = DimensionExpressions.rangeLength(start, -2, limit, 1, 2);
        var bindings = new ShapeBindings(Map.of(N, 2L, M, 3L));
        assertEquals(Shape.of(3), specialize(Shape.ofDimensions(range), bindings));
        assertEquals(Shape.of(0), specialize(Shape.ofDimensions(range), new ShapeBindings(Map.of(N, 8L, M, 3L))));
        assertThrows(IllegalArgumentException.class, () -> specialize(Shape.ofDimensions(range, start), bindings));
        assertThrows(IllegalArgumentException.class, () -> new ShapeBindings(Map.of(N, 2L, M, 3L, range, 2L)));

        var zero = new StaticDimension(0);
        var wide = DimensionExpressions.rangeLength(N, 0, zero, Long.MIN_VALUE, Long.MIN_VALUE);
        var overflowingCount = DimensionExpressions.rangeLength(zero, Long.MIN_VALUE, N, 0, 2);
        var overflowingOffset = DimensionExpressions.rangeLength(N, 1, zero, 0, 1);
        var underflowingOffset = DimensionExpressions.rangeLength(start, Long.MIN_VALUE, zero, 0, 1);
        var max = new ShapeBindings(Map.of(N, Long.MAX_VALUE));
        assertEquals(Shape.of(2), specialize(Shape.ofDimensions(wide), max));
        assertThrows(ArithmeticException.class, () -> specialize(Shape.ofDimensions(overflowingCount), max));
        assertThrows(ArithmeticException.class, () -> specialize(Shape.ofDimensions(overflowingOffset), max));
        assertThrows(ArithmeticException.class, () -> specialize(Shape.ofDimensions(underflowingOffset), bindings));
    }

    @Test void specializesNativePointwiseAndExpandWithIndependentAxesIncludingZero() {
        var left = Tensor.input(DataType.FLOAT64, Shape.ofDimensions(N));
        var right = Tensor.input(DataType.FLOAT64, Shape.ofDimensions(M));
        var target = ShapeBroadcast.broadcast(left.descriptor().shape(), right.descriptor().shape());
        var captured = GraphCapture.capture(CaptureRequest.forward(List.of(left.add(right), left.expand(target)))
                .withInputs(List.of(left, right)));
        for (long[] extents : new long[][] {
                {1, 0, 0}, {0, 1, 0}, {0, 0, 0}, {3, 1, 3}, {1, 4, 4}, {3, 3, 3}, {1, 1, 1}
        }) {
            var bindings = ShapeBindings.infer(List.of(left.descriptor(), right.descriptor()),
                    List.of(new TensorDescriptor(DataType.FLOAT64, Shape.of(extents[0])),
                            new TensorDescriptor(DataType.FLOAT64, Shape.of(extents[1]))), ShapeBindings.empty());
            var concrete = GraphSpecializer.specialize(captured, bindings);
            for (var output : concrete.forwardOutputs()) {
                assertEquals(Shape.of(extents[2]), concrete.graph().value(output).descriptor().shape());
            }
        }
        assertThrows(IllegalArgumentException.class, () -> GraphSpecializer.specialize(captured,
                new ShapeBindings(Map.of(N, 2L, M, 3L))));
    }

    @Test void unknownsAreIdentityBoundAndAllBoundsMustHold() {
        Dimension first = DimensionExpressions.unknown(2, Optional.of(N));
        Dimension second = DimensionExpressions.unknown(2, Optional.of(N));
        assertNotEquals(first, second);
        assertEquals(Shape.of(4), specialize(Shape.ofDimensions(first), new ShapeBindings(Map.of(first, 4L, N, 5L))));
        assertThrows(IllegalArgumentException.class, () -> specialize(Shape.ofDimensions(second),
                new ShapeBindings(Map.of(first, 4L, N, 5L))));
        assertThrows(IllegalArgumentException.class, () -> new ShapeBindings(Map.of(first, 1L, N, 5L)));
        assertThrows(IllegalArgumentException.class, () -> new ShapeBindings(Map.of(first, 6L, N, 5L)));
        assertThrows(IllegalArgumentException.class, () -> new ShapeBindings(Map.of(first, 2L, N, 1L)));
        assertThrows(ShapeBindings.UnresolvedInputDimension.class, () -> specialize(Shape.ofDimensions(first),
                new ShapeBindings(Map.of(first, 4L))));
        Dimension exactBounds = DimensionExpressions.unknown(3, Optional.of(new StaticDimension(3)));
        assertThrows(IllegalArgumentException.class, () -> specialize(Shape.ofDimensions(exactBounds), ShapeBindings.empty()));
    }

    private static Shape specialize(Shape shape, ShapeBindings bindings) {
        ValueId id = new ValueId(0);
        var graph = new Graph(List.of(new GraphValue(id, new TensorDescriptor(DataType.FLOAT64, shape))),
                List.of(), List.of(id), List.of(id));
        return GraphSpecializer.specialize(new CapturedGraph(graph, List.of(id), List.of()), bindings)
                .graph().value(id).descriptor().shape();
    }
}
