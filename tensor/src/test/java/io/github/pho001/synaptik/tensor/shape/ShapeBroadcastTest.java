package io.github.pho001.synaptik.tensor.shape;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

class ShapeBroadcastTest {
    @Test
    void broadcastsScalarInEitherOperandPosition() {
        Shape matrix = Shape.of(2, 3);

        assertEquals(matrix, ShapeBroadcast.broadcast(Shape.scalar(), matrix));
        assertEquals(matrix, ShapeBroadcast.broadcast(matrix, Shape.scalar()));
        assertEquals(Shape.scalar(), ShapeBroadcast.broadcast(Shape.scalar(), Shape.scalar()));
    }

    @Test
    void rightAlignsDifferentRanks() {
        Shape vector = Shape.of(3);
        Shape tensor = Shape.of(2, 1, 3);

        assertEquals(Shape.of(2, 1, 3), ShapeBroadcast.broadcast(vector, tensor));
        assertEquals(Shape.of(2, 1, 3), ShapeBroadcast.broadcast(tensor, vector));
    }

    @Test
    void expandsSingletonDimensionsAcrossBothInputs() {
        Shape left = Shape.of(2, 1, 3);
        Shape right = Shape.of(1, 4, 3);

        assertEquals(Shape.of(2, 4, 3), ShapeBroadcast.broadcast(left, right));
        assertEquals(Shape.of(2, 4, 3), ShapeBroadcast.broadcast(right, left));
    }

    @Test
    void preservesZeroWhenBroadcastAgainstSingleton() {
        Shape empty = Shape.of(0, 3);
        Shape singleton = Shape.of(1, 3);

        assertEquals(Shape.of(0, 3), ShapeBroadcast.broadcast(empty, singleton));
        assertEquals(Shape.of(0, 3), ShapeBroadcast.broadcast(singleton, empty));
    }

    @Test
    void preservesEqualSymbolsAndBroadcastsTheirSingletonAxes() {
        Shape left = Shape.ofDimensions(
                new DynamicDimension("N"), new StaticDimension(1));
        Shape right = Shape.ofDimensions(
                new DynamicDimension("N"), new StaticDimension(4));

        assertEquals(
                Shape.ofDimensions(new DynamicDimension("N"), new StaticDimension(4)),
                ShapeBroadcast.broadcast(left, right));
    }

    @Test
    void broadcastsSingletonToDynamicDimension() {
        Shape singleton = Shape.of(1);
        Shape dynamic = Shape.ofDimensions(new DynamicDimension("N"));

        assertEquals(dynamic, ShapeBroadcast.broadcast(singleton, dynamic));
        assertEquals(dynamic, ShapeBroadcast.broadcast(dynamic, singleton));
    }

    @Test
    void broadcastsEqualCanonicalExpressionsAndStaticSingletons() {
        Dimension firstExpression = DimensionExpressions.addConstant(
                new DynamicDimension("N"), 2);
        Dimension equalExpression = DimensionExpressions.add(
                new StaticDimension(2), new DynamicDimension("N"));
        Shape first = Shape.ofDimensions(firstExpression);
        Shape equal = Shape.ofDimensions(equalExpression);

        assertEquals(first, ShapeBroadcast.broadcast(first, equal));
        assertEquals(first, ShapeBroadcast.broadcast(Shape.of(1), first));
        assertEquals(first, ShapeBroadcast.broadcast(first, Shape.of(1)));
    }

    @Test
    void preservesOnlyTheSameUnknownReference() {
        Dimension unknown = DimensionExpressions.unknown(0, java.util.Optional.empty());
        Shape first = Shape.ofDimensions(unknown);
        Shape same = Shape.ofDimensions(unknown);
        Shape distinct = Shape.ofDimensions(
                DimensionExpressions.unknown(0, java.util.Optional.empty()));

        assertEquals(first, ShapeBroadcast.broadcast(first, same));
        var axis = assertInstanceOf(ExpressionDimension.class,
                ShapeBroadcast.broadcast(first, distinct).dimension(0));
        var pair = assertInstanceOf(DimensionExpression.Broadcast.class, axis.expression());
        assertSame(unknown, pair.left());
        assertSame(distinct.dimension(0), pair.right());
        assertEquals(axis, ShapeBroadcast.broadcast(distinct, first).dimension(0));
    }

    @Test
    void rejectsIncompatibleStaticDimensions() {
        assertThrows(
                IllegalArgumentException.class,
                () -> ShapeBroadcast.broadcast(Shape.of(2, 3), Shape.of(2, 4)));
        assertThrows(
                IllegalArgumentException.class,
                () -> ShapeBroadcast.broadcast(Shape.of(0), Shape.of(2)));
    }

    @Test
    void retainsIndependentSymbolsAndStaticExtentsForSpecialization() {
        var batch = new DynamicDimension("batch");
        var sequence = new DynamicDimension("sequence");
        var two = new StaticDimension(2);
        Shape left = Shape.ofDimensions(batch, two);
        Shape right = Shape.ofDimensions(sequence, batch);
        Shape result = ShapeBroadcast.broadcast(left, right);

        var independent = assertInstanceOf(DimensionExpression.Broadcast.class,
                assertInstanceOf(ExpressionDimension.class, result.dimension(0)).expression());
        assertSame(batch, independent.left());
        assertSame(sequence, independent.right());
        var fixed = assertInstanceOf(DimensionExpression.Broadcast.class,
                assertInstanceOf(ExpressionDimension.class, result.dimension(1)).expression());
        assertSame(two, fixed.left());
        assertSame(batch, fixed.right());
        assertEquals(result, ShapeBroadcast.broadcast(right, left));
        assertEquals(result.hashCode(), ShapeBroadcast.broadcast(right, left).hashCode());
    }

    @Test
    void composesDifferentExactExpressions() {
        Dimension nPlusOne = DimensionExpressions.addConstant(new DynamicDimension("N"), 1);
        Dimension nPlusTwo = DimensionExpressions.addConstant(new DynamicDimension("N"), 2);
        Shape result = ShapeBroadcast.broadcast(Shape.ofDimensions(nPlusOne), Shape.ofDimensions(nPlusTwo));
        var expression = assertInstanceOf(ExpressionDimension.class, result.dimension(0));
        var pair = assertInstanceOf(DimensionExpression.Broadcast.class, expression.expression());
        assertSame(nPlusOne, pair.left());
        assertSame(nPlusTwo, pair.right());
    }

    @Test
    void rejectsNullShapes() {
        assertThrows(
                NullPointerException.class,
                () -> ShapeBroadcast.broadcast(null, Shape.scalar()));
        assertThrows(
                NullPointerException.class,
                () -> ShapeBroadcast.broadcast(Shape.scalar(), null));
    }
}
