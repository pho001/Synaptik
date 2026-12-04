package io.github.pho001.synaptik.tensor.shape;

import java.util.HashMap;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ShapeTest {
    @Test
    void scalarHasNoAxesAndOneElement() {
        Shape scalar = Shape.scalar();

        assertEquals(0, scalar.rank());
        assertEquals(1, scalar.elementCount());
        assertArrayEquals(new long[0], scalar.toLongArray());
        assertEquals(scalar, Shape.of());
        assertNotEquals(scalar, Shape.of(1));
        assertNotEquals(scalar, Shape.of(0));
    }

    @Test
    void unrankedShapeIsNotAStaticScalar() {
        Shape shape = Shape.unranked();
        assertSame(shape, Shape.unranked());
        assertFalse(shape.isRanked());
        assertFalse(shape.isFullyStatic());
        assertTrue(shape.knownElementCount().isEmpty());
        assertTrue(Shape.scalar().isRanked());
        assertNotEquals(Shape.scalar(), shape);
        assertThrows(IllegalStateException.class, shape::rank);
        assertThrows(IllegalStateException.class, shape::dimensions);
        assertThrows(IllegalStateException.class, () -> shape.dimension(0));
        assertThrows(IllegalStateException.class, () -> shape.normalizeAxis(-1));
        assertThrows(IllegalStateException.class, shape::elementCount);
        assertThrows(IllegalStateException.class, shape::toLongArray);
    }

    @ParameterizedTest
    @MethodSource("elementCounts")
    void countsElements(Shape shape, long expected) {
        assertEquals(expected, shape.elementCount());
    }

    static Stream<Arguments> elementCounts() {
        return Stream.of(
                Arguments.of(Shape.of(7), 7L),
                Arguments.of(Shape.of(2, 3, 4), 24L),
                Arguments.of(Shape.of(Long.MAX_VALUE), Long.MAX_VALUE),
                Arguments.of(Shape.of(1L << 32, 2), 1L << 33),
                Arguments.of(Shape.of(0), 0L),
                Arguments.of(Shape.of(0, Long.MAX_VALUE, 2), 0L),
                Arguments.of(Shape.of(Long.MAX_VALUE, 0, 2), 0L),
                Arguments.of(Shape.of(Long.MAX_VALUE, 2, 0), 0L));
    }

    @ParameterizedTest
    @ValueSource(longs = {-1, Long.MIN_VALUE})
    void rejectsNegativeDimensionsEvenInEmptyShapes(long negative) {
        assertThrows(IllegalArgumentException.class, () -> Shape.of(negative));
        assertThrows(IllegalArgumentException.class, () -> Shape.of(0, negative));
        assertThrows(IllegalArgumentException.class, () -> Shape.of(negative, 0));
    }

    @Test
    void rejectsNullDimensions() {
        assertThrows(NullPointerException.class, () -> Shape.of((long[]) null));
    }

    @ParameterizedTest
    @MethodSource("overflowingShapes")
    void detectsElementCountOverflowWithoutRejectingTheShape(Shape shape) {
        assertThrows(ArithmeticException.class, shape::elementCount);
    }

    static Stream<Shape> overflowingShapes() {
        return Stream.of(
                Shape.of(Long.MAX_VALUE, 2),
                Shape.of(3_037_000_500L, 3_037_000_500L),
                Shape.of(1L << 21, 1L << 21, 1L << 21));
    }

    @ParameterizedTest
    @CsvSource({"0, 0, 2", "1, 1, 3", "2, 2, 4", "-1, 2, 4", "-2, 1, 3", "-3, 0, 2"})
    void accessesAxesInOrder(int axis, int normalized, long expectedSize) {
        Shape shape = Shape.of(2, 3, 4);

        assertEquals(3, shape.rank());
        assertEquals(normalized, shape.normalizeAxis(axis));
        assertEquals(new StaticDimension(expectedSize), shape.dimension(axis));
    }

    @ParameterizedTest
    @ValueSource(ints = {-4, 3, Integer.MIN_VALUE, Integer.MAX_VALUE})
    void rejectsAxesOutsideTheShape(int axis) {
        Shape shape = Shape.of(2, 3, 4);

        assertThrows(IndexOutOfBoundsException.class, () -> shape.normalizeAxis(axis));
        assertThrows(IndexOutOfBoundsException.class, () -> shape.dimension(axis));
    }

    @ParameterizedTest
    @ValueSource(ints = {-1, 0, Integer.MIN_VALUE, Integer.MAX_VALUE})
    void scalarHasNoValidAxis(int axis) {
        assertThrows(IndexOutOfBoundsException.class, () -> Shape.scalar().normalizeAxis(axis));
        assertThrows(IndexOutOfBoundsException.class, () -> Shape.scalar().dimension(axis));
    }

    @Test
    void remainsAnImmutableValueWhenArraysAreModified() {
        long[] input = {2, 3};
        Shape shape = Shape.of(input);
        var values = new HashMap<Shape, String>();
        values.put(shape, "matrix");

        input[0] = 99;
        long[] output = shape.toLongArray();
        output[1] = 99;

        assertArrayEquals(new long[] {2, 3}, shape.toLongArray());
        assertEquals(6, shape.elementCount());
        assertEquals("matrix", values.get(Shape.of(2, 3)));
        assertNotEquals(shape, Shape.of(3, 2));
        assertNotEquals(shape, Shape.of(6));
        assertNotEquals(shape, null);
        assertNotEquals(shape, new long[] {2, 3});
    }
}
