package io.github.pho001.synaptik.tensor;

import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.ops.EinsumOps;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

class TensorEinsumTest {
    @Test
    void termsCanBeScalarsAndImplicitLabelsUseAsciiOrder() {
        Tensor scalar = input();
        assertSame(scalar, EinsumOps.einsum("->", scalar));
        assertSame(scalar, EinsumOps.einsum("", scalar));
        assertEquals(Shape.of(3, 2), EinsumOps.einsum(" , aA, \t ", scalar, input(2, 3), scalar).descriptor().shape());
        assertEquals(Shape.of(3, 2), EinsumOps.einsum("aA -> Aa", input(2, 3)).descriptor().shape());
    }

    @Test
    void ellipsesAlignAtTheRightAndCanMoveInTheOutput() {
        Tensor left = input(4, 1, 2, 3), right = input(5, 3, 6);
        assertEquals(Shape.of(6, 4, 5, 2),
                EinsumOps.einsum("...ij, ...jk -> k...i", left, right).descriptor().shape());
        assertEquals(Shape.of(4, 5, 2, 6),
                EinsumOps.einsum("...ij, ...jk", left, right).descriptor().shape());
        assertEquals(Shape.of(2, 6),
                EinsumOps.einsum("...ij, ...jk -> ik", left, right).descriptor().shape());
        assertEquals(Shape.of(4, 5, 2), EinsumOps.einsum("...i, i... -> ...i", input(4, 5, 2), input(2)).descriptor().shape());
    }

    @Test
    void repeatedLabelsTakeExactDiagonalsBeforeReduction() {
        var extent = new DynamicDimension("extent");
        Tensor cubic = Tensor.input(DataType.FLOAT64, Shape.ofDimensions(extent, extent, new StaticDimension(3), extent));
        assertEquals(Shape.ofDimensions(extent, new StaticDimension(3)),
                EinsumOps.einsum("iiji -> ij", cubic).descriptor().shape());
        assertEquals(Shape.of(3), EinsumOps.einsum("iiji", cubic).descriptor().shape());
        assertEquals(Shape.of(0), EinsumOps.einsum("ii->i", input(0, 0)).descriptor().shape());
        assertThrows(IllegalArgumentException.class, () -> EinsumOps.einsum("ii", input(2, 1)));
    }

    @Test
    void contractionsPreserveZeroAndSymbolicExtentsAndPromoteIntegerWidth() {
        Tensor left = Tensor.input(DataType.INT32, Shape.of(4, 2, 1, 0));
        Tensor right = Tensor.input(DataType.INT64, Shape.of(1, 3, 0, 5));
        assertEquals(new TensorDescriptor(DataType.INT64, Shape.of(4, 2, 5)),
                EinsumOps.einsum("bipq,bpqj->bij", left, right).descriptor());

        var a = new DynamicDimension("a");
        var b = new DynamicDimension("b");
        Tensor first = Tensor.input(DataType.FLOAT64, Shape.ofDimensions(a, new StaticDimension(2), a));
        Tensor second = Tensor.input(DataType.FLOAT64, Shape.ofDimensions(b, b, new StaticDimension(3)));
        assertEquals(Shape.ofDimensions(DimensionExpressions.broadcast(a, b), new StaticDimension(2), new StaticDimension(3)),
                EinsumOps.einsum("bik,bkj->bij", first, second).descriptor().shape());
    }

    @Test
    void invalidEquationsAndUnsupportedInputTypesAreRejected() {
        Tensor matrix = input(2, 2);
        for (String equation : new String[]{"i", "ij,", "ij->i->j", "ij->ii", "ij->A", "ij->i,j", "..ij", "...ij...", "èj"}) {
            assertThrows(IllegalArgumentException.class, () -> EinsumOps.einsum(equation, matrix), equation);
        }
        assertThrows(IllegalArgumentException.class, () -> EinsumOps.einsum(""));
        assertThrows(IllegalArgumentException.class,
                () -> EinsumOps.einsum("", Tensor.input(DataType.BOOL, Shape.scalar())));
        assertThrows(IllegalArgumentException.class, () -> EinsumOps.einsum("i,i", input(2), input(3)));
        assertThrows(IllegalArgumentException.class, () -> EinsumOps.einsum("...i,...i", input(2, 2), input(3, 2)));
    }

    private static Tensor input(long... dimensions) {
        return Tensor.input(DataType.FLOAT64, Shape.of(dimensions));
    }
}
