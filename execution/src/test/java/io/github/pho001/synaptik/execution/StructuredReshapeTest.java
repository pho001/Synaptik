package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.StructuredGraph.ValueKind;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.artifact.ValueType.ComplexPrecision;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

class StructuredReshapeTest {
    @Test void copiesSourceExtentsAndInfersTheMissingDimensionWithoutReorderingValues() {
        var text = StringTensorValue.of(Shape.of(2, 3), List.of("a", "b", "c", "d", "e", "f"));
        var result = (StringTensorValue) reshape(text, false, 0, 1, -1);
        assertEquals(Shape.of(2, 1, 3), result.shape());
        assertEquals(text.strings(), result.strings());

        var lanes = HostValue.floats(Shape.of(8), 1, -1, 2, -2, 3, -3, 4, -4);
        var complex = ComplexTensorValue.of(ComplexPrecision.COMPLEX64, Shape.of(4), lanes);
        var matrix = (ComplexTensorValue) reshape(complex, true, -1, 2);
        assertEquals(Shape.of(2, 2), matrix.shape());
        assertSame(lanes, matrix.interleaved());
    }

    @Test void distinguishesLiteralZeroFromACopiedExtentAndAcceptsScalarTargets() {
        var empty = StringTensorValue.of(Shape.of(0, 3), List.of());
        assertEquals(Shape.of(3, 0), ((StringTensorValue) reshape(empty, true, 3, 0)).shape());
        assertThrows(IllegalArgumentException.class, () -> reshape(empty, false, 3, 0));
        assertThrows(IllegalArgumentException.class, () -> reshape(empty, true, 0, -1));
        var one = StringTensorValue.of(Shape.of(1), List.of("one"));
        assertEquals(Shape.scalar(), ((StringTensorValue) reshape(one, false)).shape());
    }

    @Test void checksElementCountsEvenWithoutInferenceAndLimitsTheLayoutRank() {
        var text = StringTensorValue.of(Shape.of(2, 3), List.of("a", "b", "c", "d", "e", "f"));
        assertThrows(IllegalArgumentException.class, () -> reshape(text, false, 2, 2));
        assertThrows(IllegalArgumentException.class, () -> reshape(text, false, 4, -1));
        assertThrows(IllegalArgumentException.class, () -> reshape(text, false, -1, -1));
        assertThrows(IllegalArgumentException.class, () -> reshape(text, false, 1, 6, 0));
        assertThrows(ArithmeticException.class, () -> reshape(text, true, Long.MAX_VALUE, 2, -1));
        var empty = StringTensorValue.of(Shape.of(0), List.of());
        assertThrows(IllegalArgumentException.class, () -> reshape(empty, true, new long[33]));
    }

    private static Value reshape(Value input, boolean allowZero, long... shape) {
        var op = new ValueOperation(ValueKind.VALUE_RESHAPE, List.of("input", "sizes"), List.of(),
                List.of(allowZero ? 1L : 0L), List.of());
        return StructuredNumericalValues.execute(op, List.of(input, HostValue.longs(Shape.of(shape.length), shape))).getFirst();
    }
}
