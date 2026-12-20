package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.StructuredGraph.ValueKind;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.artifact.ValueType.ComplexPrecision;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class StructuredSliceTest {
    private static final ValueOperation SLICE = new ValueOperation(ValueKind.VALUE_SLICE,
            List.of("data", "starts", "ends", "axes", "steps"), List.of(), List.of(3L), List.of());
    private static final StringTensorValue TEXT = StringTensorValue.of(Shape.of(5), List.of("a", "b", "c", "d", "e"));

    @Test void signedStridesSelectTheSameTextAndComplexElements() {
        var result = (StringTensorValue) slice(TEXT, 4, -6, -1, -2);
        assertEquals(List.of("e", "c", "a"), result.strings());
        var lanes = HostValue.floats(Shape.of(10), 1, -0f, 2, -2, 3, -3, 4, -4, 5, Float.intBitsToFloat(0x7fc01234));
        var complex = ComplexTensorValue.of(ComplexPrecision.COMPLEX64, Shape.of(5), lanes);
        var one = Shape.of(1);
        var output = (ComplexTensorValue) NativeIndexing.execute(SLICE, List.of(complex, HostValue.ints(one, 4),
                HostValue.ints(one, -6), HostValue.ints(one, -1), HostValue.ints(one, -2))).getFirst();
        assertEquals(Shape.of(3), output.shape());
        var expected = HostValue.floats(Shape.of(6), 5, Float.intBitsToFloat(0x7fc01234), 3, -3, 1, -0f);
        assertArrayEquals(expected.toByteArray(), output.interleaved().toByteArray());
    }

    @Test void emptyAndIdentitySlicesStillValidateTheirAxesAndStrides() {
        assertSame(TEXT, slice(TEXT, Long.MIN_VALUE, Long.MAX_VALUE, 0, 1));
        var empty = StringTensorValue.of(Shape.of(0), List.of());
        assertSame(empty, slice(empty, Long.MAX_VALUE, Long.MIN_VALUE, 0, -1));
        assertThrows(IllegalArgumentException.class, () -> slice(empty, 0, 0, 0, 0));
        assertThrows(ArithmeticException.class, () -> slice(TEXT, 0, 1, 1L << 32, 1));
        var two = Shape.of(2);
        var matrix = StringTensorValue.of(Shape.of(1, 1), List.of("x"));
        assertThrows(IllegalArgumentException.class, () -> NativeIndexing.execute(SLICE, List.of(matrix,
                HostValue.longs(two, 0, 0), HostValue.longs(two, 1, 1), HostValue.longs(two, 0, -2), HostValue.longs(two, 1, 1))));
    }

    private static Value slice(Value value, long start, long end, long axis, long step) {
        var one = Shape.of(1);
        return NativeIndexing.execute(SLICE, List.of(value, HostValue.longs(one, start), HostValue.longs(one, end),
                HostValue.longs(one, axis), HostValue.longs(one, step))).getFirst();
    }
}
