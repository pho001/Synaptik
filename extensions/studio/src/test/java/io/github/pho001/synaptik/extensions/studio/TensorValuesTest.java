package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.StateSlice;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.Float16Bits;
import io.github.pho001.synaptik.tensor.dtype.Float8E4M3Bits;
import io.github.pho001.synaptik.tensor.dtype.Float8E5M2Bits;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.lang.foreign.MemorySegment;
import java.util.List;
import java.util.OptionalLong;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class TensorValuesTest {
    @Test void coordinatesUseExactRowMajorArithmeticAndRejectInvalidOrOverflowingShapes() {
        var matrix = new TensorDescriptor(DataType.INT64, Shape.of(3, 4, 5));
        assertEquals(59, TensorValues.offset(matrix, "[2, 3, 4]"));
        assertEquals(27, TensorValues.offset(matrix, "1,1,2"));
        assertEquals(0, TensorValues.offset(new TensorDescriptor(DataType.BOOL, Shape.scalar()), "[]"));
        assertEquals(0, TensorValues.offset(new TensorDescriptor(DataType.BOOL, Shape.scalar()), ""));
        for (String invalid : List.of("3,0,0", "0,-1,0", "0,0", "[0,0,0", "0,0,0]", "0,,0", "0,0,9223372036854775808")) {
            assertThrows(IllegalArgumentException.class, () -> TensorValues.offset(matrix, invalid), invalid);
        }
        assertThrows(IllegalArgumentException.class, () -> TensorValues.offset(
                new TensorDescriptor(DataType.INT64, Shape.of(Long.MAX_VALUE, 2)), "0,0"));
        assertThrows(IllegalArgumentException.class, () -> TensorValues.offset(
                new TensorDescriptor(DataType.INT64, Shape.of(3, 0)), "0,0"));
    }

    @Test void selectedLanesKeepOriginalCoordinatesExactLongsAndSourceVersion() {
        var original = new TensorDescriptor(DataType.INT64, Shape.of(2, 3));
        var slice = new StateSlice("counter", original, 2,
                HostValue.longs(Shape.of(2), 9007199254740993L, Long.MIN_VALUE), OptionalLong.of(17));
        List<String> lines = TensorValues.lines(slice);
        assertTrue(lines.getFirst().contains("range [2, 4) / 6"));
        assertTrue(lines.getFirst().contains("live version 17"));
        assertTrue(lines.getFirst().contains(original.toString()));
        assertEquals("[0, 2] = 9007199254740993", lines.get(1));
        assertEquals("[1, 0] = -9223372036854775808", lines.get(2));
        assertTrue(TensorValues.lines(new StateSlice("cold", original, 6,
                HostValue.longs(Shape.of(0)), OptionalLong.empty())).getFirst().contains("source=saved"));
        assertEquals("[] = 4.0", TensorValues.lines(new StateSlice("scalar",
                new TensorDescriptor(DataType.FLOAT64, Shape.scalar()), 0,
                HostValue.doubles(Shape.of(1), 4), OptionalLong.empty())).get(1));
    }

    @Test void previewsBoundEveryDtypeWithoutFloatingConversionOfIntegers() {
        assertEquals("[0] = 9223372036854775807", TensorValues.preview("n",
                HostValue.longs(Shape.of(2), Long.MAX_VALUE, 0), 1).get(1));
        assertEquals("[0] = -2147483648", TensorValues.preview("n",
                HostValue.ints(Shape.of(1), Integer.MIN_VALUE), 1).get(1));
        assertEquals("[0] = 1.5", TensorValues.preview("f64", HostValue.doubles(Shape.of(1), 1.5), 4).get(1));
        assertEquals("[0] = 1.5", TensorValues.preview("f32", HostValue.floats(Shape.of(1), 1.5f), 1).get(1));
        var half = new TensorDescriptor(DataType.FLOAT16, Shape.of(1));
        var brain = new TensorDescriptor(DataType.BFLOAT16, Shape.of(1));
        var fp8a = new TensorDescriptor(DataType.FLOAT8_E4M3, Shape.of(1));
        var fp8b = new TensorDescriptor(DataType.FLOAT8_E5M2, Shape.of(1));
        assertEquals("[0] = 1.5", TensorValues.preview("half", HostValue.copyOf(half,
                MemorySegment.ofArray(new short[]{Float16Bits.fromDouble(1.5)})), 1).get(1));
        assertEquals("[0] = 1.5", TensorValues.preview("brain", HostValue.copyOf(brain,
                MemorySegment.ofArray(new short[]{BFloat16Bits.fromFloat(1.5f)})), 1).get(1));
        assertEquals("[0] = 1.5", TensorValues.preview("fp8", HostValue.copyOf(fp8a,
                new byte[]{Float8E4M3Bits.fromDouble(1.5)}), 1).get(1));
        assertEquals("[0] = 1.5", TensorValues.preview("fp8", HostValue.copyOf(fp8b,
                new byte[]{Float8E5M2Bits.fromDouble(1.5)}), 1).get(1));
        assertEquals("[0] = true", TensorValues.preview("bool", HostValue.copyOf(
                new TensorDescriptor(DataType.BOOL, Shape.of(1)), new byte[]{1}), 1).get(1));
        assertEquals(1, TensorValues.preview("none", HostValue.ints(Shape.of(0)), 256).size());
        assertThrows(IllegalArgumentException.class, () -> TensorValues.preview("too many", HostValue.ints(Shape.of(0)), 257));
    }
}
