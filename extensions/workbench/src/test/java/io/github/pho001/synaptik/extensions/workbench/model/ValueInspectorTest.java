package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.artifact.StoredValue;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class ValueInspectorTest {
    @Test void denseReadsAtMostSixteenLanesAndPreservesLongValues() {
        var empty = new TensorDescriptor(DataType.FLOAT32, Shape.of(0));
        assertEquals(empty + "\n[]", ValueInspector.dense(empty, MemorySegment.NULL));
        var scalar = new TensorDescriptor(DataType.INT64, Shape.scalar());
        assertEquals(scalar + "\n[9223372036854775807]", ValueInspector.dense(scalar,
                MemorySegment.ofArray(new long[]{Long.MAX_VALUE})));
        var huge = new TensorDescriptor(DataType.INT32, Shape.of(100_000_000));
        var prefix = MemorySegment.ofArray(java.util.stream.IntStream.range(0, 16).toArray());
        assertTrue(ValueInspector.dense(huge, prefix).endsWith("14, 15, …]"));
    }

    @Test void quotesTextAndTruncatesOnlyAtCodePointBoundaries() {
        var type = new ValueType.Text(Shape.of(2));
        var first = ValueInspector.stored(new StoredValue.Text(type, List.of("a, b", "c")));
        var second = ValueInspector.stored(new StoredValue.Text(type, List.of("a", "b, c")));
        assertTrue(first.endsWith("[\"a, b\", \"c\"]"));
        assertTrue(second.endsWith("[\"a\", \"b, c\"]"));
        var escaped = ValueInspector.stored(new StoredValue.Text(type, List.of("", "x\n\"\\\t")));
        assertTrue(escaped.endsWith("[\"\", \"x\\n\\\"\\\\\\t\"]"), escaped);
        var text = "x".repeat(99) + "😀";
        assertTrue(ValueInspector.stored(new StoredValue.Text(type, List.of(text, text + "!")))
                .endsWith("[\"" + text + "\", \"" + text + "…\"]"));
    }

    @Test void sparseCoordinatesComeOnlyFromStoredIndicesIncludingExplicitZero() {
        var descriptor = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        var indices = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN).putLong(1).putLong(5);
        var data = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putFloat(0).putFloat(2.5f);
        var value = new StoredValue.Sparse(new ValueType.Sparse(descriptor),
                StoredValue.Bytes.of(MemorySegment.ofArray(indices.array())),
                StoredValue.Bytes.of(MemorySegment.ofArray(data.array())), List.of());
        assertTrue(ValueInspector.stored(value).endsWith("[[0, 1] = 0.0, [1, 2] = 2.5]"));
        assertTrue(ValueInspector.dense(descriptor, MemorySegment.ofArray(new float[]{0, 0, 0, 0, 0, 2.5f}))
                .endsWith("[0.0, 0.0, 0.0, 0.0, 0.0, 2.5]"));
    }
}
