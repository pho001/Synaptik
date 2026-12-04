package io.github.pho001.synaptik.tensor;

import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.ops.CreationOps;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.List;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

class TensorConstantTest {
    static Stream<ScalarValue> values() {
        return Stream.of(
                ScalarValue.float64(Double.longBitsToDouble(0xFFF8_0000_0000_0042L)),
                ScalarValue.float32(-0.0f), ScalarValue.bfloat16Bits((short) 0xFFC1),
                ScalarValue.float16Bits((short) 0xFE01), ScalarValue.float8E4m3Bits((byte) 0xFF),
                ScalarValue.float8E5m2Bits((byte) 0xFD), ScalarValue.int32(Integer.MIN_VALUE),
                ScalarValue.int64(9_007_199_254_740_993L), ScalarValue.bool(true));
    }

    @ParameterizedTest
    @MethodSource("values")
    void retainsEveryExactScalarWithoutAValueDependency(ScalarValue value) {
        Shape shape = Shape.of(2, 3);
        Tensor constant = Tensor.full(shape, value);
        TensorProducer producer = constant.provenance().orElseThrow().producer();

        assertEquals(new TensorDescriptor(value.dataType(), shape), constant.descriptor());
        assertEquals(new Operation.Full(shape, value), producer.operation());
        assertSame(value, ((Operation.Full) producer.operation()).value());
        assertEquals(List.of(), producer.inputs());
        assertEquals(List.of(constant.descriptor()), producer.outputDescriptors());
        assertSame(constant, producer.output(0));
        assertEquals(0, constant.provenance().orElseThrow().outputIndex());
    }

    @ParameterizedTest
    @MethodSource("values")
    void createsScalarConstantsThroughTheSameConstructionPath(ScalarValue value) {
        Tensor fluent = Tensor.scalar(value);
        Tensor explicit = CreationOps.scalar(value);

        assertEquals(new TensorDescriptor(value.dataType(), Shape.scalar()), fluent.descriptor());
        assertEquals(fluent.descriptor(), explicit.descriptor());
        assertEquals(fluent.provenance().orElseThrow().producer().operation(),
                explicit.provenance().orElseThrow().producer().operation());
        assertNotSame(fluent, explicit);
        assertNotSame(fluent.provenance().orElseThrow().producer(),
                explicit.provenance().orElseThrow().producer());
    }

    @Test
    void representsEmptyAndOverflowingShapesWithoutElementAllocation() {
        Shape empty = Shape.of(Long.MAX_VALUE, 0, Long.MAX_VALUE);
        Shape large = Shape.of(Long.MAX_VALUE, 2);

        assertEquals(empty, Tensor.full(empty, ScalarValue.bool(false)).descriptor().shape());
        assertEquals(large, CreationOps.full(large, ScalarValue.float32(17)).descriptor().shape());
        assertEquals(0, empty.elementCount());
        assertThrows(ArithmeticException.class, large::elementCount);
    }

    @Test
    void rejectsMissingConstantParameters() {
        assertThrows(NullPointerException.class, () -> Tensor.full(null, ScalarValue.int32(1)));
        assertThrows(NullPointerException.class, () -> Tensor.full(Shape.scalar(), null));
        assertThrows(NullPointerException.class, () -> Tensor.scalar(null));
        assertThrows(NullPointerException.class, () -> CreationOps.scalar(null));
    }
}
