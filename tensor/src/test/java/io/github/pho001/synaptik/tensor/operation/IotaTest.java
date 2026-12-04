package io.github.pho001.synaptik.tensor.operation;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.List;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class IotaTest {
    @Test void retainsSymbolsAndEmptyExtentsWithoutInputsOrElementAllocation() {
        var time = new DynamicDimension("time");
        for (DataType type : List.of(DataType.INT32, DataType.INT64)) {
            Shape shape = Shape.ofDimensions(new StaticDimension(0), time, new StaticDimension(Long.MAX_VALUE));
            Tensor value = Tensor.iota(shape, -2, type);
            var producer = value.provenance().orElseThrow().producer();
            assertTrue(producer.inputs().isEmpty());
            assertEquals(new IndexOperation.Iota(shape, 1, type), producer.operation());
            assertEquals(new TensorDescriptor(type, shape), value.descriptor());
            assertEquals(List.of(value.descriptor()), OperationInference.infer(producer.operation(), List.of()));
            assertThrows(IllegalArgumentException.class,
                    () -> OperationInference.infer(producer.operation(), List.of(value.descriptor())));
        }
    }

    @Test void rejectsNonIntegralTypesScalarAndOutOfRangeAxes() {
        for (DataType type : DataType.values()) if (!type.isIntegral())
            assertThrows(IllegalArgumentException.class, () -> Tensor.iota(Shape.of(2), 0, type));
        assertThrows(IndexOutOfBoundsException.class, () -> Tensor.iota(Shape.scalar(), 0, DataType.INT64));
        assertThrows(IndexOutOfBoundsException.class, () -> Tensor.iota(Shape.of(2, 3), 2, DataType.INT32));
        assertThrows(IndexOutOfBoundsException.class, () -> Tensor.iota(Shape.of(2, 3), -3, DataType.INT32));
    }
}
