package io.github.pho001.synaptik.tensor.metrics;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class MetricValueTest {
    @Test
    void requiresFloatingScalarTotalAndExactIntegerScalarCount() {
        Tensor total = Tensor.scalar(ScalarValue.float32(3));
        Tensor count64 = Tensor.scalar(ScalarValue.int64(Long.MAX_VALUE));
        assertSame(count64, new MetricValue(total, count64).count());
        assertEquals(DataType.INT64, new MetricValue(total, Tensor.scalar(ScalarValue.int32(7)))
                .count().descriptor().dataType());
        for (DataType type : DataType.values()) {
            if (type != DataType.INT32 && type != DataType.INT64) {
                assertThrows(IllegalArgumentException.class,
                        () -> new MetricValue(total, Tensor.input(type, Shape.scalar())));
            }
        }
        assertThrows(IllegalArgumentException.class,
                () -> new MetricValue(count64, count64));
        assertThrows(IllegalArgumentException.class,
                () -> new MetricValue(Tensor.input(DataType.FLOAT32, Shape.of(1)), count64));
        assertThrows(IllegalArgumentException.class,
                () -> new MetricValue(total, Tensor.input(DataType.INT64, Shape.of(1))));
    }

    @Test
    void helpersPreserveEveryFloatingTypeEvenUnderAmbientAutocast() {
        for (DataType type : DataType.values()) {
            Tensor values = Tensor.input(type, Shape.of(2, 3));
            if (!type.isFloating()) {
                assertThrows(IllegalArgumentException.class, () -> MetricValue.mean(values));
                continue;
            }
            Autocast.to(DataType.FLOAT16).run(() -> {
                for (MetricValue metric : new MetricValue[]{MetricValue.mean(values),
                        MetricValue.mean(values, Tensor.input(DataType.BOOL, Shape.of(3)))}) {
                    assertEquals(type, metric.total().descriptor().dataType());
                    assertEquals(Shape.scalar(), metric.total().descriptor().shape());
                    assertEquals(DataType.INT64, metric.count().descriptor().dataType());
                    assertEquals(Shape.scalar(), metric.count().descriptor().shape());
                }
                assertTrue(Autocast.isEnabled());
            });
        }
    }

    @Test
    void masksExpandOnlyIntoValuesAndMustBeBoolean() {
        Tensor values = Tensor.input(DataType.FLOAT32, Shape.of(2, 1));
        assertDoesNotThrow(() -> MetricValue.mean(values, Tensor.input(DataType.BOOL, Shape.scalar())));
        assertThrows(IllegalArgumentException.class,
                () -> MetricValue.mean(values, Tensor.input(DataType.BOOL, Shape.of(2, 3))));
        assertThrows(IllegalArgumentException.class,
                () -> MetricValue.mean(values, Tensor.input(DataType.BOOL, Shape.of(1, 2, 1))));
        assertThrows(IllegalArgumentException.class,
                () -> MetricValue.mean(values, Tensor.input(DataType.INT32, Shape.of(2, 1))));
    }
}
