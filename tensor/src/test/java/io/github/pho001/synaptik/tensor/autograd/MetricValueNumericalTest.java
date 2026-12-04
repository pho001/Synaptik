package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;

import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;

class MetricValueNumericalTest {
    @Test
    void meanPublishesSumAndElementCountNotBatchMean() {
        Tensor values = Tensor.input(DataType.FLOAT64, Shape.of(2, 3));
        MetricValue metric = MetricValue.mean(values);
        var inputs = Map.of(values, new double[]{1, 2, 3, 4, 5, 6});
        assertArrayEquals(new double[]{21}, TensorEvaluator.evaluate(metric.total(), inputs));
        assertArrayEquals(new double[]{6}, TensorEvaluator.evaluate(metric.count(), inputs));
    }

    @Test
    void broadcastMaskExcludesNanBeforeReductionAndCountsExpandedElements() {
        Tensor values = Tensor.input(DataType.FLOAT64, Shape.of(2, 3));
        Tensor mask = Tensor.input(DataType.BOOL, Shape.of(3));
        MetricValue metric = MetricValue.mean(values, mask);
        var inputs = Map.of(values, new double[]{1, Double.NaN, 3, 4, Double.NaN, 6},
                mask, new double[]{1, 0, 1});
        assertArrayEquals(new double[]{14}, TensorEvaluator.evaluate(metric.total(), inputs));
        assertArrayEquals(new double[]{4}, TensorEvaluator.evaluate(metric.count(), inputs));
        inputs = Map.of(values, new double[]{Double.NaN, Double.NaN, Double.NaN,
                Double.NaN, Double.NaN, Double.NaN}, mask, new double[]{0, 0, 0});
        assertArrayEquals(new double[]{0}, TensorEvaluator.evaluate(metric.total(), inputs));
        assertArrayEquals(new double[]{0}, TensorEvaluator.evaluate(metric.count(), inputs));
    }

    @Test
    void emptyDomainHasZeroTotalAndZeroCount() {
        Tensor values = Tensor.input(DataType.FLOAT64, Shape.of(2, 0, 3));
        Tensor mask = Tensor.input(DataType.BOOL, Shape.scalar());
        for (MetricValue metric : new MetricValue[]{MetricValue.mean(values), MetricValue.mean(values, mask)}) {
            var inputs = Map.of(values, new double[0], mask, new double[]{1});
            assertArrayEquals(new double[]{0}, TensorEvaluator.evaluate(metric.total(), inputs));
            assertArrayEquals(new double[]{0}, TensorEvaluator.evaluate(metric.count(), inputs));
        }
    }
}
