package io.github.pho001.synaptik.tensor.metrics;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.precision.Autocast;

import java.util.Objects;

/**
 * Explicit weighted-mean publications: aggregate totals and counts before dividing.
 * No division or zero-count policy is imposed by this record.
 * <p>Initialized call forms:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportMetric"}
 *
 * @param total floating scalar sum of included observations
 * @param count integral scalar observation count, normalized to INT64
 */
public record MetricValue(Tensor total, Tensor count) {
    /**
     * Validates metadata and widens INT32 counts symbolically to INT64.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportMetric"}
     *
     * @param total floating scalar expression
     * @param count INT32 or INT64 scalar expression
     * @throws NullPointerException if either component is null
     * @throws IllegalArgumentException if a descriptor has the wrong rank or dtype
     */
    public MetricValue {
        Objects.requireNonNull(total, "total");
        Objects.requireNonNull(count, "count");
        if (!total.descriptor().dataType().isFloating() || total.descriptor().shape().rank() != 0) {
            throw new IllegalArgumentException("Metric total must be a floating scalar");
        }
        DataType countType = count.descriptor().dataType();
        if (count.descriptor().shape().rank() != 0
                || (countType != DataType.INT32 && countType != DataType.INT64)) {
            throw new IllegalArgumentException("Metric count must be an INT32 or INT64 scalar");
        }
        if (countType == DataType.INT32) count = count.cast(DataType.INT64);
    }

    /**
     * Builds sum and element-count expressions with autocast disabled, preserving input dtype.
     * For example, FLOAT32[2] values [2, 4] produce total 6 and INT64 count 2.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportMetric"}
     *
     * @param values floating observations of any rank
     * @return symbolic total and count, not their quotient
     * @throws NullPointerException if values is null
     * @throws IllegalArgumentException if values is not floating
     */
    public static MetricValue mean(Tensor values) {
        requireFloating(values);
        return Autocast.disabled().call(() -> new MetricValue(values.sum(),
                Tensor.full(values.descriptor().shape(), ScalarValue.int64(1)).sum()));
    }

    /**
     * Builds masked sum and count; excluded NaNs do not contribute to the sum.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportMetric"}
     *
     * @param values floating observations of any rank
     * @param validMask Boolean inclusion mask broadcastable into the observations' shape
     * @return symbolic sum of included observations and INT64 count of true entries
     * @throws NullPointerException if either input is null
     * @throws IllegalArgumentException if dtype or broadcast compatibility is invalid
     */
    public static MetricValue mean(Tensor values, Tensor validMask) {
        requireFloating(values);
        Objects.requireNonNull(validMask, "validMask");
        if (validMask.descriptor().dataType() != DataType.BOOL) {
            throw new IllegalArgumentException("Metric mask must be BOOL");
        }
        return Autocast.disabled().call(() -> {
            Tensor mask = validMask.expand(values.descriptor().shape());
            Tensor zero = Tensor.scalar(ScalarValue.zero(values.descriptor().dataType()));
            return new MetricValue(Tensor.where(mask, values, zero).sum(), mask.cast(DataType.INT64).sum());
        });
    }

    private static void requireFloating(Tensor values) {
        Objects.requireNonNull(values, "values");
        if (!values.descriptor().dataType().isFloating()) {
            throw new IllegalArgumentException("Metric values must be floating");
        }
    }
}
