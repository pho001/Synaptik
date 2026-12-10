package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import java.util.Arrays;

final class WorkflowParameters {
    private WorkflowParameters() {}

    static double[] numbers(String value) {
        if (value.isBlank()) return new double[0];
        try {
            var result = Arrays.stream(value.strip().split("[,\\s]+")).mapToDouble(Double::parseDouble).toArray();
            if (Arrays.stream(result).allMatch(Double::isFinite)) return result;
        } catch (NumberFormatException ignored) {
            // Report the same error for malformed and nonfinite numbers.
        }
        throw new IllegalArgumentException("Enter finite numbers separated by spaces or commas.");
    }

    static Tensor vector(double... values) {
        if (values.length == 0) throw new IllegalArgumentException("Enter at least one number.");
        return Tensor.stack(0, Arrays.stream(values).mapToObj(value -> Tensor.scalar(ScalarValue.float64(value))).toArray(Tensor[]::new));
    }

    static Tensor matrix(String text) {
        var rows = Arrays.stream(text.split("\\|", -1)).map(WorkflowParameters::numbers).toArray(double[][]::new);
        if (Arrays.stream(rows).anyMatch(row -> row.length != rows[0].length))
            throw new IllegalArgumentException("Matrix rows must have the same number of columns.");
        return Tensor.stack(0, Arrays.stream(rows).map(WorkflowParameters::vector).toArray(Tensor[]::new));
    }
}
