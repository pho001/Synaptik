package io.github.pho001.synaptik.execution.internal;

import io.github.pho001.synaptik.execution.run.BatchSource;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpression;
import io.github.pho001.synaptik.tensor.shape.ExpressionDimension;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;

/** Internal shared admission policy for fresh and artifact-backed runners. */
public final class TrainingSpecialization {
    private TrainingSpecialization() {}

    public static boolean required(StatefulGraph training, StatefulGraph inference, StatefulGraph evaluation,
                                   ShapeBindings fixed, BatchSource source, BatchSource validation) {
        return required(training, inference, evaluation, fixed, source.inputSignatures().size(),
                validation == null ? 0 : validation.inputSignatures().size());
    }

    public static boolean required(StatefulGraph training, StatefulGraph inference, StatefulGraph evaluation,
                                   ShapeBindings fixed, int trainingSignatures, int validationSignatures) {
        return trainingSignatures > 1 || validationSignatures > 1
                || unbound(training, fixed) || unbound(inference, fixed) || unbound(evaluation, fixed);
    }

    private static boolean unbound(StatefulGraph graph, ShapeBindings fixed) {
        if (graph == null) return false;
        var logical = graph.graph().graph();
        for (var input : logical.inputs()) {
            for (var dimension : logical.value(input).descriptor().shape().dimensions()) {
                if (!bound(dimension, fixed)) return true;
            }
        }
        return false;
    }

    private static boolean bound(Dimension dimension, ShapeBindings fixed) {
        if (dimension instanceof StaticDimension || fixed.dimensions().containsKey(dimension)) return true;
        if (!(dimension instanceof ExpressionDimension expression)) return false;
        return switch (expression.expression()) {
            case DimensionExpression.LinearCombination sum ->
                    sum.coefficients().keySet().stream().allMatch(child -> bound(child, fixed));
            case DimensionExpression.Product product ->
                    product.factors().keySet().stream().allMatch(child -> bound(child, fixed));
            case DimensionExpression.FloorDivision division -> bound(division.dividend(), fixed);
            case DimensionExpression.CeilingDivision division -> bound(division.dividend(), fixed);
            case DimensionExpression.ClampedShift shift -> bound(shift.input(), fixed);
            case DimensionExpression.Broadcast broadcast -> bound(broadcast.left(), fixed) && bound(broadcast.right(), fixed);
            case DimensionExpression.ExactQuotient division -> bound(division.dividend(), fixed) && bound(division.divisor(), fixed);
            case DimensionExpression.EqualityCheck check -> bound(check.left(), fixed) && bound(check.right(), fixed);
            case DimensionExpression.RangeLength range -> bound(range.start(), fixed) && bound(range.limit(), fixed);
            case DimensionExpression.Unknown ignored -> false;
        };
    }
}
