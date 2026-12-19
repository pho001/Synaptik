package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.tensor.operation.Operation;

/** Identifies operations whose declared result requires a rank stage. */
final class RuntimeRanks {
    private RuntimeRanks() {}

    static boolean hasUnrankedTarget(Operation operation) {
        var target = switch (operation) {
            case Operation.ReshapeFromShape op -> op.outputShape();
            case Operation.ExpandFromShape op -> op.outputShape();
            case Operation.FullFromShape op -> op.outputShape();
            case Operation.ShapeTransformFrom op -> op.outputShape();
            case Operation.SliceFromBounds op -> op.outputShape();
            case Operation.ReduceWithAxes op -> op.outputShape();
            case Operation.SumWithAxes op -> op.outputShape();
            default -> null;
        };
        return target != null && !target.isRanked();
    }
}
