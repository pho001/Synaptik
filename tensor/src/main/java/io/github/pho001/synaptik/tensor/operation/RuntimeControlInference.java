package io.github.pho001.synaptik.tensor.operation;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.internal.RuntimeRandomResiduals;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.List;
import java.util.Optional;

/** Descriptor joins for host-directed control flow; no region is executed here. */
final class RuntimeControlInference {
    private RuntimeControlInference() {}

    static List<TensorDescriptor> conditional(StructuredOperation.RuntimeIf operation, List<TensorDescriptor> inputs) {
        var whenTrue = operation.whenTrue();
        var whenFalse = operation.whenFalse();
        if (inputs.size() != 1L + whenTrue.formals().size())
            throw new IllegalArgumentException("runtime if operand count mismatch");
        scalar(inputs.getFirst(), DataType.BOOL, "runtime if predicate");
        var actuals = inputs.subList(1, inputs.size());
        if (!actuals.equals(whenTrue.inputDescriptors()) || !actuals.equals(whenFalse.inputDescriptors()))
            throw new IllegalArgumentException("runtime if actual descriptors must match branch formals exactly");
        var left = whenTrue.outputDescriptors();
        var right = whenFalse.outputDescriptors();
        if (left.size() != right.size()) throw new IllegalArgumentException("runtime if result count mismatch");
        var outputs = new ArrayList<TensorDescriptor>(left.size());
        for (int i = 0; i < left.size(); i++) {
            TensorDescriptor a = left.get(i), b = right.get(i);
            requireType(a, b, "runtime if result " + i);
            outputs.add(join(a, a.shape(), b.shape()));
        }
        for (var body : List.of(whenTrue, whenFalse)) {
            for (var value : RuntimeRandomResiduals.conditional(body)) {
                var descriptor = value.descriptor();
                outputs.add(join(descriptor, descriptor.shape(), RuntimeRandomResiduals.inactiveShape(value)));
            }
        }
        return List.copyOf(outputs);
    }

    static List<TensorDescriptor> loop(StructuredOperation.RuntimeLoop operation, List<TensorDescriptor> inputs) {
        int carryCount = operation.carryCount();
        var formals = operation.body().inputDescriptors();
        var results = operation.body().outputDescriptors();
        if (inputs.size() != formals.size() || inputs.size() < carryCount + 2L
                || results.size() < carryCount + 1L || results.size() < 2)
            throw new IllegalArgumentException("runtime loop region role count mismatch");
        scalar(inputs.getFirst(), DataType.INT64, "runtime loop limit");
        scalar(inputs.get(1), DataType.BOOL, "runtime loop initial condition");
        scalar(formals.getFirst(), DataType.INT64, "runtime loop iteration");
        scalar(formals.get(1), DataType.BOOL, "runtime loop current condition");
        scalar(results.getFirst(), DataType.BOOL, "runtime loop next condition");
        if (!inputs.subList(carryCount + 2, inputs.size()).equals(formals.subList(carryCount + 2, formals.size())))
            throw new IllegalArgumentException("runtime loop capture descriptors must match formals exactly");
        var outputs = new ArrayList<TensorDescriptor>(results.size() - 1);
        for (int i = 0; i < carryCount; i++) {
            TensorDescriptor initial = inputs.get(i + 2), formal = formals.get(i + 2), next = results.get(i + 1);
            requireCarry(initial, formal, "runtime loop initial carry " + i);
            requireCarry(next, formal, "runtime loop next carry " + i);
            outputs.add(join(initial, formal.shape(), next.shape()));
        }
        for (int i = carryCount + 1; i < results.size(); i++) outputs.add(history(results.get(i)));
        for (var slot : RuntimeRandomResiduals.loop(operation)) {
            var descriptor = slot.value().descriptor();
            if (!slot.packed()) outputs.add(history(descriptor));
            else {
                outputs.add(descriptor.withShape(Shape.ofDimensions(unknown())));
                for (int i = 1; i < RuntimeRandomResiduals.PACKED_WIDTH; i++)
                    outputs.add(new TensorDescriptor(DataType.INT64, Shape.ofDimensions(unknown())));
            }
        }
        return List.copyOf(outputs);
    }

    private static TensorDescriptor history(TensorDescriptor emission) {
        Shape shape = emission.shape();
        if (!shape.isRanked()) return emission;
        var axes = new Dimension[shape.rank() + 1];
        axes[0] = unknown();
        for (int axis = 0; axis < shape.rank(); axis++) {
            Dimension extent = shape.dimension(axis);
            axes[axis + 1] = extent.isDynamic() ? unknown() : extent;
        }
        return emission.withShape(Shape.ofDimensions(axes));
    }

    private static TensorDescriptor join(TensorDescriptor first, Shape second, Shape third) {
        Shape shape = first.shape();
        if (shape.equals(second) && shape.equals(third)) return first;
        if (!shape.isRanked() || !second.isRanked() || !third.isRanked()
                || shape.rank() != second.rank() || shape.rank() != third.rank())
            return first.withShape(Shape.unranked());
        var axes = new Dimension[shape.rank()];
        for (int axis = 0; axis < axes.length; axis++) {
            Dimension extent = shape.dimension(axis);
            axes[axis] = extent.equals(second.dimension(axis)) && extent.equals(third.dimension(axis)) ? extent : unknown();
        }
        return first.withShape(Shape.ofDimensions(axes));
    }

    private static Dimension unknown() {
        return DimensionExpressions.unknown(0, Optional.empty());
    }

    private static void requireType(TensorDescriptor actual, TensorDescriptor expected, String role) {
        if (!actual.hasSameElementType(expected))
            throw new IllegalArgumentException(role + " dtypes must match");
    }

    private static void requireCarry(TensorDescriptor actual, TensorDescriptor formal, String role) {
        requireType(actual, formal, role);
        if (formal.shape().isRanked() && (!actual.shape().isRanked() || actual.shape().rank() != formal.shape().rank()))
            throw new IllegalArgumentException(role + " rank must match the ranked formal");
    }

    private static void scalar(TensorDescriptor descriptor, DataType type, String role) {
        if (descriptor.dataType() != type || descriptor.hasLogicalFormat() || !descriptor.shape().equals(Shape.scalar()))
            throw new IllegalArgumentException(role + " must be scalar " + type);
    }
}
