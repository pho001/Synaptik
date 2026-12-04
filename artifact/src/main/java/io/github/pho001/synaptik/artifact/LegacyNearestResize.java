package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.Step;
import io.github.pho001.synaptik.image.ResizeGeometry;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.ResizeOps.Nearest;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import java.util.function.Supplier;

/** A separable, bit-preserving decomposition for text or complex nearest sampling. */
final class LegacyNearestResize {
    private LegacyNearestResize() {}

    static Block lower(List<Port> inputs, int rank, boolean roi, boolean scales, boolean sizes, Nearest nearest,
                       Supplier<String> names) {
        var source = inputs.getFirst();
        var shape = ValueLayoutOps.shapeOf(source, 0, Integer.MAX_VALUE, names.get());
        var steps = new ArrayList<Step>(rank + 3);
        steps.add(shape);
        var controls = new ArrayList<Port>(inputs.size());
        controls.add(shape.outputs().getFirst());
        controls.addAll(inputs.subList(1, inputs.size()));
        if (rank < 0) return dynamic(inputs, controls, steps, roi, scales, sizes, nearest, names);
        var indices = new ArrayList<String>(Math.max(rank, 1));
        for (int axis = 0; axis < Math.max(rank, 1); axis++) indices.add(names.get());
        var geometry = StructuredOps.kernel(controls, indices, values -> axes(values, rank, roi, scales, sizes, nearest));
        steps.add(geometry);
        if (rank == 0) {
            var scalar = ValueLayoutOps.reshape(source, geometry.outputs().getFirst(), false, names.get());
            steps.add(scalar);
            source = scalar.outputs().getFirst();
        } else {
            for (int axis = 0; axis < rank; axis++) {
                var gather = ValueLayoutOps.gather(source, geometry.outputs().get(axis), axis, names.get());
                steps.add(gather);
                source = gather.outputs().getFirst();
            }
        }
        return new Block(inputs, steps, List.of(source));
    }

    private static Block dynamic(List<Port> inputs, List<Port> controls, List<Step> steps,
                                 boolean roi, boolean scales, boolean sizes, Nearest nearest, Supplier<String> names) {
        var fields = new ArrayList<String>(4);
        fields.add(names.get());
        if (scales) fields.add(names.get());
        if (sizes) fields.add(names.get());
        if (scales && sizes) fields.add(names.get());
        var target = StructuredOps.kernel(controls, fields, values -> {
            var prepared = target(values, -1, roi, scales, sizes);
            var operands = new ArrayList<Tensor>(fields.size());
            operands.add(prepared.rank().add(prepared.witness()));
            if (scales) operands.add(prepared.scales());
            if (sizes) operands.add(prepared.sizes());
            if (scales && sizes) operands.add(prepared.useScales());
            return operands;
        });
        steps.add(target);
        var iteration = scalar(names.get(), DataType.INT64);
        var condition = scalar(names.get(), DataType.BOOL);
        var source = inputs.getFirst();
        var carry = new Port(names.get(), ValueTypes.withShape(source.type(), Shape.unranked()));
        var current = ValueLayoutOps.shapeOf(carry, 0, Integer.MAX_VALUE, names.get());
        var geometryInputs = new ArrayList<Port>(List.of(iteration, current.outputs().getFirst()));
        geometryInputs.addAll(target.outputs().subList(1, fields.size()));
        var geometry = StructuredOps.kernel(geometryInputs, List.of(names.get(), names.get(), names.get()), values -> {
            var axis = values.getFirst();
            var shape = values.get(1);
            int slot = 2;
            var stepsPerAxis = scales ? values.get(slot++).gather(axis, 0) : null;
            var requested = sizes ? values.get(slot++).gather(axis, 0) : null;
            var useScales = scales && sizes ? values.get(slot) : null;
            var width = shape.gather(axis, 0);
            var indices = ResizeGeometry.legacyNearestIndices(width, requested, stepsPerAxis, useScales, nearest);
            var prefix = slice(shape, index(0), axis);
            var suffix = slice(shape, axis.add(ScalarValue.int64(1)), RuntimeShapeOps.extent(shape, 0));
            // Collapse around the current axis so one constant Gather axis works at any rank.
            var before = Tensor.stack(0, prefix.prod(), width, suffix.prod());
            var after = Tensor.concat(0, prefix, RuntimeShapeOps.extent(indices, 0).expandDims(0), suffix);
            return List.of(before, indices, after);
        });
        var view = ValueLayoutOps.reshape(carry, geometry.outputs().getFirst(), false, names.get());
        var sampled = ValueLayoutOps.gather(view.outputs().getFirst(), geometry.outputs().get(1), 1, names.get());
        var restored = ValueLayoutOps.reshape(sampled.outputs().getFirst(), geometry.outputs().getLast(), false, names.get());
        var body = new Block(List.of(iteration, condition, carry), List.of(current, geometry, view, sampled, restored),
                List.of(condition, restored.outputs().getFirst()));
        var loop = StructuredOps.loop(Optional.of(target.outputs().getFirst()), Optional.empty(), List.of(source), body, List.of(names.get()));
        steps.add(loop);
        return new Block(inputs, steps, loop.outputs());
    }

    private static Port scalar(String name, DataType type) {
        return new Port(name, new ValueType.Tensor(new TensorDescriptor(type, Shape.scalar())));
    }

    private static Tensor slice(Tensor input, Tensor start, Tensor end) {
        return RuntimeShapeOps.slice(input, start.expandDims(0), end.expandDims(0), null, null);
    }

    private record Target(Tensor shape, Tensor rank, Tensor scales, Tensor sizes, Tensor useScales, Tensor witness) {}

    private static List<Tensor> axes(List<Tensor> inputs, int rank, boolean roi, boolean hasScales, boolean hasSizes, Nearest mode) {
        var target = target(inputs, rank, roi, hasScales, hasSizes);
        if (rank == 0) return List.of(target.shape().add(target.witness()));
        var samples = new ArrayList<Tensor>(rank);
        for (int axis = 0; axis < rank; axis++) {
            var at = index(axis);
            var width = target.shape().gather(at, 0);
            if (axis == 0) width = width.add(target.witness());
            samples.add(ResizeGeometry.legacyNearestIndices(width, hasSizes ? target.sizes().gather(at, 0) : null,
                    hasScales ? target.scales().gather(at, 0) : null, target.useScales(), mode));
        }
        return samples;
    }

    private static Tensor padding(int rank, Tensor length, ScalarValue value) {
        return rank < 0 ? RuntimeShapeOps.full(length.expandDims(0), value) : Tensor.full(Shape.of(rank), value);
    }

    private static Target target(List<Tensor> inputs, int rank, boolean roi, boolean hasScales, boolean hasSizes) {
        var shape = inputs.getFirst();
        var actual = RuntimeShapeOps.extent(shape, 0);
        var length = rank < 0 ? actual : index(rank);
        var zero = index(0);
        var valid = rank < 0 ? actual.lessOrEqual(index(32)) : actual.equalTo(length);
        int slot = 1;
        if (roi) {
            var count = RuntimeShapeOps.extent(inputs.get(slot++), 0);
            valid = valid.logicalAnd(count.equalTo(zero).logicalOr(count.equalTo(length.mul(ScalarValue.int64(2)))));
        }
        var scales = hasScales ? inputs.get(slot++) : null;
        var sizes = hasSizes ? inputs.get(slot) : null;
        Tensor useScales = null;
        if (hasScales && hasSizes) {
            var scaleCount = RuntimeShapeOps.extent(scales, 0);
            var sizeCount = RuntimeShapeOps.extent(sizes, 0);
            useScales = scaleCount.notEqualTo(zero);
            valid = valid.logicalAnd(length.greaterThan(zero)).logicalAnd(
                    Tensor.where(useScales, scaleCount.equalTo(length).logicalAnd(sizeCount.equalTo(zero)), sizeCount.equalTo(length)));
            if (rank != 0) {
                // Neither eagerly evaluated coordinate needs to index an absent control.
                scales = Tensor.concat(0, scales, padding(rank, length, ScalarValue.float32(1)));
                sizes = Tensor.concat(0, sizes, padding(rank, length, ScalarValue.int64(0)));
            }
        } else {
            var selected = hasScales ? scales : sizes;
            valid = valid.logicalAnd(RuntimeShapeOps.extent(selected, 0).equalTo(length));
        }
        return new Target(shape, length, scales, sizes, useScales, PackedSequenceOps.checkedZero(valid.logicalNot()));
    }

    private static Tensor index(long value) { return Tensor.scalar(ScalarValue.int64(value)); }
}
