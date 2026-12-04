package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;

import java.util.Arrays;
import java.util.List;

/** Local VJP rules for reductions, retaining symbolic shapes without counting elements. */
final class ReductionVjpRules {
    private ReductionVjpRules() {
    }

    static List<Tensor> sum(Tensor input, List<Integer> axes, boolean keepDimensions, Tensor gradient) {
        Tensor restored = gradient;
        if (!keepDimensions) {
            for (int axis : axes.stream().sorted().toList()) {
                restored = restored.expandDims(axis);
            }
        }
        return List.of(expandLike(restored, input));
    }

    static List<Tensor> sumToShape(Tensor input, Tensor gradient) {
        return List.of(expandLike(gradient, input));
    }

    private static Tensor expandLike(Tensor value, Tensor input) {
        var target = input.descriptor().shape();
        if (value.descriptor().shape().equals(target)) return value;
        if (target.isFullyStatic()) return value.expand(target);
        // A runtime Slice can introduce extents that are not declared on any
        // input of the adjoint. Retain the shape witness even if the primal
        // data is not otherwise needed by the reduction pullback.
        return new TensorProducer(new Operation.ExpandFromShape(target), List.of(value, RuntimeShapeOps.shape(input))).output(0);
    }

    static List<Tensor> runtimeAdditive(Tensor input, Tensor axes, boolean noopWithEmptyAxes, Tensor gradient, boolean mean) {
        var extents = RuntimeShapeOps.shape(input);
        var kept = RuntimeShapeOps.reductionKeepShape(extents, axes, noopWithEmptyAxes);
        var restored = RuntimeShapeOps.reshape(gradient, kept, true);
        if (mean) {
            var type = ExtendedReductionVjpRules.workingType(input);
            var one = Tensor.scalar(ScalarValue.int64(1));
            var count = Tensor.where(extents.equalTo(kept), one, extents).prod();
            // Divide before expanding, in the same working type as a fixed-axis Mean pullback.
            restored = restored.cast(type).div(count.cast(type)).cast(input.descriptor().dataType());
        }
        var expanded = new TensorProducer(new Operation.ExpandFromShape(input.descriptor().shape()),
                List.of(restored, extents)).output(0);
        return Arrays.asList(expanded, null);
    }
}
