package io.github.pho001.synaptik.graph.specialization;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.OperationInference;
import io.github.pho001.synaptik.tensor.ops.GridSampleOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class RankBindingTest {
    @Test void expandsSamplingAndChecksEvenEmptyPullbacksWithoutADevice() {
        var sample = new Operation.RuntimeGridSample(GridSampleOps.Mode.LINEAR, GridSampleOps.Padding.ZEROS, true);
        var gradient = new Operation.RuntimeGridSampleVjp(sample);
        assertTrue(RankBinding.requiresStage(sample));
        assertTrue(RankBinding.requiresStage(gradient));
        var empty = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 1, 0));
        var pixels = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 1, 3));
        var grid = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2, 1));
        var cotangent = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 1, 2));
        var forward = RankBinding.expand(sample, List.of(pixels, grid)).orElseThrow();
        assertEquals(cotangent, forward.graph().value(forward.forwardOutputs().getFirst()).descriptor());
        var output = RankBinding.expand(gradient, List.of(empty, grid, cotangent)).orElseThrow();
        assertEquals(List.of(empty, grid), output.forwardOutputs().stream().map(id -> output.graph().value(id).descriptor()).toList());
        assertThrows(IllegalArgumentException.class, () -> RankBinding.expand(gradient, List.of(empty, grid, empty)));
        assertThrows(IllegalArgumentException.class, () -> RankBinding.expand(gradient, List.of(pixels, grid, empty)));
    }

    @Test void defaultPermutationReversesTheObservedRank() {
        var inputs = List.of(new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3, 5)));
        var explicit = new IndexOperation.Permute(List.of(2, 1, 0));
        var deferred = new IndexOperation.Permute(List.of(Integer.MIN_VALUE));
        assertEquals(OperationInference.infer(explicit, inputs),
                OperationInference.infer(RankBinding.bind(deferred, inputs, true), inputs));
        assertThrows(IllegalArgumentException.class,
                () -> OperationInference.infer(RankBinding.bind(deferred, inputs, false), inputs));
    }

    @Test void squeezeAllBindsRankFromActualSingletonExtents() {
        var deferred = new Operation.ShapeTransformFrom(Shape.unranked(), Operation.ShapeTransform.SQUEEZE_ALL);
        var inputs = List.of(new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 3, 1)));
        assertTrue(RankBinding.requiresStage(deferred));
        var bound = RankBinding.bind(deferred, inputs, true);
        assertEquals(2, OperationInference.infer(bound, inputs).getFirst().shape().rank());
    }
}
