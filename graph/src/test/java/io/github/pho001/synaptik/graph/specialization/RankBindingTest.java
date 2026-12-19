package io.github.pho001.synaptik.graph.specialization;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.OperationInference;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class RankBindingTest {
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
        var bound = RankBinding.bind(deferred, inputs, true);
        assertEquals(2, OperationInference.infer(bound, inputs).getFirst().shape().rank());
    }
}
