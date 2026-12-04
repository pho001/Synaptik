package io.github.pho001.synaptik.ml;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.ml.FittedModels.ScoreTransform;
import io.github.pho001.synaptik.ml.FittedTreeVotes.Precision;
import io.github.pho001.synaptik.ml.FittedTreeVotes.Tree;
import io.github.pho001.synaptik.ml.FittedTreeVotes.Vote;
import io.github.pho001.synaptik.ml.FittedTrees.Aggregate;
import io.github.pho001.synaptik.ml.FittedTrees.Branch;
import io.github.pho001.synaptik.ml.FittedTrees.Comparison;
import io.github.pho001.synaptik.ml.FittedTrees.Leaf;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;

class FittedTreesTest {
    @Test void membershipAndRoundingRespectTheFittedAggregationOrder() {
        var shape = Shape.of(3, 1);
        var input = Tensor.input(DataType.FLOAT32, shape);
        var membership = FittedTrees.predict(input, 2, new int[]{0},
                List.of(new Branch(~0, ~1, 0, Comparison.MEMBER, 0, true, List.of(2d))),
                List.of(new Leaf(0, 4), new Leaf(1, -3)), Aggregate.SUM, ScoreTransform.NONE);
        var average = FittedTrees.predict(input, 1, new int[]{0, 1, 2},
                List.of(constant(0), constant(1), constant(2)), List.of(new Leaf(0, 1), new Leaf(0, 0), new Leaf(0, -1)),
                Aggregate.AVERAGE, ScoreTransform.NONE);
        var precision = new Precision(DataType.FLOAT32, DataType.FLOAT32, DataType.FLOAT32);
        var ordered = FittedTreeVotes.regress(input, new Branch[]{null, null, null},
                List.of(tree(0, 1), tree(1, 0), tree(2, -1)), 1, precision, new double[0], Aggregate.AVERAGE, ScoreTransform.NONE);
        var normalized = FittedModels.normalize(input, FittedModels.Norm.L1);
        // A round to FLOAT32 after adding the first one-third cannot be undone by adding a FLOAT64 -1/3.
        float dividedFirst = (float) ((float) (1d / 3) - 1d / 3);
        assertNotEquals(0f, dividedFirst);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var function = Execution.on(runtime).function(membership, average, ordered, normalized).inputs(input).compilePolymorphic()) {
                var result = function.run(List.of(HostValue.floats(shape, 0, 2, Float.NaN)));
                assertArrayEquals(new float[]{0, -3, 4, 0, 4, 0}, result.get(0).toFloatArray(), 0);
                assertArrayEquals(new float[]{dividedFirst, dividedFirst, dividedFirst}, result.get(1).toFloatArray(), 0);
                assertArrayEquals(new float[]{0, 0, 0}, result.get(2).toFloatArray(), 0);
                assertArrayEquals(new float[]{0, 1, Float.NaN}, result.get(3).toFloatArray(), 0);
            }
        }
    }

    private static Branch constant(int leaf) {
        return new Branch(~leaf, ~leaf, 0, Comparison.LEQ, 0, false, List.of());
    }

    private static Tree tree(int leaf, double weight) {
        return new Tree(leaf, List.of(new Vote(leaf, 0, weight)));
    }
}
