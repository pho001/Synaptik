package io.github.pho001.synaptik.ml;

import io.github.pho001.synaptik.ml.FittedModels.ScoreTransform;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static io.github.pho001.synaptik.ml.FittedModels.require;

/** Fitted decision trees whose leaves each contribute one target weight. */
public final class FittedTrees {
    private FittedTrees() {}

    /** Reducer; the prediction layout determines whether averaging divides before or after accumulation. */
    public enum Aggregate { SUM, AVERAGE, MIN, MAX }
    public enum Comparison { LEQ, LT, GTE, GT, EQ, NEQ, MEMBER }

    /** A fitted split; child references address the node tables of the selected prediction layout. */
    public record Branch(int yes, int no, long feature, Comparison comparison, double threshold,
                         boolean missingTrue, List<Double> members) {
        public Branch {
            java.util.Objects.requireNonNull(comparison, "comparison");
            members = List.copyOf(members);
            require(comparison == Comparison.MEMBER || members.isEmpty(), "Only membership branches accept a member set");
        }
    }

    public record Leaf(long target, double weight) {}

    /** Build a single-target-per-leaf prediction. Root and nonleaf child indices address the branch table. */
    public static Tensor predict(Tensor input, long targets, int[] roots, List<Branch> branches,
                                 List<Leaf> leaves, Aggregate aggregate, ScoreTransform transform) {
        var shape = input.descriptor().shape();
        var type = input.descriptor().dataType();
        require(shape.isRanked() && shape.rank() == 2 && !input.descriptor().hasLogicalFormat()
                        && (type == DataType.FLOAT16 || type == DataType.FLOAT32 || type == DataType.FLOAT64),
                "TreeEnsemble requires a rank-two floating input");
        require(targets > 0 && roots.length != 0 && !leaves.isEmpty(), "TreeEnsemble requires targets, roots, and leaves");
        long width = shape.dimension(1).staticSize().orElse(-1);
        for (var branch : branches) {
            require(validChild(branch.yes(), branches.size(), leaves.size()) && validChild(branch.no(), branches.size(), leaves.size()),
                    "TreeEnsemble child index outside the node or leaf range");
            require(branch.yes() == branch.no() || branch.feature() >= 0 && (width < 0 || branch.feature() < width),
                    "TreeEnsemble feature index outside the input width: " + branch.feature());
        }
        for (var leaf : leaves) require(leaf.target() >= 0 && leaf.target() < targets, "TreeEnsemble leaf target outside the score width");
        for (int root : roots) require(root >= 0 && root < branches.size(), "TreeEnsemble root outside the node range");
        var scores = lower(input, targets, roots, branches, leaves, aggregate);
        if (transform != ScoreTransform.NONE) {
            if (scores.descriptor().shape().rank() == 0) scores = scores.expandDims(0);
            scores = type == DataType.FLOAT16
                    ? FittedModels.transform(scores.cast(DataType.FLOAT32), transform).cast(type)
                    : FittedModels.transform(scores, transform);
        }
        var output = Shape.ofDimensions(shape.dimension(0), new StaticDimension(targets));
        return scores.descriptor().shape().equals(output) ? scores : scores.expand(output);
    }

    private static boolean validChild(int child, int branches, int leaves) {
        return child >= 0 ? child < branches : ~child < leaves;
    }

    // A branch needs only the selected weight and (if it varies) the selected target, not a dense target vector.
    private record Prediction(Tensor weight, long fixedTarget, Tensor target) {}

    private static Tensor lower(Tensor input, long targetCount, int[] roots, List<Branch> branches,
                                List<Leaf> leafTable, Aggregate aggregate) {
        var type = input.descriptor().dataType();
        var weightType = aggregate == Aggregate.AVERAGE ? DataType.FLOAT64 : type;
        int divisor = aggregate == Aggregate.AVERAGE ? roots.length : 0;
        var leaves = new Prediction[leafTable.size()];
        var predictions = new Prediction[branches.size()];
        var selectedFeatures = new HashMap<Long, Tensor>();
        var scores = real(type, switch (aggregate) {
            case MIN -> finiteMaximum(type);
            case MAX -> -finiteMaximum(type);
            default -> 0;
        });
        var targets = targetCount == 1 ? null : Tensor.iota(Shape.of(targetCount), 0, DataType.INT64);
        // Postorder walk, iterative to avoid making tree depth a Java stack limit. Shared subtrees are lowered once.
        var state = new byte[predictions.length];
        var stack = new int[predictions.length];
        for (int root : roots) {
            int depth = state[root] == 0 ? 1 : 0;
            stack[0] = root;
            while (depth != 0) {
                int node = stack[depth - 1];
                var branch = branches.get(node);
                int trueChild = branch.yes(), falseChild = branch.no();
                int next;
                switch (state[node]++) {
                    case 0 -> next = trueChild;
                    case 1 -> next = falseChild;
                    default -> {
                        var yes = prediction(trueChild, predictions, leaves, leafTable, weightType, divisor);
                        var no = prediction(falseChild, predictions, leaves, leafTable, weightType, divisor);
                        predictions[node] = yes == no ? yes : choose(yes, no, matches(input, branch, type, selectedFeatures));
                        depth--;
                        continue;
                    }
                }
                if (next < 0 || state[next] == 3) continue;
                if (state[next] != 0) throw new IllegalArgumentException("TreeEnsemble cycle at interior node " + next);
                stack[depth++] = next;
            }
            scores = accumulate(scores, predictions[root], targets, type, aggregate);
        }
        return scores;
    }

    private static Prediction prediction(int child, Prediction[] predictions, Prediction[] leaves,
                                         List<Leaf> leafTable, DataType weightType, int divisor) {
        if (child >= 0) return predictions[child];
        int leaf = ~child;
        var value = leaves[leaf];
        if (value == null) {
            var fittedLeaf = leafTable.get(leaf);
            double weight = divisor == 0 ? fittedLeaf.weight() : fittedLeaf.weight() / divisor;
            leaves[leaf] = value = new Prediction(real(weightType, weight), fittedLeaf.target(), null);
        }
        return value;
    }

    private static Prediction choose(Prediction yes, Prediction no, Tensor match) {
        var weight = yes.weight() == no.weight() ? yes.weight() : Tensor.where(match, yes.weight(), no.weight());
        if (yes.fixedTarget() >= 0 && yes.fixedTarget() == no.fixedTarget())
            return new Prediction(weight, yes.fixedTarget(), null);
        var yesTarget = target(yes);
        var noTarget = target(no);
        return new Prediction(weight, -1, Tensor.where(match, yesTarget, noTarget));
    }

    private static Tensor target(Prediction prediction) {
        return prediction.target() == null ? Tensor.scalar(ScalarValue.int64(prediction.fixedTarget())) : prediction.target();
    }

    private static Tensor column(Tensor vectorOrScalar) {
        return vectorOrScalar.descriptor().shape().rank() == 0 ? vectorOrScalar : vectorOrScalar.expandDims(1);
    }

    private static Tensor accumulate(Tensor scores, Prediction prediction, Tensor targets, DataType type, Aggregate aggregate) {
        var weight = column(prediction.weight());
        var match = targets == null ? null : targets.equalTo(column(target(prediction)));
        if (aggregate == Aggregate.MIN || aggregate == Aggregate.MAX) {
            // Strict comparisons keep the accumulator on ties and ignore a NaN leaf, as in the reference reducers.
            var improves = aggregate == Aggregate.MIN ? weight.lessThan(scores) : weight.greaterThan(scores);
            return Tensor.where(match == null ? improves : improves.logicalAnd(match), weight, scores);
        }
        // Average divides each contribution by the total tree count before adding to the typed accumulator.
        var sum = aggregate == Aggregate.AVERAGE && type != DataType.FLOAT64
                ? scores.cast(DataType.FLOAT64).add(weight).cast(type) : scores.add(weight);
        return match == null ? sum : Tensor.where(match, sum, scores);
    }

    static Tensor matches(Tensor input, Branch branch, DataType type, Map<Long, Tensor> selectedFeatures) {
        var feature = selectedFeatures.computeIfAbsent(branch.feature(), id -> input.select(1, id).cast(type));
        var mode = branch.comparison();
        boolean missingTrue = branch.missingTrue();
        Tensor result;
        if (mode == Comparison.MEMBER) {
            result = null;
            for (double value : branch.members()) {
                var equal = feature.equalTo(real(type, value));
                result = result == null ? equal : result.logicalOr(equal);
            }
            if (result == null) return missingTrue ? feature.isNaN() : Tensor.scalar(ScalarValue.bool(false));
        } else {
            var split = real(type, branch.threshold());
            result = switch (mode) {
                case LEQ -> feature.lessOrEqual(split);
                case LT -> feature.lessThan(split);
                case GTE -> feature.greaterOrEqual(split);
                case GT -> feature.greaterThan(split);
                case EQ -> feature.equalTo(split);
                case NEQ -> feature.notEqualTo(split);
                case MEMBER -> throw new AssertionError(mode);
            };
        }
        if (!input.descriptor().dataType().isFloating()) return result;
        // NEQ is the only comparison that would otherwise send a NaN input down the true branch.
        if (missingTrue) return mode == Comparison.NEQ ? result : result.logicalOr(feature.isNaN());
        return mode == Comparison.NEQ ? result.logicalAnd(feature.isNaN().logicalNot()) : result;
    }

    static Tensor real(DataType type, double value) {
        return Tensor.scalar(switch (type) {
            case FLOAT16 -> ScalarValue.float16((float) value);
            case FLOAT32 -> ScalarValue.float32((float) value);
            case FLOAT64 -> ScalarValue.float64(value);
            default -> throw new AssertionError(type);
        });
    }

    private static double finiteMaximum(DataType type) {
        return switch (type) {
            case FLOAT16 -> 65504;
            case FLOAT32 -> Float.MAX_VALUE;
            case FLOAT64 -> Double.MAX_VALUE;
            default -> throw new AssertionError(type);
        };
    }
}
