package io.github.pho001.synaptik.ml;

import io.github.pho001.synaptik.ml.FittedModels.Classification;
import io.github.pho001.synaptik.ml.FittedModels.ScoreTransform;
import io.github.pho001.synaptik.ml.FittedTrees.Aggregate;
import io.github.pho001.synaptik.ml.FittedTrees.Branch;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static io.github.pho001.synaptik.ml.FittedModels.require;
import static io.github.pho001.synaptik.ml.FittedTrees.matches;
import static io.github.pho001.synaptik.ml.FittedTrees.real;

/** Fitted tree ensembles in which each leaf casts an ordered list of votes across the outputs. */
public final class FittedTreeVotes {
    private FittedTreeVotes() {}

    public record Vote(int leaf, int slot, double weight) {}
    public record Tree(int root, List<Vote> votes) {
        public Tree { votes = List.copyOf(votes); }
    }

    /** Storage precision of the fitted parameters, which also controls accumulation and comparison. */
    public record Precision(DataType thresholds, DataType weights, DataType base) {
        public Precision {
            require(supported(thresholds) && supported(weights) && supported(base), "Expected FLOAT32 or FLOAT64 tree parameters");
        }

        private static boolean supported(DataType type) {
            return type == DataType.FLOAT32 || type == DataType.FLOAT64;
        }
    }

    /** Branches and leaves share a single table: a null branch is a leaf, and children are table indices.
     *  AVERAGE adds the chosen votes in table order and divides the accumulated total by the tree count. */
    public static Tensor regress(Tensor input, Branch[] branches, List<Tree> trees, int targets,
                                 Precision precision, double[] base, Aggregate aggregate, ScoreTransform transform) {
        return scores(input, branches, trees, targets, precision, base, aggregate, transform, false);
    }

    public static Classification classify(Tensor input, Branch[] branches, List<Tree> trees, List<Long> labels,
                                          Precision precision, double[] base, ScoreTransform transform) {
        var result = classifyOrdinals(input, branches, trees, labels.size(), precision, base, transform);
        var predicted = labels.size() == 1
                ? Tensor.scalar(ScalarValue.int64(labels.getFirst())).expand(result.labels().descriptor().shape())
                : FittedModels.integerVector(labels).gather(result.labels(), 0);
        return new Classification(predicted, result.scores());
    }

    public static Classification classifyOrdinals(Tensor input, Branch[] branches, List<Tree> trees, int classes,
                                                  Precision precision, double[] base, ScoreTransform transform) {
        var scores = scores(input, branches, trees, classes, precision, base, Aggregate.SUM, transform, true);
        if (classes == 1) {
            var ordinal = Tensor.scalar(ScalarValue.int64(0));
            return new Classification(ordinal.expand(Shape.ofDimensions(scores.descriptor().shape().dimension(0))), scores);
        }
        var ranked = scores;
        if (transform == ScoreTransform.NONE || transform == ScoreTransform.SOFTMAX_ZERO || transform == ScoreTransform.PROBIT) {
            // Tie signed zeros for these score transforms.
            var zero = real(DataType.FLOAT32, 0);
            ranked = Tensor.where(scores.equalTo(zero), zero, scores);
        }
        return new Classification(ranked.argMax(1, false), scores);
    }

    private static Tensor scores(Tensor input, Branch[] branches, List<Tree> trees, int width, Precision precision,
                                 double[] base, Aggregate aggregate, ScoreTransform transform, boolean classifier) {
        var shape = input.descriptor().shape();
        var inputType = input.descriptor().dataType();
        require(shape.isRanked() && shape.rank() == 2 && !input.descriptor().hasLogicalFormat()
                        && (inputType == DataType.FLOAT32 || inputType == DataType.FLOAT64
                            || inputType == DataType.INT32 || inputType == DataType.INT64),
                "TreeEnsemble requires rank-two FLOAT32, FLOAT64, INT32, or INT64 input");
        require(width > 0 && (base.length == 0 || base.length == width) && !trees.isEmpty(),
                "TreeEnsemble requires a positive score width, a matching optional base, and at least one tree");
        long featureWidth = shape.dimension(1).staticSize().orElse(-1);
        for (var branch : branches) {
            if (branch == null) continue;
            require(branch.yes() >= 0 && branch.yes() < branches.length && branch.no() >= 0 && branch.no() < branches.length,
                    "TreeEnsemble child index outside the node table");
            require(branch.feature() >= 0 && (featureWidth < 0 || branch.feature() < featureWidth),
                    "TreeEnsemble feature index outside the input width: " + branch.feature());
        }
        int onlyVotedSlot = -2;
        for (var tree : trees) {
            require(tree.root() >= 0 && tree.root() < branches.length, "TreeEnsemble root index outside the node table");
            for (var vote : tree.votes()) {
                require(vote.leaf() >= 0 && vote.leaf() < branches.length && branches[vote.leaf()] == null,
                        "TreeEnsemble vote must refer to a leaf");
                require(vote.slot() >= 0 && vote.slot() < width, "TreeEnsemble vote index outside the output width");
                if (onlyVotedSlot == -2) onlyVotedSlot = vote.slot();
                else if (onlyVotedSlot != vote.slot()) onlyVotedSlot = -1;
            }
        }
        boolean compressed = classifier && width == 2 && onlyVotedSlot >= 0;
        require(!compressed || onlyVotedSlot == 0, "TreeEnsemble compressed binary scores require votes in slot zero");

        // Classifier casts integral features to FLOAT32; regression compares in FLOAT64.
        var comparisonType = inputType == DataType.FLOAT64 || (!classifier && !inputType.isFloating())
                || precision.thresholds() == DataType.FLOAT64 ? DataType.FLOAT64 : DataType.FLOAT32;
        var scoreType = (!classifier || width == 1) && (inputType == DataType.FLOAT64 || precision.weights() == DataType.FLOAT64)
                ? DataType.FLOAT64 : DataType.FLOAT32;
        var columns = lower(input, branches, trees, comparisonType, scoreType, width, aggregate,
                classifier && width > 1 && base.length != 0 ? base : null, precision.weights());
        if (compressed) {
            // The single stored score belongs to label slot 1, even though the vote index is 0.
            columns[1] = columns[0];
            columns[0] = transform == ScoreTransform.NONE || transform == ScoreTransform.PROBIT
                    ? real(scoreType, 1).sub(columns[1]) : columns[1].neg();
        }
        if ((!classifier || width == 1) && base.length != 0) {
            var baseType = precision.base() == DataType.FLOAT64 ? DataType.FLOAT64 : scoreType;
            for (int i = 0; i < width; i++) columns[i] = cast(columns[i], baseType).add(real(baseType, base[i]));
        }
        return cast(FittedModels.transform(matrix(columns, shape), transform), DataType.FLOAT32);
    }

    private static Tensor[] lower(Tensor input, Branch[] branches, List<Tree> trees, DataType comparisonType, DataType scoreType,
                                  int width, Aggregate aggregate, double[] initialBase, DataType weightPrecision) {
        var leaves = new Tensor[branches.length];
        var active = new Tensor[branches.length];
        var state = new byte[branches.length];
        var stack = new int[branches.length];
        var features = new HashMap<Long, Tensor>();
        var columns = new Tensor[width];
        double largest = scoreType == DataType.FLOAT64 ? Double.MAX_VALUE : Float.MAX_VALUE;
        if (initialBase == null) {
            Arrays.fill(columns, real(scoreType, switch (aggregate) {
                case MIN -> largest;
                case MAX -> -largest;
                default -> 0;
            }));
        } else {
            for (int i = 0; i < width; i++) columns[i] = real(scoreType, initialBase[i]);
        }
        var weightType = weightPrecision == DataType.FLOAT64 ? DataType.FLOAT64 : scoreType;
        for (var tree : trees) {
            int root = tree.root();
            if (branches[root] == null) state[root] = 3;
            else selectLeaf(input, branches, comparisonType, root, leaves, state, stack, features);

            // Accumulate the chosen leaf's votes in table order, including repeated votes for one score.
            for (var vote : tree.votes()) {
                require(state[vote.leaf()] == 3, "TreeEnsemble has votes at a leaf unreachable from its root");
                Tensor mask = null;
                if (branches[root] != null) {
                    mask = active[vote.leaf()];
                    if (mask == null) active[vote.leaf()] = mask = leaves[root].equalTo(leaves[vote.leaf()]);
                }
                int slot = vote.slot();
                var sum = columns[slot];
                var weight = real(weightType, vote.weight());
                columns[slot] = switch (aggregate) {
                    case SUM, AVERAGE -> {
                        var next = cast(cast(sum, weightType).add(weight), scoreType);
                        yield mask == null ? next : Tensor.where(mask, next, sum);
                    }
                    case MIN, MAX -> {
                        var improves = aggregate == Aggregate.MIN ? weight.lessThan(sum) : weight.greaterThan(sum);
                        yield Tensor.where(mask == null ? improves : mask.logicalAnd(improves), weight, sum);
                    }
                };
            }
        }
        for (byte mark : state) require(mark == 3, "TreeEnsemble has nodes unreachable from a tree root");
        if (aggregate == Aggregate.AVERAGE) {
            var treeCount = real(scoreType, trees.size());
            for (int i = 0; i < width; i++) columns[i] = columns[i].div(treeCount);
        }
        return columns;
    }

    // Each subtree returns only its selected leaf id; one traversal serves every target and vote.
    private static void selectLeaf(Tensor input, Branch[] branches, DataType type, int root, Tensor[] leaves,
                                   byte[] state, int[] stack, Map<Long, Tensor> features) {
        int depth = 1;
        stack[0] = root;
        while (depth != 0) {
            int node = stack[depth - 1];
            var branch = branches[node];
            if (branch == null) {
                leaves[node] = Tensor.scalar(ScalarValue.int32(node));
                state[node] = 3;
                depth--;
                continue;
            }
            int next;
            switch (state[node]++) {
                case 0 -> next = branch.yes();
                case 1 -> next = branch.no();
                default -> {
                    var yes = leaves[branch.yes()];
                    var no = leaves[branch.no()];
                    leaves[node] = yes == no ? yes : Tensor.where(matches(input, branch, type, features), yes, no);
                    depth--;
                    continue;
                }
            }
            if (state[next] == 3) continue;
            require(state[next] == 0, "TreeEnsemble cycle at node table index " + next);
            stack[depth++] = next;
        }
    }

    private static Tensor matrix(Tensor[] columns, Shape inputShape) {
        var batch = inputShape.dimension(0);
        if (Arrays.stream(columns).allMatch(column -> column.descriptor().shape().rank() == 0)) {
            var row = columns.length == 1 ? columns[0].expandDims(0) : Tensor.stack(0, columns);
            return row.expand(Shape.ofDimensions(batch, new StaticDimension(columns.length)));
        }
        var columnShape = Shape.ofDimensions(batch);
        for (int i = 0; i < columns.length; i++) {
            if (columns[i].descriptor().shape().rank() == 0) columns[i] = columns[i].expand(columnShape);
        }
        return columns.length == 1 ? columns[0].expandDims(1) : Tensor.stack(1, columns);
    }

    private static Tensor cast(Tensor value, DataType type) {
        return value.descriptor().dataType() == type ? value : value.cast(type);
    }
}
