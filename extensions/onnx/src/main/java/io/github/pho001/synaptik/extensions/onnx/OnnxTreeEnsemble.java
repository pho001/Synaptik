package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.ml.FittedModels.ScoreTransform;
import io.github.pho001.synaptik.ml.FittedTrees;
import io.github.pho001.synaptik.ml.FittedTrees.Aggregate;
import io.github.pho001.synaptik.ml.FittedTrees.Branch;
import io.github.pho001.synaptik.ml.FittedTrees.Comparison;
import io.github.pho001.synaptik.ml.FittedTrees.Leaf;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import java.util.ArrayList;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;
import java.util.Map;
import java.util.function.Function;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;
import static java.util.Map.entry;

/** Lowers ai.onnx.ml TreeEnsemble-5 decision paths and scores to native tensor operations. */
final class OnnxTreeEnsemble {
    private static final String KIND = "TreeEnsemble";
    private static final Comparison[] MODE_CODES = {Comparison.LEQ, Comparison.LT, Comparison.GTE,
            Comparison.GT, Comparison.EQ, Comparison.NEQ, Comparison.MEMBER};
    private static final Map<String, AttributeType> SCHEMA = Map.ofEntries(
            entry("aggregate_function", AttributeType.INT), entry("post_transform", AttributeType.INT),
            entry("n_targets", AttributeType.INT), entry("tree_roots", AttributeType.INTS),
            entry("nodes_featureids", AttributeType.INTS), entry("nodes_modes", AttributeType.TENSOR),
            entry("nodes_splits", AttributeType.TENSOR), entry("nodes_hitrates", AttributeType.TENSOR),
            entry("nodes_truenodeids", AttributeType.INTS), entry("nodes_falsenodeids", AttributeType.INTS),
            entry("nodes_trueleafs", AttributeType.INTS), entry("nodes_falseleafs", AttributeType.INTS),
            entry("nodes_missing_value_tracks_true", AttributeType.INTS), entry("membership_values", AttributeType.TENSOR),
            entry("leaf_targetids", AttributeType.INTS), entry("leaf_weights", AttributeType.TENSOR));

    private OnnxTreeEnsemble() {}

    static Function<List<Tensor>, List<Tensor>> decode(NodeProto node, List<Tensor> inputs, long opset) {
        require(opset == 5, "TreeEnsemble requires ai.onnx.ml opset 5, got " + opset);
        require(node.getOutputCount() == 1 && !node.getOutput(0).isEmpty(), "TreeEnsemble requires one output");
        require(inputs.size() == 1 && inputs.getFirst() != null, "TreeEnsemble requires one input");
        var input = inputs.getFirst();
        var shape = input.descriptor().shape();
        require(shape.isRanked() && shape.rank() == 2, "TreeEnsemble requires a rank-two [batch, features] input");
        var type = input.descriptor().dataType();
        require(!input.descriptor().hasLogicalFormat()
                        && (type == DataType.FLOAT16 || type == DataType.FLOAT32 || type == DataType.FLOAT64),
                "TreeEnsemble requires FLOAT16, FLOAT, or DOUBLE data");
        var attrs = OnnxMl.attributes(KIND, node, SCHEMA);
        var aggregate = switch (index(integer(attrs, "aggregate_function", 1), 4, "aggregate_function")) {
            case 0 -> Aggregate.AVERAGE;
            case 1 -> Aggregate.SUM;
            case 2 -> Aggregate.MIN;
            case 3 -> Aggregate.MAX;
            default -> throw new AssertionError();
        };
        var transform = switch (index(integer(attrs, "post_transform", 0), 5, "post_transform")) {
            case 0 -> ScoreTransform.NONE;
            case 1 -> ScoreTransform.SOFTMAX;
            case 2 -> ScoreTransform.LOGISTIC;
            case 3 -> ScoreTransform.SOFTMAX_ZERO;
            case 4 -> ScoreTransform.PROBIT;
            default -> throw new AssertionError();
        };
        var forest = forest(attrs, OnnxTensor.of(type));
        return operands -> List.of(FittedTrees.predict(operands.getFirst(), forest.targets(), forest.roots(),
                forest.branches(), forest.leaves(), aggregate, transform));
    }

    private record Forest(long targets, int[] roots, List<Branch> branches, List<Leaf> leaves) {}

    private static Forest forest(Map<String, AttributeProto> attrs, OnnxTensor format) {
        var splits = vector(required(attrs, "nodes_splits"), format, -1);
        int nodes = splits.size();
        var modes = vector(required(attrs, "nodes_modes"), OnnxTensor.UINT8, nodes);
        var features = integers(attrs, "nodes_featureids", nodes);
        var missing = attrs.get("nodes_missing_value_tracks_true");
        if (missing != null) checkLength(missing.getName(), missing.getIntsCount(), nodes);
        var hitrates = attrs.get("nodes_hitrates");
        if (hitrates != null) vector(hitrates, OnnxTensor.FLOAT32, nodes); // An optional performance hint.
        var membership = attrs.get("membership_values");
        var members = membership == null ? null : vector(membership, format, -1);

        var trueIds = integers(attrs, "nodes_truenodeids", nodes);
        var falseIds = integers(attrs, "nodes_falsenodeids", nodes);
        var trueLeaves = integers(attrs, "nodes_trueleafs", nodes);
        var falseLeaves = integers(attrs, "nodes_falseleafs", nodes);
        var leafWeights = vector(required(attrs, "leaf_weights"), format, -1);
        int leaves = leafWeights.size();
        require(leaves > 0, "TreeEnsemble requires at least one leaf");
        var leafTargets = integers(attrs, "leaf_targetids", leaves);
        var declaredTargets = attrs.get("n_targets");
        long targets = declaredTargets == null ? 0 : declaredTargets.getI();
        require(declaredTargets == null || targets > 0, "TreeEnsemble n_targets must be positive");
        var leafTable = new ArrayList<Leaf>(leaves);
        for (int i = 0; i < leaves; i++) {
            long target = leafTargets.getInts(i);
            if (target < 0 || target == Long.MAX_VALUE || declaredTargets != null && target >= targets)
                throw new IllegalArgumentException("TreeEnsemble leaf_targetids index outside the target range: " + target);
            if (declaredTargets == null) targets = Math.max(targets, target + 1);
            leafTable.add(new Leaf(target, leafWeights.real(i)));
        }
        var rootIds = required(attrs, "tree_roots");
        int[] roots = new int[rootIds.getIntsCount()];
        require(roots.length != 0, "TreeEnsemble requires at least one tree root");
        for (int i = 0; i < roots.length; i++) roots[i] = index(rootIds.getInts(i), nodes, "tree_roots");

        var branches = new ArrayList<Branch>(nodes);
        int memberCursor = 0;
        for (int i = 0; i < nodes; i++) {
            int yes = child(trueIds, trueLeaves, i, nodes, leaves);
            int no = child(falseIds, falseLeaves, i, nodes, leaves);
            boolean missingTrue = flag(missing, i);
            var mode = MODE_CODES[index(modes.code(i), MODE_CODES.length, "nodes_modes")];
            List<Double> set = List.of();
            if (mode == Comparison.MEMBER) {
                require(members != null, "TreeEnsemble membership_values is required for BRANCH_MEMBER");
                var entries = new ArrayList<Double>();
                while (memberCursor < members.size()) {
                    double value = members.real(memberCursor);
                    if (Double.isNaN(value)) break;
                    entries.add(value);
                    memberCursor++;
                }
                require(memberCursor < members.size(), "TreeEnsemble membership sets must each end with a NaN delimiter");
                memberCursor++;
                set = entries;
            }
            branches.add(new Branch(yes, no, features.getInts(i), mode, splits.real(i), missingTrue, set));
        }
        require(members == null || memberCursor == members.size(), "TreeEnsemble membership_values has extra entries");
        return new Forest(targets, roots, branches, leafTable);
    }

    private static long integer(Map<String, AttributeProto> attrs, String name, long fallback) {
        var attr = attrs.get(name);
        return attr == null ? fallback : attr.getI();
    }

    private static AttributeProto required(Map<String, AttributeProto> attrs, String name) {
        var attr = attrs.get(name);
        if (attr == null) throw new IllegalArgumentException("TreeEnsemble requires " + name);
        return attr;
    }

    private static AttributeProto integers(Map<String, AttributeProto> attrs, String name, int length) {
        var attr = required(attrs, name);
        checkLength(name, attr.getIntsCount(), length);
        return attr;
    }

    private static void checkLength(String name, int length, int expected) {
        if (length != expected)
            throw new IllegalArgumentException("TreeEnsemble " + name + " length must be " + expected + ", got " + length);
    }

    private static int index(long value, int limit, String name) {
        if (value < 0 || value >= limit)
            throw new IllegalArgumentException("TreeEnsemble " + name + " value outside [0, " + limit + "): " + value);
        return (int) value;
    }

    private static boolean flag(AttributeProto attr, int node) {
        return attr != null && index(attr.getInts(node), 2, attr.getName()) != 0;
    }

    private static int child(AttributeProto indices, AttributeProto flags, int node, int nodes, int leaves) {
        boolean leaf = flag(flags, node);
        int child = index(indices.getInts(node), leaf ? leaves : nodes, indices.getName());
        return leaf ? ~child : child;
    }

    private record Vector(OnnxTensor format, ByteBuffer bytes) {
        int size() { return bytes.capacity() / format.width; }
        int code(int i) { return bytes.getInt(i * Integer.BYTES); }
        double real(int i) {
            int offset = i * format.width;
            return switch (format) {
                case FLOAT16 -> Float.float16ToFloat(bytes.getShort(offset));
                case FLOAT32 -> bytes.getFloat(offset);
                case FLOAT64 -> bytes.getDouble(offset);
                default -> throw new AssertionError(format);
            };
        }
    }

    private static Vector vector(AttributeProto attr, OnnxTensor format, int expected) {
        var tensor = attr.getT();
        var name = attr.getName();
        require(tensor.getDataType() == format.number, "TreeEnsemble " + name + " must have dtype " + format);
        require(tensor.getDimsCount() == 1 && tensor.getDims(0) >= 0 && tensor.getDims(0) <= Integer.MAX_VALUE / format.width,
                "TreeEnsemble " + name + " must be a rank-one tensor of addressable size");
        int length = (int) tensor.getDims(0);
        if (expected >= 0) checkLength(name, length, expected);
        try {
            return new Vector(format, ByteBuffer.wrap(format.initializer(tensor, length * format.width)).order(ByteOrder.nativeOrder()));
        } catch (IllegalArgumentException cause) {
            throw new IllegalArgumentException("Invalid TreeEnsemble " + name + " tensor: " + cause.getMessage(), cause);
        }
    }
}
