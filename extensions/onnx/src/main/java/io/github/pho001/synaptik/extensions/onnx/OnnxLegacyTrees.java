package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.ml.FittedTreeVotes;
import io.github.pho001.synaptik.ml.FittedTreeVotes.Precision;
import io.github.pho001.synaptik.ml.FittedTreeVotes.Tree;
import io.github.pho001.synaptik.ml.FittedTreeVotes.Vote;
import io.github.pho001.synaptik.ml.FittedTrees.Aggregate;
import io.github.pho001.synaptik.ml.FittedTrees.Branch;
import io.github.pho001.synaptik.ml.FittedTrees.Comparison;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.function.Function;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;
import static java.util.Map.entry;

/** Lowers the vote tables of ai.onnx.ml TreeEnsembleClassifier and TreeEnsembleRegressor. */
final class OnnxLegacyTrees {
    private static final Map<String, AttributeType> COMMON = Map.ofEntries(
            entry("nodes_treeids", AttributeType.INTS), entry("nodes_nodeids", AttributeType.INTS),
            entry("nodes_featureids", AttributeType.INTS), entry("nodes_modes", AttributeType.STRINGS),
            entry("nodes_values", AttributeType.FLOATS), entry("nodes_hitrates", AttributeType.FLOATS),
            entry("nodes_truenodeids", AttributeType.INTS), entry("nodes_falsenodeids", AttributeType.INTS),
            entry("nodes_missing_value_tracks_true", AttributeType.INTS), entry("base_values", AttributeType.FLOATS),
            entry("post_transform", AttributeType.STRING));

    private OnnxLegacyTrees() {}

    static Function<List<Tensor>, List<Tensor>> decode(NodeProto node, List<Tensor> operands, long opset) {
        var kind = node.getOpType();
        require(opset >= 1 && opset <= 4, kind + " requires ai.onnx.ml opset 1–4 (deprecated at opset 5), got " + opset);
        boolean classifier = kind.equals("TreeEnsembleClassifier");
        require(classifier || kind.equals("TreeEnsembleRegressor"), "Unsupported historical tree operator: " + kind);
        require(node.getOutputCount() == (classifier ? 2 : 1) && node.getOutputList().stream().noneMatch(String::isEmpty),
                kind + (classifier ? " requires two outputs" : " requires one output"));
        require(operands.size() == 1 && operands.getFirst() != null, kind + " requires one input");
        var input = operands.getFirst();
        var shape = input.descriptor().shape();
        require(shape.isRanked() && shape.rank() == 2, kind + " requires a rank-two [batch, features] input");
        var inputType = input.descriptor().dataType();
        require(!input.descriptor().hasLogicalFormat() && (inputType == DataType.FLOAT32 || inputType == DataType.FLOAT64
                        || inputType == DataType.INT32 || inputType == DataType.INT64),
                kind + " requires FLOAT, DOUBLE, INT32, or INT64 input");

        String prefix = classifier ? "class_" : "target_";
        var attrs = OnnxMl.attributes(kind, node, schema(classifier, prefix, opset));
        var labels = attrs.get("classlabels_int64s");
        var stringLabels = attrs.get("classlabels_strings");
        int width;
        if (classifier) {
            require(stringLabels == null || labels == null, kind + " cannot specify both integer and string labels");
            width = stringLabels != null ? stringLabels.getStringsCount() : labels == null ? 0 : labels.getIntsCount();
            require(width > 0, kind + " requires at least one class label");
        } else {
            long targets = required(attrs, "n_targets").getI();
            require(targets > 0 && targets <= Integer.MAX_VALUE, kind + " n_targets must be a positive addressable width");
            width = (int) targets;
        }
        var aggregate = aggregate(text(attrs, "aggregate_function", "SUM"));
        var transform = OnnxMl.scoreTransform(text(attrs, "post_transform", "NONE"), kind);
        var thresholds = realVector(attrs, "nodes_values");
        var weights = realVector(attrs, prefix + "weights");
        var base = realVector(attrs, "base_values");
        if (base != null) length("base_values", base.size(), width);
        var forest = forest(attrs, prefix, width, thresholds, weights);
        var precision = new Precision(precision(thresholds), precision(weights), precision(base));
        var baseValues = new double[base == null ? 0 : base.size()];
        for (int i = 0; i < baseValues.length; i++) baseValues[i] = base.get(i);
        if (!classifier) return inputs -> List.of(FittedTreeVotes.regress(inputs.getFirst(), forest.branches(), forest.trees(),
                width, precision, baseValues, aggregate, transform));
        if (stringLabels != null)
            return inputs -> FittedTreeVotes.classifyOrdinals(inputs.getFirst(), forest.branches(), forest.trees(), width,
                    precision, baseValues, transform).outputs();
        var classes = labels.getIntsList();
        return inputs -> FittedTreeVotes.classify(inputs.getFirst(), forest.branches(), forest.trees(),
                classes, precision, baseValues, transform).outputs();
    }

    private static Map<String, AttributeType> schema(boolean classifier, String prefix, long opset) {
        var schema = new HashMap<>(COMMON);
        schema.put(prefix + "treeids", AttributeType.INTS);
        schema.put(prefix + "nodeids", AttributeType.INTS);
        schema.put(prefix + "ids", AttributeType.INTS);
        schema.put(prefix + "weights", AttributeType.FLOATS);
        if (classifier) {
            schema.put("classlabels_int64s", AttributeType.INTS);
            schema.put("classlabels_strings", AttributeType.STRINGS);
        } else {
            schema.put("n_targets", AttributeType.INT);
            schema.put("aggregate_function", AttributeType.STRING);
        }
        if (opset >= 3) {
            schema.put("nodes_values_as_tensor", AttributeType.TENSOR);
            schema.put("nodes_hitrates_as_tensor", AttributeType.TENSOR);
            schema.put("base_values_as_tensor", AttributeType.TENSOR);
            schema.put(prefix + "weights_as_tensor", AttributeType.TENSOR);
        }
        return schema;
    }

    private static Aggregate aggregate(String name) {
        try {
            return Aggregate.valueOf(name);
        } catch (IllegalArgumentException invalid) {
            throw new IllegalArgumentException("Invalid TreeEnsemble aggregate_function: " + name, invalid);
        }
    }

    private static Comparison comparison(String mode) {
        return switch (mode) {
            case "LEAF" -> null;
            case "BRANCH_LEQ" -> Comparison.LEQ;
            case "BRANCH_LT" -> Comparison.LT;
            case "BRANCH_GTE" -> Comparison.GTE;
            case "BRANCH_GT" -> Comparison.GT;
            case "BRANCH_EQ" -> Comparison.EQ;
            case "BRANCH_NEQ" -> Comparison.NEQ;
            default -> throw new IllegalArgumentException("Invalid TreeEnsemble nodes_modes value: " + mode);
        };
    }

    private static DataType precision(Reals values) {
        return values != null && values.isDouble() ? DataType.FLOAT64 : DataType.FLOAT32;
    }

    private record NodeId(long tree, long node) {}
    private record DecodedTree(int root, List<Vote> votes) {}
    private record Forest(Branch[] branches, List<Tree> trees) {}

    private static Forest forest(Map<String, AttributeProto> attrs, String prefix, int width,
                                 Reals splits, Reals weights) {
        var treeIds = required(attrs, "nodes_treeids");
        int count = treeIds.getIntsCount();
        require(count > 0, "TreeEnsemble requires at least one tree node");
        var nodeIds = ints(attrs, "nodes_nodeids", count, true);
        var modes = required(attrs, "nodes_modes");
        length("nodes_modes", modes.getStringsCount(), count);
        var features = ints(attrs, "nodes_featureids", count, false);
        var yesIds = ints(attrs, "nodes_truenodeids", count, false);
        var noIds = ints(attrs, "nodes_falsenodeids", count, false);
        var missing = ints(attrs, "nodes_missing_value_tracks_true", count, false);
        if (splits != null) length("nodes_values", splits.size(), count);
        var hitrates = realVector(attrs, "nodes_hitrates");
        if (hitrates != null) length("nodes_hitrates", hitrates.size(), count); // Optional, non-semantic hint.

        var indices = new HashMap<NodeId, Integer>();
        var trees = new TreeMap<Long, DecodedTree>();
        for (int i = 0; i < count; i++) {
            long tree = treeIds.getInts(i), node = nodeIds.getInts(i);
            require(indices.putIfAbsent(new NodeId(tree, node), i) == null,
                    "Duplicate TreeEnsemble node id " + node + " in tree " + tree);
            if (!trees.containsKey(tree)) trees.put(tree, new DecodedTree(i, new ArrayList<>()));
        }
        var branches = new Branch[count];
        for (int i = 0; i < count; i++) {
            long missingFlag = missing == null ? 0 : missing.getInts(i);
            require(missingFlag == 0 || missingFlag == 1, "TreeEnsemble missing-value flags must be zero or one");
            var mode = comparison(modes.getStrings(i).toStringUtf8());
            if (mode == null) continue;
            require(features != null && yesIds != null && noIds != null && splits != null,
                    "TreeEnsemble branches require feature, true/false child and threshold tables");
            long feature = features.getInts(i), tree = treeIds.getInts(i);
            int yes = nodeIndex(indices, tree, yesIds.getInts(i), "nodes_truenodeids");
            int no = nodeIndex(indices, tree, noIds.getInts(i), "nodes_falsenodeids");
            branches[i] = new Branch(yes, no, feature, mode, splits.get(i), missingFlag == 1, List.of());
        }

        require(weights != null, "TreeEnsemble requires " + prefix + "weights or its tensor form");
        int votes = weights.size();
        var voteTrees = ints(attrs, prefix + "treeids", votes, true);
        var voteNodes = ints(attrs, prefix + "nodeids", votes, true);
        var voteSlots = ints(attrs, prefix + "ids", votes, true);
        for (int i = 0; i < votes; i++) {
            long tree = voteTrees.getInts(i), slot = voteSlots.getInts(i);
            int leaf = nodeIndex(indices, tree, voteNodes.getInts(i), prefix + "nodeids");
            require(branches[leaf] == null, "TreeEnsemble " + prefix + "nodeids votes must refer to leaves");
            require(slot >= 0 && slot < width, "TreeEnsemble " + prefix + "ids index outside the score width: " + slot);
            trees.get(tree).votes().add(new Vote(leaf, (int) slot, weights.get(i)));
        }
        return new Forest(branches, trees.values().stream().map(tree -> new Tree(tree.root(), tree.votes())).toList());
    }

    private static int nodeIndex(Map<NodeId, Integer> indices, long tree, long node, String attribute) {
        var index = indices.get(new NodeId(tree, node));
        require(index != null, "TreeEnsemble " + attribute + " references unknown node " + node + " in tree " + tree);
        return index;
    }

    private static AttributeProto required(Map<String, AttributeProto> attrs, String name) {
        var attr = attrs.get(name);
        require(attr != null, "TreeEnsemble requires " + name);
        return attr;
    }

    private static AttributeProto ints(Map<String, AttributeProto> attrs, String name, int expected, boolean required) {
        var attr = required ? required(attrs, name) : attrs.get(name);
        if (attr != null) length(name, attr.getIntsCount(), expected);
        return attr;
    }

    private static void length(String name, int actual, int expected) {
        require(actual == expected, "TreeEnsemble " + name + " length must be " + expected + ", got " + actual);
    }

    private static String text(Map<String, AttributeProto> attrs, String name, String fallback) {
        var attr = attrs.get(name);
        return attr == null ? fallback : attr.getS().toStringUtf8();
    }

    private record Reals(AttributeProto list, OnnxTensor type, ByteBuffer bytes) {
        int size() { return list != null ? list.getFloatsCount() : bytes.capacity() / type.width; }
        boolean isDouble() { return type == OnnxTensor.FLOAT64; }
        double get(int index) {
            if (list != null) return list.getFloats(index);
            return isDouble() ? bytes.getDouble(index * type.width) : bytes.getFloat(index * type.width);
        }
    }

    private static Reals realVector(Map<String, AttributeProto> attrs, String name) {
        var list = attrs.get(name);
        var tensorAttr = attrs.get(name + "_as_tensor");
        require(list == null || tensorAttr == null, "TreeEnsemble accepts only one of " + name + " and " + name + "_as_tensor");
        if (tensorAttr == null) return list == null ? null : new Reals(list, OnnxTensor.FLOAT32, null);
        var tensor = tensorAttr.getT();
        var type = tensor.getDataType() == OnnxTensor.FLOAT64.number ? OnnxTensor.FLOAT64 : OnnxTensor.FLOAT32;
        require(tensor.getDataType() == type.number, "TreeEnsemble " + tensorAttr.getName() + " must have FLOAT or DOUBLE dtype");
        require(tensor.getDimsCount() == 1 && tensor.getDims(0) >= 0 && tensor.getDims(0) <= Integer.MAX_VALUE / type.width,
                "TreeEnsemble " + tensorAttr.getName() + " must be an inline rank-one tensor of addressable size");
        try {
            return new Reals(null, type, ByteBuffer.wrap(type.initializer(tensor, (int) tensor.getDims(0) * type.width))
                    .order(ByteOrder.nativeOrder()));
        } catch (IllegalArgumentException cause) {
            throw new IllegalArgumentException("Invalid TreeEnsemble " + tensorAttr.getName() + " tensor: " + cause.getMessage(), cause);
        }
    }
}
