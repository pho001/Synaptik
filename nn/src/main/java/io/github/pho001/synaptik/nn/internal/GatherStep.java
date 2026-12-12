package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.tensor.Tensor;
import java.util.Map;
import java.util.function.BinaryOperator;

/** A gather operation on data and indices, with its stored layer configuration. */
public record GatherStep(String kind, BinaryOperator<Tensor> operation, Map<String, String> attributes) {
    public static GatherStep gather(int axis) {
        return new GatherStep("gather", (data, indices) -> data.gather(indices, axis),
                Map.of("axis", Integer.toString(axis)));
    }

    public static GatherStep gatherElements(int axis) {
        return new GatherStep("gatherElements", (data, indices) -> data.gatherElements(indices, axis),
                Map.of("axis", Integer.toString(axis)));
    }

    public static GatherStep gatherNd(int batchDimensions) {
        return new GatherStep("gatherNd", (data, indices) -> data.gatherNd(indices, batchDimensions),
                Map.of("batchDimensions", Integer.toString(batchDimensions)));
    }
}
