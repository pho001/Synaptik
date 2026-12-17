package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.ops.PoolingOps;
import java.util.Map;
import java.util.function.UnaryOperator;

/** Channels-first global pooling; only the declared spatial axes are reduced. */
public enum GlobalPooling {
    AVG_1D(1, true), AVG_2D(2, true), AVG_3D(3, true),
    MAX_1D(1, false), MAX_2D(2, false), MAX_3D(3, false);

    private final String kind;
    private final Map<String, String> attributes;
    private final UnaryOperator<Tensor> operation;

    GlobalPooling(int spatialDimensions, boolean average) {
        kind = (average ? "globalAveragePool" : "globalMaxPool") + spatialDimensions + "d";
        attributes = Map.of("spatialDimensions", Integer.toString(spatialDimensions));
        int expectedRank = spatialDimensions + 2;
        operation = input -> {
            var shape = input.descriptor().shape();
            if (!shape.isRanked() || shape.rank() != expectedRank)
                throw new IllegalArgumentException("Channels-first pooling requires rank " + expectedRank + "; actual="
                        + (shape.isRanked() ? shape.rank() : "unknown"));
            return PoolingOps.global(input, average, false);
        };
    }

    public String kind() { return kind; }
    public Map<String, String> attributes() { return attributes; }
    public UnaryOperator<Tensor> operation() { return operation; }

    public static GlobalPooling forKind(String kind) {
        return switch (kind) {
            case "globalAveragePool1d" -> AVG_1D;
            case "globalAveragePool2d" -> AVG_2D;
            case "globalAveragePool3d" -> AVG_3D;
            case "globalMaxPool1d" -> MAX_1D;
            case "globalMaxPool2d" -> MAX_2D;
            case "globalMaxPool3d" -> MAX_3D;
            default -> throw new IllegalArgumentException("Not a global pooling layer: " + kind);
        };
    }
}
