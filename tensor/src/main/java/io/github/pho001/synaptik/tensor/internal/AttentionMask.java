package io.github.pho001.synaptik.tensor.internal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;

/** Causal visibility for dense attention with zero-based query and key positions. */
public final class AttentionMask {
    private AttentionMask() {}

    public static Tensor causal(Shape scores, Tensor allowed) {
        Tensor queryIndex = Tensor.iota(scores, -2, DataType.INT64);
        Tensor keyIndex = Tensor.iota(scores, -1, DataType.INT64);
        return causal(queryIndex, keyIndex, allowed);
    }

    /** Positions may also be broadcastable ranges built from runtime lengths. */
    public static Tensor causal(Tensor queryIndex, Tensor keyIndex, Tensor allowed) {
        Tensor causal = keyIndex.lessOrEqual(queryIndex);
        return allowed == null ? causal : allowed.logicalAnd(causal);
    }
}
