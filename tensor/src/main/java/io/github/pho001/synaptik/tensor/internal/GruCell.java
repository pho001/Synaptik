package io.github.pho001.synaptik.tensor.internal;

import io.github.pho001.synaptik.tensor.Tensor;

import java.util.function.IntFunction;

/** Canonical reset-after GRU arithmetic in the recurrent operation's working dtype. */
public final class GruCell {
    private GruCell() {}

    public interface Arithmetic<V> {
        V add(V a, V b);
        V subtract(V a, V b);
        V multiply(V a, V b);
        V sigmoid(V a);
        V tanh(V a);
    }

    public record Result<V>(V hidden, V reset, V update, V candidate, V recurrentCandidate) {}

    public static <V> Result<V> evaluate(Arithmetic<V> math, V previous, IntFunction<V> projected,
                                         IntFunction<V> recurrent) {
        var reset = math.sigmoid(math.add(projected.apply(0), recurrent.apply(0)));
        var update = math.sigmoid(math.add(projected.apply(1), recurrent.apply(1)));
        var recurrentCandidate = recurrent.apply(2);
        var candidate = math.tanh(math.add(projected.apply(2), math.multiply(reset, recurrentCandidate)));
        // The legacy primitive uses this order, not the ONNX weighted sum of two products.
        var hidden = math.add(candidate, math.multiply(update, math.subtract(previous, candidate)));
        return new Result<>(hidden, reset, update, candidate, recurrentCandidate);
    }

    private static final Arithmetic<Tensor> TENSOR = new Arithmetic<>() {
        @Override public Tensor add(Tensor a, Tensor b) { return a.add(b); }
        @Override public Tensor subtract(Tensor a, Tensor b) { return a.sub(b); }
        @Override public Tensor multiply(Tensor a, Tensor b) { return a.mul(b); }
        @Override public Tensor sigmoid(Tensor a) { return a.sigmoid(); }
        @Override public Tensor tanh(Tensor a) { return a.tanh(); }
    };

    public static Result<Tensor> evaluate(Tensor previous, Tensor projected, Tensor recurrent, long width) {
        return evaluate(TENSOR, previous, index -> gate(projected, index, width), index -> gate(recurrent, index, width));
    }

    private static Tensor gate(Tensor projection, int index, long width) {
        return projection.sliceAxis(1, index * width, (index + 1) * width);
    }
}
