package io.github.pho001.synaptik.tensor.internal;

import io.github.pho001.synaptik.tensor.Tensor;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.Supplier;

/** Detects provenance-dependent Java callbacks during authored graph construction. */
public final class CallbackProvenance {
    // Tensor has identity equality. Copy-on-write registrations let concurrent readers
    // notify every overlapping capture, including reads on pre-existing worker threads.
    private static final ConcurrentHashMap<Tensor, List<CallbackProvenance>> ACTIVE = new ConcurrentHashMap<>();

    private volatile boolean observed;

    private CallbackProvenance() {}

    /** The observation survives any control flow inside the callback, including caught exceptions. */
    public static <T> T requireUnobserved(Collection<Tensor> inputs, Collection<Tensor> state, Supplier<T> callback) {
        var scope = new CallbackProvenance();
        var operands = Collections.newSetFromMap(new IdentityHashMap<Tensor, Boolean>());
        operands.addAll(inputs);
        operands.addAll(state);
        T result;
        try {
            for (Tensor operand : operands) {
                ACTIVE.compute(operand, (key, previous) -> {
                    if (previous == null) return List.of(scope);
                    var next = new ArrayList<>(previous);
                    next.add(scope);
                    return next;
                });
            }
            result = callback.get();
        } finally {
            for (Tensor operand : operands) {
                ACTIVE.computeIfPresent(operand, (key, previous) -> {
                    if (previous.size() == 1) return previous.getFirst() == scope ? null : previous;
                    var next = new ArrayList<>(previous);
                    next.remove(scope);
                    return next;
                });
            }
        }
        if (scope.observed)
            throw new UnsupportedOperationException("Java callback observes provenance of a declared operand");
        return result;
    }

    /** Records a public provenance inspection, with no tracking outside capture. */
    public static void observe(Tensor value) {
        if (ACTIVE.isEmpty()) return;
        var scopes = ACTIVE.get(value);
        if (scopes != null)
            for (var scope : scopes) scope.observed = true;
    }
}
