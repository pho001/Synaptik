package io.github.pho001.synaptik.execution;

import java.util.LinkedHashMap;
import java.util.function.Consumer;

/** Access-ordered ownership of compiled variants, under the caller's runtime synchronization. */
final class SpecializationCache<K, V> implements AutoCloseable {
    private final int maximum;
    private final Consumer<V> release;
    private final LinkedHashMap<K, V> variants = new LinkedHashMap<>(8, .75f, true);
    private K lastKey;
    private V lastValue;

    /** The caller supplies its already validated positive bound. */
    SpecializationCache(int maximum, Consumer<V> release) {
        this.maximum = maximum;
        this.release = release;
    }

    K lastKey() { return lastKey; }
    V lastValue() { return lastValue; }
    int size() { return variants.size(); }

    /** Input admission may probe without changing eviction order. */
    boolean containsKey(K key) { return variants.containsKey(key); }

    V get(K key) {
        if (lastKey != null && lastKey.equals(key)) return lastValue;
        var selected = variants.get(key);
        if (selected != null) remember(key, selected);
        return selected;
    }

    /** Takes ownership of a newly compiled variant after a miss. */
    V retain(K key, V variant) {
        variants.put(key, variant);
        if (variants.size() > maximum) {
            var eldest = variants.pollFirstEntry();
            // Forget the previous fast-path hit before its lease can be released.
            remember(null, null);
            release.accept(eldest.getValue());
        }
        remember(key, variant);
        return variant;
    }

    private void remember(K key, V variant) {
        lastKey = key;
        lastValue = variant;
    }

    @Override public void close() {
        remember(null, null);
        Throwable failure = null;
        for (var variant : variants.values()) {
            try {
                release.accept(variant);
            } catch (RuntimeException | Error cleanup) {
                if (failure == null) failure = cleanup;
                else if (cleanup != failure) failure.addSuppressed(cleanup);
            }
        }
        variants.clear();
        if (failure instanceof RuntimeException exception) throw exception;
        if (failure instanceof Error error) throw error;
    }
}
