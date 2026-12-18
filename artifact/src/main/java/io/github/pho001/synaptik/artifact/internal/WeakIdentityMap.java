package io.github.pho001.synaptik.artifact.internal;

import java.lang.ref.Reference;
import java.lang.ref.ReferenceQueue;
import java.lang.ref.WeakReference;
import java.util.HashMap;
import java.util.Map;

/** Internal associations that live exactly as long as their specific immutable owner. */
final class WeakIdentityMap<K, V> {
    private final ReferenceQueue<K> expired = new ReferenceQueue<>();
    private final Map<Key<K>, V> entries = new HashMap<>();

    synchronized V get(K owner) {
        removeExpired();
        if (entries.isEmpty()) return null;
        var value = entries.get(new Key<>(owner, null));
        Reference.reachabilityFence(owner);
        return value;
    }

    synchronized void put(K owner, V value) {
        removeExpired();
        entries.put(new Key<>(owner, expired), value);
        Reference.reachabilityFence(owner);
    }

    private void removeExpired() {
        for (var key = expired.poll(); key != null; key = expired.poll()) entries.remove(key);
    }

    private static final class Key<K> extends WeakReference<K> {
        private final int hash;

        Key(K owner, ReferenceQueue<K> queue) {
            super(owner, queue);
            hash = System.identityHashCode(owner);
        }

        @Override public int hashCode() { return hash; }
        @Override public boolean equals(Object other) {
            var owner = get();
            return this == other || owner != null && other instanceof Key<?> key && owner == key.get();
        }
    }
}
