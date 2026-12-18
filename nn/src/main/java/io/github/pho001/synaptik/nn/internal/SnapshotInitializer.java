package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.nn.initialization.StateInitializer;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateSnapshot;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

/** A supplied model value, not a seed-based recipe for generating new state. */
public record SnapshotInitializer(StateSnapshot snapshot, StateEntry slot) implements StateInitializer {
    public MemorySegment data(StateEntry entry) {
        if (slot.role() != entry.role() || !slot.descriptor().equals(entry.descriptor()))
            throw new IllegalArgumentException("Incompatible snapshot state: " + entry.name());
        return snapshot.data(slot.name());
    }

    @Override public byte[] initialize(StateEntry entry, long seed) {
        return data(entry).toArray(ValueLayout.JAVA_BYTE);
    }
}
