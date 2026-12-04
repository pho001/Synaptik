package io.github.pho001.synaptik.state;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Immutable declarations in canonical {@link String#compareTo} name order.
 * Equality includes names, roles, dtypes and extents, not just byte counts.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="stateRoundTrip"}
 */
public final class StateSchema {
    private final List<StateEntry> entries;
    private final Map<String, Integer> indices;

    /**
     * Copies and sorts declarations; an empty schema is valid.
     * @param entries nonnull declarations with unique exact names; input order is not retained
     * @throws IllegalArgumentException if two entries have the same name
     */
    public StateSchema(List<StateEntry> entries) {
        var sorted = new ArrayList<>(Objects.requireNonNull(entries, "entries"));
        sorted.forEach(entry -> Objects.requireNonNull(entry, "entry"));
        sorted.sort(Comparator.comparing(StateEntry::name));
        var byName = new HashMap<String, Integer>();
        for (int index = 0; index < sorted.size(); index++) {
            String name = sorted.get(index).name();
            if (byName.put(name, index) != null) {
                throw new IllegalArgumentException("Duplicate state name: " + name);
            }
        }
        this.entries = List.copyOf(sorted);
        this.indices = Map.copyOf(byName);
    }

    /** {@return immutable declarations in canonical name order} */
    public List<StateEntry> entries() {
        return entries;
    }

    /**
     * Resolves a stable path into canonical metadata order.
     * @param name exact, nonnull state path; no Unicode normalization is applied
     * @return zero-based index into {@link #entries()}
     * @throws IllegalArgumentException if the path is unknown
     */
    public int indexOf(String name) {
        Integer index = indices.get(Objects.requireNonNull(name, "name"));
        if (index == null) throw new IllegalArgumentException("Unknown state name: " + name);
        return index;
    }

    /**
     * Resolves a named declaration.
     * @param name exact path in this schema
     * @return immutable role/dtype/shape declaration
     * @throws IllegalArgumentException if the path is unknown
     */
    public StateEntry entry(String name) {
        return entries.get(indexOf(name));
    }

    /**
     * Compares canonical declarations, including names, roles, dtypes and shapes.
     * @param other object to compare; null and non-schema objects are unequal
     * @return true when both schemas contain exactly the same declarations
     */
    @Override
    public boolean equals(Object other) {
        return this == other || other instanceof StateSchema schema && entries.equals(schema.entries);
    }

    /** {@return hash of canonical declarations, consistent with schema equality} */
    @Override
    public int hashCode() {
        return entries.hashCode();
    }

    /** {@return diagnostic schema name followed by canonical declarations} */
    @Override
    public String toString() {
        return "StateSchema" + entries;
    }
}
