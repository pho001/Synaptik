package io.github.pho001.synaptik.training.internal;

import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.training.optimizer.ParameterGroup;

import java.util.HashSet;
import java.util.List;
import java.util.Set;

/** Selection rules shared by preflight, capture and frozen training steps. */
public final class ParameterSelection {
    private ParameterSelection() {}

    /** Returns the selected paths for checking conflicts with explicit state updates. */
    public static Set<String> validate(StateSchema schema, List<String> parameters, List<ParameterGroup> parameterGroups) {
        if (parameters.isEmpty()) throw new IllegalArgumentException("parameters must not be empty");
        var selected = new HashSet<String>();
        for (String name : parameters) {
            if (!selected.add(name)) throw new IllegalArgumentException("duplicate selected parameter: " + name);
            var entry = schema.entry(name);
            if (entry.role() != StateRole.PARAMETER || !entry.descriptor().dataType().isFloating()
                    || !entry.descriptor().shape().isFullyStatic()) {
                throw new IllegalArgumentException("selected parameter must be floating static PARAMETER state: " + name);
            }
        }
        if (parameterGroups.isEmpty()) return selected;
        var grouped = new HashSet<String>();
        for (ParameterGroup group : parameterGroups) {
            for (String name : group.paths()) {
                if (!selected.contains(name)) {
                    throw new IllegalArgumentException("group path is not a selected parameter: " + name);
                }
                if (!grouped.add(name)) throw new IllegalArgumentException("overlapping parameter group: " + name);
            }
        }
        return selected;
    }
}
