package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/** Bounded presentation/selection options, independent of training configuration. */
record ViewOptions(String filter, DataType dtype, StateRole role, String state, String index,
                   long offset, int limit, String region, int node) {
    static final Set<String> FLAGS = Set.of("filter", "dtype", "role", "state", "index", "offset", "limit", "region", "node");

    ViewOptions {
        if (filter == null) filter = "";
        if (offset < 0) throw new IllegalArgumentException("offset must be nonnegative");
        if (limit < 1 || limit > 256) throw new IllegalArgumentException("limit must be between 1 and 256");
        if (node < -1) throw new IllegalArgumentException("node must be nonnegative");
        if (index != null && state == null) throw new IllegalArgumentException("--index requires --state");
        if (state != null && (region != null || node >= 0))
            throw new IllegalArgumentException("Select either a state tensor or an IR region/node");
    }

    static ViewOptions defaults() { return new ViewOptions("", null, null, null, null, 0, 64, null, -1); }

    static ViewOptions parse(Map<String, String> values) {
        if (values.containsKey("index") && values.containsKey("offset"))
            throw new IllegalArgumentException("--index and --offset are mutually exclusive");
        long offset = integer(values, "offset", 0);
        long limit = integer(values, "limit", values.containsKey("index") ? 1 : 64);
        long node = integer(values, "node", -1);
        if (limit < 1 || limit > 256 || node < -1 || node > Integer.MAX_VALUE
                || values.containsKey("node") && node < 0)
            throw new IllegalArgumentException("Invalid bounded limit or node index");
        return new ViewOptions(values.getOrDefault("filter", ""), enumeration(values, "dtype", DataType.class),
                enumeration(values, "role", StateRole.class), values.get("state"), values.get("index"),
                offset, (int) limit, values.get("region"), (int) node);
    }

    private static long integer(Map<String, String> values, String name, long fallback) {
        if (!values.containsKey(name)) return fallback;
        try { return Long.parseLong(values.get(name)); }
        catch (NumberFormatException failure) { throw new IllegalArgumentException("Invalid " + name, failure); }
    }

    private static <E extends Enum<E>> E enumeration(Map<String, String> values, String name, Class<E> type) {
        if (!values.containsKey(name)) return null;
        try { return Enum.valueOf(type, values.get(name).toUpperCase(Locale.ROOT)); }
        catch (IllegalArgumentException failure) { throw new IllegalArgumentException("Unknown " + name + ": " + values.get(name), failure); }
    }
}
