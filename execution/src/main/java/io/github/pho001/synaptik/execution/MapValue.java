package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.ValueType;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.function.IntFunction;

/** An immutable associative value with declared key and element types, including when empty. */
public final class MapValue implements Value {
    private final ValueType.Associative type;
    private final Map<Object, Value> entries;

    private MapValue(ValueType.Associative type, Map<Object, Value> entries) {
        this.type = type;
        this.entries = entries;
    }

    /**
     * Copies entries in iteration order. Integral keys are {@link Long} values in the declared
     * range, with unsigned 64-bit keys represented by their exact raw long bits.
     */
    public static MapValue of(ValueType.Associative type, Map<?, ? extends Value> entries) {
        Objects.requireNonNull(type, "type");
        Objects.requireNonNull(entries, "entries");
        if (entries.isEmpty()) return new MapValue(type, Map.of());
        var copy = LinkedHashMap.<Object, Value>newLinkedHashMap(entries.size());
        entries.forEach((key, value) -> add(type, copy, key, value));
        return new MapValue(type, Collections.unmodifiableMap(copy));
    }

    static MapValue fromOrderedKeys(ValueType.Associative type, List<?> keys, IntFunction<? extends Value> valueAt) {
        if (keys.isEmpty()) return new MapValue(type, Map.of());
        var copy = LinkedHashMap.<Object, Value>newLinkedHashMap(keys.size());
        for (int i = 0; i < keys.size(); i++) add(type, copy, keys.get(i), valueAt.apply(i));
        return new MapValue(type, Collections.unmodifiableMap(copy));
    }

    private static void add(ValueType.Associative type, Map<Object, Value> entries, Object key, Value value) {
        if (!validKey(type.key(), key)) {
            throw new IllegalArgumentException("Map key " + key + " is not a valid " + type.key());
        }
        if (entries.putIfAbsent(key, ValueShapes.require(type.element(), value, "Map entry")) != null) {
            throw new IllegalArgumentException("Duplicate map key: " + key);
        }
    }

    @Override public ValueType.Associative type() { return type; }

    /** {@return the immutable map of entries} */
    public Map<Object, Value> entries() { return entries; }

    private static boolean validKey(ValueType.KeyType type, Object key) {
        if (type == ValueType.KeyType.STRING) return key instanceof String text && StringTensorValue.validUnicode(text);
        if (!(key instanceof Long number)) return false;
        long value = number;
        return switch (type) {
            case INT8 -> value >= Byte.MIN_VALUE && value <= Byte.MAX_VALUE;
            case INT16 -> value >= Short.MIN_VALUE && value <= Short.MAX_VALUE;
            case INT32 -> value >= Integer.MIN_VALUE && value <= Integer.MAX_VALUE;
            case UINT8 -> value >= 0 && value <= 0xff;
            case UINT16 -> value >= 0 && value <= 0xffff;
            case UINT32 -> value >= 0 && value <= 0xffff_ffffL;
            case INT64, UINT64 -> true;
            case STRING -> false;
        };
    }
}
