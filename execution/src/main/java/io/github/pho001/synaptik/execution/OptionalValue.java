package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.ValueType;

import java.util.Objects;
import java.util.Optional;

/** A typed optional containing zero or one detached values. */
public final class OptionalValue implements Value {
    private final ValueType.OptionalValue type;
    private final Optional<Value> value;

    private OptionalValue(ValueType element, Optional<Value> value) {
        this.type = new ValueType.OptionalValue(element);
        this.value = value;
    }

    /** Creates an empty optional with the given element type. */
    public static OptionalValue empty(ValueType element) {
        return new OptionalValue(element, Optional.empty());
    }

    /** Creates a present optional; the element declaration must accept the value's type. */
    public static OptionalValue of(ValueType element, Value value) {
        Objects.requireNonNull(element, "element");
        return new OptionalValue(element, Optional.of(ValueShapes.require(element, value, "Optional element")));
    }

    @Override public ValueType.OptionalValue type() { return type; }

    /** {@return the contained value if present} */
    public Optional<Value> value() { return value; }
}
