package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Objects;

/** A concrete row-major tensor of immutable Unicode strings, including scalar and empty tensors. */
public final class StringTensorValue implements Value {
    private final ValueType.Text type;
    private final List<String> strings;

    private StringTensorValue(Shape shape, List<String> strings) {
        this.type = new ValueType.Text(shape);
        this.strings = strings;
    }

    /** Copies the ordered elements; the shape must be concrete and match the element count. */
    public static StringTensorValue of(Shape shape, List<String> strings) {
        requireCount(shape, Objects.requireNonNull(strings, "strings").size());
        var copy = List.copyOf(strings);
        for (String value : copy) {
            if (!validUnicode(value)) throw new IllegalArgumentException("String tensor element contains an unpaired surrogate");
        }
        return new StringTensorValue(shape, copy);
    }

    @Override public ValueType.Text type() { return type; }

    /** {@return the concrete tensor shape} */
    public Shape shape() { return type.shape(); }

    /** {@return the immutable list of strings in row-major order} */
    public List<String> strings() { return strings; }

    StringTensorValue reshape(Shape shape) {
        requireCount(shape, strings.size());
        return shape.equals(shape()) ? this : new StringTensorValue(shape, strings);
    }

    // The caller exclusively owns the array and has written only nonnull, canonical strings.
    static StringTensorValue adoptCanonical(Shape shape, String[] strings) {
        requireCount(shape, strings.length);
        return new StringTensorValue(shape, strings.length == 0 ? List.of()
                : Collections.unmodifiableList(Arrays.asList(strings)));
    }

    private static void requireCount(Shape shape, int count) {
        Objects.requireNonNull(shape, "shape");
        if (!shape.isFullyStatic() || shape.elementCount() != count) {
            throw new IllegalArgumentException("String tensor shape does not match its elements: " + shape);
        }
    }

    static boolean validUnicode(String text) {
        for (int i = 0; i < text.length(); i++) {
            char ch = text.charAt(i);
            if (Character.isHighSurrogate(ch)) {
                if (++i == text.length() || !Character.isLowSurrogate(text.charAt(i))) return false;
            } else if (Character.isLowSurrogate(ch)) return false;
        }
        return true;
    }
}
