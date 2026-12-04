package io.github.pho001.synaptik.state;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.util.Objects;

/**
 * Stable, exactly preserved Unicode path and dense static logical value declaration.
 * For example, {@code new StateEntry("dense/weight", StateRole.PARAMETER,
 * new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)))} declares six float lanes, not storage.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="stateRoundTrip"}
 * @param name nonempty slash-separated path; no empty/dot/dotdot segments, backslashes or controls
 * @param role semantic parameter, buffer or RNG classification; does not choose storage or dtype
 * @param descriptor fully static logical dtype/shape with a nonoverflowing dense byte size
 */
public record StateEntry(String name, StateRole role, TensorDescriptor descriptor) {
    /**
     * Declares a named static dense value without allocating its payload.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="stateRoundTrip"}
     * @param name exact valid slash-separated Unicode path
     * @param role semantic classification preserved in schema identity
     * @param descriptor fully static dtype/shape with nonoverflowing signed-long byte count
     * @throws IllegalArgumentException if the path, static-shape or byte-count contract is violated
     */
    public StateEntry {
        Objects.requireNonNull(name, "name");
        Objects.requireNonNull(role, "role");
        Objects.requireNonNull(descriptor, "descriptor");
        validateName(name);
        if (!descriptor.shape().isFullyStatic()) {
            throw new IllegalArgumentException("State requires a static descriptor: " + name);
        }
        checkedByteSize(descriptor);
    }

    /**
     * {@return dense row-major byte count in native host lane order; BOOL occupies one byte}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="stateRoundTrip"}
     */
    public long byteSize() {
        return checkedByteSize(descriptor);
    }

    private static long checkedByteSize(TensorDescriptor descriptor) {
        try {
            return Math.multiplyExact(descriptor.shape().elementCount(),
                    descriptor.dataType().bitWidth() / Byte.SIZE);
        } catch (ArithmeticException exception) {
            throw new IllegalArgumentException("State shape or byte size exceeds signed 64-bit range", exception);
        }
    }

    /**
     * Validates a reusable state/model namespace without allocating any values.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="stateRoundTrip"}
     * @param name slash-separated Unicode path preserved exactly, without normalization
     * @throws IllegalArgumentException if the path is empty, malformed or contains forbidden segments/characters
     */
    public static void validateName(String name) {
        Objects.requireNonNull(name, "name");
        int segmentStart = 0;
        for (int index = 0; index <= name.length(); index++) {
            if (index == name.length() || name.charAt(index) == '/') {
                int length = index - segmentStart;
                if (length == 0 || (length == 1 && name.charAt(segmentStart) == '.')
                        || (length == 2 && name.charAt(segmentStart) == '.'
                        && name.charAt(segmentStart + 1) == '.')) {
                    throw new IllegalArgumentException("State name has an empty, dot or dotdot segment: " + name);
                }
                segmentStart = index + 1;
                continue;
            }
            char character = name.charAt(index);
            if (character == '\\' || Character.isISOControl(character)) {
                throw new IllegalArgumentException("State name contains a backslash or control character");
            }
            if (Character.isHighSurrogate(character)) {
                if (index + 1 >= name.length() || !Character.isLowSurrogate(name.charAt(index + 1))) {
                    throw new IllegalArgumentException("State name contains malformed UTF-16");
                }
                index++;
            } else if (Character.isLowSurrogate(character)) {
                throw new IllegalArgumentException("State name contains malformed UTF-16");
            }
        }
    }
}
