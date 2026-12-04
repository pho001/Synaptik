package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.Objects;
import java.util.OptionalLong;

/**
 * Detached row-major lanes from one saved or coherently committed state value.
 *
 * <p>Consumer example (explicit initialization and ownership):</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="stateWindow"}
 * @param name exact nonblank publication or state-entry name; names are not pattern-matched
 * @param descriptor original complete state tensor declaration, retaining its dtype and unflattened shape rather than the returned window shape
 * @param offset zero-based flattened row-major element offset, in lanes rather than bytes
 * @param values one detached HostValue containing the requested row-major lane window, with the original dtype and rank-one shape [count], where count is at most 256
 * @param stateVersion optional process-local live commit sequence; absent for a slice read from a detached saved snapshot
 * @see io.github.pho001.synaptik.execution.Execution
 */
public record StateSlice(String name, TensorDescriptor descriptor, long offset,
                         HostValue values, OptionalLong stateVersion) {
    /**
     * Validates and snapshots the immutable StateSlice components described by this record.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="stateWindow"}
     * @param name exact nonblank publication or state-entry name; names are not pattern-matched
     * @param descriptor original complete state tensor declaration, retaining its dtype and unflattened shape rather than the returned window shape
     * @param offset zero-based flattened row-major element offset, in lanes rather than bytes
     * @param values one detached HostValue containing the requested row-major lane window, with the original dtype and rank-one shape [count], where count is at most 256
     * @param stateVersion optional process-local live commit sequence; absent for a slice read from a detached saved snapshot
     * @throws IllegalArgumentException if the documented scalar ranges, schema, count, or cross-field invariants are violated
     */
    public StateSlice {
        Objects.requireNonNull(name, "name");
        Objects.requireNonNull(values, "values");
        Objects.requireNonNull(stateVersion, "stateVersion");
        long count = values.descriptor().shape().elementCount();
        if (count > 256) throw new IllegalArgumentException("State slices contain at most 256 lanes");
        validateRange(descriptor, offset, (int) count);
        if (!values.descriptor().equals(descriptor.withShape(Shape.of(count)))) {
            throw new IllegalArgumentException("State slice values must be flattened lanes of the original dtype");
        }
        if (stateVersion.isPresent() && stateVersion.getAsLong() < 0) {
            throw new IllegalArgumentException("State version must be nonnegative");
        }
    }

    /**
     * Copies up to 256 flattened lanes from detached saved state without a runtime or live state-version claim.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ExtensionExamples" region="boundedInspection"}
     * @param snapshot detached saved named tensor values from which the bounded lane window is copied, without a runtime or live session version
     * @param name exact existing named state entry whose flattened lanes should be inspected
     * @param offset zero-based flattened row-major element offset, in lanes rather than bytes
     * @param count number of contiguous flattened lanes to copy, from 0 through 256 inclusive
     * @return detached flattened lanes with no live state-version claim
     */
    public static StateSlice from(StateSnapshot snapshot, String name, long offset, int count) {
        Objects.requireNonNull(snapshot, "snapshot");
        TensorDescriptor descriptor = snapshot.schema().entry(name).descriptor();
        validateRange(descriptor, offset, count);
        int width = descriptor.dataType().bitWidth() / Byte.SIZE;
        HostValue values = HostValue.copyOf(descriptor.withShape(Shape.of(count)),
                snapshot.data(name).asSlice(Math.multiplyExact(offset, width), (long) count * width));
        return new StateSlice(name, descriptor, offset, values, OptionalLong.empty());
    }

    static void validateRange(TensorDescriptor descriptor, long offset, int count) {
        Objects.requireNonNull(descriptor, "descriptor");
        if (!descriptor.shape().isFullyStatic()) throw new IllegalArgumentException("State shape must be concrete");
        if (count < 0 || count > 256) throw new IllegalArgumentException("State slice count must be between 0 and 256");
        long size;
        try { size = descriptor.shape().elementCount(); }
        catch (ArithmeticException overflow) { throw new IllegalArgumentException("State shape exceeds the long range", overflow); }
        if (offset < 0 || offset > size || count > size - offset) {
            throw new IllegalArgumentException("State slice lies outside the tensor");
        }
    }
}
