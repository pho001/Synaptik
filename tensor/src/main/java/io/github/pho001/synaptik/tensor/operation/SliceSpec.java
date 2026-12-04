package io.github.pho001.synaptik.tensor.operation;

import java.util.HashSet;
import java.util.List;
import java.util.Objects;

/** Normalized start/length coordinates, preserving caller axis order and signed steps.
 * <p>Coordinates are normalized, not Python-style end bounds: coordinate j is start+j*step for 0 &lt;= j &lt; length. Empty selections use start zero. Axes are unique and non-negative; each non-empty last coordinate must remain non-negative. Source-extent upper bounds belong to inference. Exact signed-long overflow is rejected rather than wrapped.</p>
 * <pre>{@code
 * var slice = new SliceSpec(java.util.List.of(4L), java.util.List.of(3L),
 *         java.util.List.of(0), java.util.List.of(-2L));
 * // FLOAT32 [10,20,30,40,50], shape [5], selects [50,30,10], shape [3].
 * }</pre>

 * @param starts non-null per-selected-axis starting coordinates; an empty slice uses canonical start zero
 * @param lengths non-null per-selected-axis non-negative numbers of selected positions
 * @param axes ordered axes selecting the logical domain; inference validates rank bounds and uniqueness
 * @param steps non-null per-selected-axis non-zero signed coordinate increments
 */
public record SliceSpec(List<Long> starts, List<Long> lengths, List<Integer> axes, List<Long> steps) {
    /**
     * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
     *
     * @param starts non-null per-selected-axis starting coordinates; an empty slice uses canonical start zero
     * @param lengths non-null per-selected-axis non-negative numbers of selected positions
     * @param axes ordered axes selecting the logical domain; inference validates rank bounds and uniqueness
     * @param steps non-null per-selected-axis non-zero signed coordinate increments
     * @throws NullPointerException if required metadata or a copied list element is null
     * @throws IllegalArgumentException if stored numeric metadata or its cardinalities violate the descriptor constraints
     * @throws ArithmeticException if exact coordinate arithmetic overflows a signed long
     */
    public SliceSpec {
        Objects.requireNonNull(starts, "starts");
        Objects.requireNonNull(lengths, "lengths");
        Objects.requireNonNull(axes, "axes");
        Objects.requireNonNull(steps, "steps");
        if (starts.size() != lengths.size() || starts.size() != axes.size() || starts.size() != steps.size()) {
            throw new IllegalArgumentException("starts, lengths, axes, and steps must have matching sizes");
        }
        var seen = new HashSet<Integer>();
        for (int i = 0; i < starts.size(); i++) {
            long start = Objects.requireNonNull(starts.get(i), "starts[" + i + "]");
            long length = Objects.requireNonNull(lengths.get(i), "lengths[" + i + "]");
            int axis = Objects.requireNonNull(axes.get(i), "axes[" + i + "]");
            long step = Objects.requireNonNull(steps.get(i), "steps[" + i + "]");
            if (start < 0) throw new IllegalArgumentException("starts[" + i + "] must be non-negative: " + start);
            if (length < 0) throw new IllegalArgumentException("lengths[" + i + "] must be non-negative: " + length);
            if (axis < 0) throw new IllegalArgumentException("axes[" + i + "] must be non-negative: " + axis);
            if (!seen.add(axis)) throw new IllegalArgumentException("axes contains duplicate axis " + axis + " at index " + i);
            if (step == 0) throw new IllegalArgumentException("steps[" + i + "] must be non-zero: " + step);
            if (length == 0) {
                if (start != 0) throw new IllegalArgumentException("starts[" + i + "] must be zero when lengths[" + i + "] is zero: " + start);
            } else {
                long last = Math.addExact(start, Math.multiplyExact(Math.subtractExact(length, 1), step));
                if (last < 0) throw new IllegalArgumentException("last slice coordinate at index " + i + " must be non-negative: " + last);
            }
        }
        starts = List.copyOf(starts);
        lengths = List.copyOf(lengths);
        axes = List.copyOf(axes);
        steps = List.copyOf(steps);
    }
}
