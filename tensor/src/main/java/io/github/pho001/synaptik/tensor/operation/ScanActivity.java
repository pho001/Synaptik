package io.github.pho001.synaptik.tensor.operation;

import io.github.pho001.synaptik.tensor.TensorProducer;
import java.util.*;

/**
 * Lexical presence control for a reverse scan. An absent cotangent is not numerical zero:
 * its arithmetic is not evaluated. Channels propagate presence through ordinary body routes;
 * the optional emission seed is present on every visited step. This contains no runtime state.
 * <p>Scopes refer to carry roots 0 through channelCount-1 and, when enabled, the emission root channelCount. Presence is a Boolean control property: an absent NaN-producing arithmetic route must not be replaced by arithmetic on a zero cotangent.</p>
 * <p>Semantic example (construction does not execute the described values):</p>
 * <pre>{@code
 * var activity = new ScanActivity(1, java.util.List.of(false),
 *         java.util.List.of(java.util.List.of(1)), true,
 *         java.util.Map.of(), java.util.Map.of(), java.util.Map.of());
 * boolean[] next = activity.nextPresence(new boolean[] {false});
 * // next[0] is true: root 1 is the always-present emission seed.
 * }</pre>

 * @param channelCount number of carry-presence channels, matching both carry metadata lists
 * @param initialPresence non-null initial presence bit per carry channel, defensively copied
 * @param nextCarryScopes non-null sorted root sets whose disjunction determines each next carry presence
 * @param emissionSeed whether the additional emission root is present on each visited step
 * @param operations non-null identity-keyed mapping from body producers to required presence roots
 * @param merges non-null identity-keyed mapping describing the two independently gated addition inputs
 * @param accumulators non-null identity-keyed mapping describing the presence roots of accumulated contributions
 */
public record ScanActivity(int channelCount, List<Boolean> initialPresence,
                           List<List<Integer>> nextCarryScopes, boolean emissionSeed,
                           Map<TensorProducer, List<Integer>> operations,
                           Map<TensorProducer, Merge> merges,
                           Map<TensorProducer, List<Integer>> accumulators) {
    /**
     * Presence scopes for the two contributions of a lexical merge; each scope is a disjunction of root-presence bits.
     * <pre>{@code
     * var merge = new ScanActivity.Merge(List.of(0), List.of(1));
     * // Left uses carry root 0; right uses root 1 (another carry or the emission seed).
     * // This is presence metadata, with no tensor dtype or shape.
     * }</pre>
     *
     * @param left non-null sorted root indices controlling presence of the left contribution
     * @param right non-null sorted root indices controlling presence of the right contribution
     */
    public record Merge(List<Integer> left, List<Integer> right) {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         * <pre>{@code
         * var merge = new ScanActivity.Merge(List.of(0), List.of());
         * // Left depends on root 0; the empty right scope is always absent.
         * }</pre>
         *
         * @param left non-null sorted root indices controlling presence of the left contribution
         * @param right non-null sorted root indices controlling presence of the right contribution
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public Merge { left = List.copyOf(left); right = List.copyOf(right); }
    }
    /**
     * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
     * <pre>{@code
     * var activity = new ScanActivity(1, List.of(false), List.of(List.of(1)), true,
     *         Map.of(), Map.of(), Map.of());
     * // One initially absent carry channel; emission root 1 activates its next state.
     * // Boolean presence metadata has no tensor dtype or shape.
     * }</pre>
     *
     * @param channelCount number of carry-presence channels, matching both carry metadata lists
     * @param initialPresence non-null initial presence bit per carry channel, defensively copied
     * @param nextCarryScopes non-null sorted root sets whose disjunction determines each next carry presence
     * @param emissionSeed whether the additional emission root is present on each visited step
     * @param operations non-null identity-keyed mapping from body producers to required presence roots
     * @param merges non-null identity-keyed mapping describing the two independently gated addition inputs
     * @param accumulators non-null identity-keyed mapping describing the presence roots of accumulated contributions
     * @throws NullPointerException if required metadata or a copied list element is null
     * @throws IllegalArgumentException if stored numeric metadata or its cardinalities violate the descriptor constraints
     */
    public ScanActivity {
        initialPresence = List.copyOf(initialPresence);
        nextCarryScopes = nextCarryScopes.stream().map(List::copyOf).toList();
        operations = snapshot(operations); accumulators = snapshot(accumulators);
        merges = Collections.unmodifiableMap(new IdentityHashMap<>(merges));
        if (channelCount < 0 || channelCount != initialPresence.size() || channelCount != nextCarryScopes.size())
            throw new IllegalArgumentException("scan activity channel cardinality mismatch");
        int roots = channelCount + (emissionSeed ? 1 : 0);
        for (List<Integer> scope : nextCarryScopes) validate(scope, roots);
        for (List<Integer> scope : operations.values()) validate(scope, roots);
        for (List<Integer> scope : accumulators.values()) validate(scope, roots);
        for (Merge merge : merges.values()) { validate(merge.left(), roots); validate(merge.right(), roots); }
    }
    private static Map<TensorProducer, List<Integer>> snapshot(Map<TensorProducer, List<Integer>> source) {
        var copy = new IdentityHashMap<TensorProducer, List<Integer>>();
        source.forEach((key, value) -> copy.put(Objects.requireNonNull(key), List.copyOf(value)));
        return Collections.unmodifiableMap(copy);
    }
    private static void validate(List<Integer> scope, int roots) {
        int previous = -1;
        for (int root : scope) {
            if (root <= previous || root >= roots) throw new IllegalArgumentException("invalid scan activity scope");
            previous = root;
        }
    }
    /**
     * Evaluates the disjunction of roots in a presence scope. Root channelCount denotes the fixed emission seed; other roots index carry presence. An empty scope is inactive.
     * <pre>{@code
     * var activity = new ScanActivity(1, List.of(false), List.of(List.of(1)), true,
     *         Map.of(), Map.of(), Map.of());
     * boolean carry = activity.active(List.of(0), new boolean[] {false}); // false
     * boolean seed = activity.active(List.of(1), new boolean[] {false});  // true
     * // Presence is Boolean control metadata, not a numerical tensor.
     * }</pre>
     *
     * @param scope validated sorted root indices belonging to this activity descriptor
     * @param presence current carry-presence array, with one entry per channel
     * @return true if any scope root is present
     */
    public boolean active(List<Integer> scope, boolean[] presence) {
        for (int root : scope) if (root == channelCount ? emissionSeed : presence[root]) return true;
        return false;
    }
    /**
     * Computes the next carry-presence vector by evaluating each next-carry scope against current roots. The input array is not mutated.
     * <pre>{@code
     * var activity = new ScanActivity(1, List.of(false), List.of(List.of(1)), true,
     *         Map.of(), Map.of(), Map.of());
     * boolean[] current = {false};
     * boolean[] next = activity.nextPresence(current); // {true}: emission root 1 is present.
     * // current remains {false}; these are Boolean controls, not tensor values.
     * }</pre>
     *
     * @param current current carry-presence array of exactly channelCount entries
     * @return new presence array in carry-channel order
     * @throws IllegalArgumentException if the current array length differs from channelCount
     */
    public boolean[] nextPresence(boolean[] current) {
        if (current.length != channelCount) throw new IllegalArgumentException("scan presence cardinality mismatch");
        boolean[] next = new boolean[channelCount];
        for (int i = 0; i < next.length; i++) next[i] = active(nextCarryScopes.get(i), current);
        return next;
    }
}
