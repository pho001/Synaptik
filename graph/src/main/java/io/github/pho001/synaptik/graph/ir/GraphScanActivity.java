package io.github.pho001.synaptik.graph.ir;

import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.TreeMap;

/**
 * Immutable lexical presence rules for a scan body. Scopes are strictly increasing
 * channel indices; a scope is active if any referenced root is present. The optional
 * emission root has index {@code channelCount}. Map keys are local body node IDs.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="scanActivity"}
 *
 * @param channelCount number of propagated carry-presence channels
 * @param initialPresence initial presence bit for each channel
 * @param nextCarryScopes root scopes computing next presence for each channel
 * @param emissionSeed whether the additional emission root is present
 * @param operations node-to-activity scopes
 * @param merges merge nodes with separate left and right scopes
 * @param accumulators accumulator-node activity scopes
 */
public record GraphScanActivity(int channelCount, List<Boolean> initialPresence,
                                List<List<Integer>> nextCarryScopes, boolean emissionSeed,
                                Map<NodeId, List<Integer>> operations,
                                Map<NodeId, Merge> merges,
                                Map<NodeId, List<Integer>> accumulators) {
    /**
     * Independent lexical scopes for the two operands of an activity-aware merge.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="scanActivity"}
     *
     * @param left ordered distinct root indices for the left operand
     * @param right ordered distinct root indices for the right operand
     */
    public record Merge(List<Integer> left, List<Integer> right) {
        /**
         * Copies operand scopes; the enclosing activity record validates root ranges.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="scanActivity"}
         *
         * @param left left operand roots
         * @param right right operand roots
         * @throws NullPointerException if a scope or element is null
         */
        public Merge {
            left = List.copyOf(left);
            right = List.copyOf(right);
        }
    }

    /**
     * Snapshots scopes and orders node maps by local node index.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="scanActivity"}
     *
     * @param channelCount number of presence channels
     * @param initialPresence initial channel bits
     * @param nextCarryScopes next-channel root scopes
     * @param emissionSeed additional emission-root presence
     * @param operations operation root scopes
     * @param merges operand-specific merge scopes
     * @param accumulators accumulator root scopes
     * @throws IllegalArgumentException if cardinalities or ordered root indices are invalid
     * @throws NullPointerException if required metadata or elements are null
     */
    public GraphScanActivity {
        initialPresence = List.copyOf(initialPresence);
        nextCarryScopes = nextCarryScopes.stream().map(List::copyOf).toList();
        operations = snapshotScopes(operations);
        accumulators = snapshotScopes(accumulators);
        var orderedMerges = new TreeMap<NodeId, Merge>(Comparator.comparingInt(NodeId::value));
        merges.forEach((key, value) -> orderedMerges.put(
                Objects.requireNonNull(key, "merge node"), Objects.requireNonNull(value, "merge")));
        merges = Collections.unmodifiableMap(orderedMerges);
        if (channelCount < 0 || channelCount != initialPresence.size() || channelCount != nextCarryScopes.size())
            throw new IllegalArgumentException("scan activity channel cardinality mismatch");
        long roots = (long) channelCount + (emissionSeed ? 1 : 0);
        for (List<Integer> scope : nextCarryScopes) validateScope(scope, roots);
        for (List<Integer> scope : operations.values()) validateScope(scope, roots);
        for (List<Integer> scope : accumulators.values()) validateScope(scope, roots);
        for (Merge merge : merges.values()) {
            validateScope(merge.left(), roots);
            validateScope(merge.right(), roots);
        }
    }

    private static Map<NodeId, List<Integer>> snapshotScopes(Map<NodeId, List<Integer>> source) {
        var snapshot = new TreeMap<NodeId, List<Integer>>(Comparator.comparingInt(NodeId::value));
        source.forEach((key, value) -> snapshot.put(Objects.requireNonNull(key, "activity node"), List.copyOf(value)));
        return Collections.unmodifiableMap(snapshot);
    }

    private static void validateScope(List<Integer> scope, long roots) {
        int previous = -1;
        for (int root : scope) {
            if (root <= previous || root >= roots)
                throw new IllegalArgumentException("scan activity scopes must be ordered distinct valid channels");
            previous = root;
        }
    }

    /**
     * Tests the disjunction of a scope against current presence and the emission seed.
     * For example, an empty scope is inactive even when some unrelated channel is present.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="scanActivity"}
     *
     * @param scope valid ordered root indices from this activity description
     * @param presence current bit for each carry channel; not modified
     * @return true when at least one referenced root is present
     * @throws IllegalArgumentException if presence has the wrong cardinality
     */
    public boolean active(List<Integer> scope, boolean[] presence) {
        if (presence.length != channelCount)
            throw new IllegalArgumentException("scan presence cardinality mismatch");
        for (int root : scope) if (root == channelCount ? emissionSeed : presence[root]) return true;
        return false;
    }

    /**
     * Computes the next iteration's carry-presence bits from the current iteration.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="scanActivity"}
     *
     * @param current one bit per channel; not modified
     * @return newly allocated bits obtained by evaluating each next-carry scope
     * @throws IllegalArgumentException if current has the wrong cardinality
     */
    public boolean[] nextPresence(boolean[] current) {
        if (current.length != channelCount)
            throw new IllegalArgumentException("scan presence cardinality mismatch");
        boolean[] next = new boolean[channelCount];
        for (int i = 0; i < next.length; i++) next[i] = active(nextCarryScopes.get(i), current);
        return next;
    }
}
