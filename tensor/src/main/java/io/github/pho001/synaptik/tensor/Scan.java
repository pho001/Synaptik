package io.github.pho001.synaptik.tensor;

import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.internal.BatchedScan;
import io.github.pho001.synaptik.tensor.operation.StructuredInference;
import io.github.pho001.synaptik.tensor.ops.RuntimeControlOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.ops.ScanOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.*;
/**
 * Structured fixed-count scans. Construction never unrolls or executes time.
 * Higher derivatives include saved history ports and lexical cotangent activity.
 * Their ordinary-loop replay trades recomputation for bounded additional tape storage;
 * inactive length-aware rows do not enter singular derivative arithmetic.
 * <p>Initialized call forms:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportScan"}
 *
 */
public final class Scan {
    private Scan() {}
    /**
     * Provenance of row-wise scan activity.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportScan"}
     *
     * @param rowAxis optional nonnegative batch-row coordinate; absent for shared values
     * @param terminal whether the value is terminal rather than row-indexed
     * @param directInputs strictly increasing nonnegative contributing input indices
     */
    public record ValueSemantics(OptionalInt rowAxis, boolean terminal, List<Integer> directInputs) {
        /**
         * Snapshots and validates row semantics.
         * <p>Initialized call forms:</p>
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportScan"}
         *
         * @param rowAxis row coordinate, incompatible with terminal semantics
         * @param terminal terminal-value flag
         * @param directInputs sorted unique nonnegative contributors
         * @throws NullPointerException if an argument or contributor is null
         * @throws IllegalArgumentException if axis or contributor ordering is invalid
         */
        public ValueSemantics {
            Objects.requireNonNull(rowAxis, "rowAxis");
            directInputs = List.copyOf(directInputs);
            if (rowAxis.isPresent() && (rowAxis.getAsInt() < 0 || terminal))
                throw new IllegalArgumentException("invalid scan row semantics");
            int previous = -1;
            for (int input : directInputs) {
                if (input <= previous) throw new IllegalArgumentException("invalid contributor ordering");
                previous = input;
            }
        }
    }
    /**
     * Builds a fixed-count scan without unrolling its step DAG.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportScan"}
     * @param initialCarry initial values matched positionally to body carry formals
     * @param sequences time-major inputs sharing a leading extent, which can be resolved at inference specialization
     * @param invariants unchanged inputs matched to invariant formals
     * @param body closed step DAG producing next carry and emissions
     * @param reverse whether to visit time indices in descending order
     * @return final carry, original-time stacked emissions and retained histories
     * @throws IllegalArgumentException if descriptors or sequence lengths are incompatible
     */
    public static ScanResult apply(List<Tensor> initialCarry, List<Tensor> sequences, List<Tensor> invariants, ScanBody body, boolean reverse) {
        return ScanOps.apply(initialCarry, sequences, invariants, body, reverse);
    }
    /**
     * Builds a scan with per-row valid lengths and explicit row-axis metadata.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportScan"}
     *
     * @param initialCarry initial carry expressions
     * @param sequences time-major sequence expressions
     * @param invariants unchanged step operands
     * @param validLengths per-row valid-prefix lengths
     * @param rowCarryCount number of leading carry values with row semantics
     * @param sequenceRowAxes row coordinate of each step input, or empty for shared inputs
     * @param body closed step DAG satisfying length-aware row-independence rules
     * @param reverse whether to traverse time backwards
     * @return terminal carry, original-time emissions and retained histories
     * @throws IllegalArgumentException if descriptors or row semantics are incompatible
     */
    public static ScanResult apply(List<Tensor> initialCarry, List<Tensor> sequences, List<Tensor> invariants,
                                   Tensor validLengths, int rowCarryCount, List<OptionalInt> sequenceRowAxes, ScanBody body, boolean reverse) {
        return ScanOps.apply(initialCarry, sequences, invariants, validLengths, rowCarryCount, sequenceRowAxes, body, reverse);
    }

    /**
     * Compiled batch-major scan for a fixed-rank deterministic step, with independently reversed valid
     * prefixes, unchanged state and zero history outside each prefix, and optional INT64 lengths.
     * State inputs have one leading batch axis and streams have batch then time; body inputs
     * are the row carries, stream samples and invariants. Final states precede traversal-order histories.
     * Batch and time extents must match at execution, even when their symbols differ.
     * Use {@link #applyBatchedRuntime} for runtime-rank intermediates or an explicit RNG cursor.
     */
    public static List<Tensor> applyBatched(List<Tensor> states, List<Tensor> streams, List<Tensor> invariants,
                                           Optional<Tensor> lengths, List<Boolean> reverseInputs, FunctionBody body) {
        return BatchedScan.fixed(states, streams, invariants, lengths.orElse(null), reverseInputs, body);
    }

    /**
     * Applies a closed step independently to each batch row and its valid time prefix.
     * A reversed stream is read from the last valid step first. Histories are written
     * in traversal order, padded with zero, and have leading batch and time axes.
     * Inactive steps do not enter the body or advance RNG. Carry and emission descriptors
     * must be available without executing a step, but body intermediates may change rank.
     * Batch and time extents must match at execution, even when their symbols differ.
     *
     * @param states batch-major initial carry values; their batch axis is removed in the body
     * @param streams batch- and time-major inputs; both leading axes are removed in the body
     * @param invariants unchanged operands after the stream samples in the body
     * @param lengths INT64 batch vector; absent means every time position is valid
     * @param reverseInputs one direction per stream, true to reverse the valid prefix
     * @param body receives optional RNG, row carries, stream samples and invariants in that order;
     *             returns optional next RNG, next carries and emissions
     * @param randomState explicit optional INT64[2] RNG cursor, threaded in row and traversal order
     * @return optional next RNG followed by batch-major final carries and histories
     */
    public static List<Tensor> applyBatchedRuntime(List<Tensor> states, List<Tensor> streams, List<Tensor> invariants,
                                                   Optional<Tensor> lengths, List<Boolean> reverseInputs,
                                                   FunctionBody body, Optional<Tensor> randomState) {
        return BatchedScan.runtime(states, streams, invariants, lengths.orElse(null), reverseInputs, body,
                randomState.orElse(null));
    }

    /** Moves the signed time axis of a tensor to the front, optionally reversing traversal. */
    public static Tensor toTimeMajor(Tensor stream, int axis, boolean reverse) {
        var timeMajor = moveTime(stream, axis, true);
        return reverse ? reverseTime(timeMajor) : timeMajor;
    }

    /** Moves the time-major history axis to its signed output position, optionally reversing it. */
    public static Tensor fromTimeMajor(Tensor history, int axis, boolean reverse) {
        return moveTime(reverse ? reverseTime(history) : history, axis, false);
    }

    private static Tensor reverseTime(Tensor value) {
        if (value.descriptor().shape().isRanked()) return value.flip(0);
        var backwards = integer(-1).expandDims(0);
        return RuntimeShapeOps.slice(value, backwards, integer(Long.MIN_VALUE).expandDims(0), null, backwards);
    }

    private static Tensor moveTime(Tensor value, int axis, boolean toFront) {
        var shape = value.descriptor().shape();
        if (shape.isRanked()) {
            int position = shape.normalizeAxis(axis);
            if (position == 0) return value;
            int from = toFront ? position : 0, to = toFront ? 0 : position;
            var order = new int[shape.rank()];
            for (int i = 0, next = 0; i < order.length; i++) {
                if (i == to) order[i] = from;
                else {
                    if (next == from) next++;
                    order[i] = next++;
                }
            }
            return value.permute(order);
        }

        var time = RuntimeShapeOps.extent(value, toFront ? axis : 0);
        var timeVector = time.expandDims(0);
        if (axis == 0) return RuntimeShapeOps.reshape(value,
                Tensor.concat(0, timeVector, RuntimeShapeOps.shape(value, 1, Integer.MAX_VALUE)), true);
        Tensor prefix, suffix;
        if (toFront) {
            if (axis == Integer.MAX_VALUE) throw new IndexOutOfBoundsException("Scan axis is outside every supported rank");
            prefix = RuntimeShapeOps.shape(value, 0, axis);
            suffix = axis == -1 ? Tensor.full(Shape.of(0), ScalarValue.int64(0))
                    : RuntimeShapeOps.shape(value, axis + 1, Integer.MAX_VALUE);
        } else {
            var layout = RuntimeShapeOps.shape(value);
            var rank = RuntimeShapeOps.extent(layout, 0);
            var position = axis < 0 ? rank.add(ScalarValue.int64(axis)) : integer(axis);
            var invalid = position.lessThan(integer(0)).logicalOr(position.greaterOrEqual(rank));
            var checked = Tensor.full(Shape.of(1), ScalarValue.int64(0)).gather(invalid.cast(DataType.INT64), 0);
            var split = position.add(checked).expandDims(0);
            var tail = RuntimeShapeOps.shape(value, 1, Integer.MAX_VALUE);
            prefix = RuntimeShapeOps.slice(tail, integer(0).expandDims(0), split, null, null);
            suffix = RuntimeShapeOps.slice(tail, split, integer(Long.MAX_VALUE).expandDims(0), null, null);
        }
        // Only transpose the three groups around the time axis; their individual ranks are immaterial.
        var before = prefix.prod();
        var after = suffix.prod();
        var groups = toFront ? Tensor.stack(0, before, time, after) : Tensor.stack(0, time, before, after);
        var axes = new Dimension[3];
        Arrays.setAll(axes, _ -> DimensionExpressions.unknown(0, Optional.empty()));
        var moved = RuntimeShapeOps.reshape(value, groups, true, Shape.ofDimensions(axes)).permute(1, 0, 2);
        return RuntimeShapeOps.reshape(moved, toFront ? Tensor.concat(0, timeVector, prefix, suffix)
                : Tensor.concat(0, prefix, timeVector, suffix), true);
    }

    private static Tensor integer(long value) { return Tensor.scalar(ScalarValue.int64(value)); }

    /**
     * Applies a closed runtime step to time-major streams with a common leading extent.
     * The body takes carries, stream samples and invariants, and returns next carries
     * followed by emissions. As in a runtime loop, a carry's extents may change; its rank
     * may also change if the corresponding formal is unranked. A stream may be unranked
     * as long as it has a leading axis at execution. Each history stacks consistently
     * shaped emissions without executing an extra step.
     * The result is ordered final carries, then traversal-order histories.
     */
    public static List<Tensor> applyRuntime(List<Tensor> initial, List<Tensor> streams,
                                            List<Tensor> invariants, FunctionBody body) {
        return applyRuntime(initial, streams, invariants, body, false);
    }

    /** Applies the runtime scan but requires each new carry to retain its actual input shape. */
    public static List<Tensor> applyRuntimeFixed(List<Tensor> initial, List<Tensor> streams,
                                                 List<Tensor> invariants, FunctionBody body) {
        return applyRuntime(initial, streams, invariants, body, true);
    }

    private static List<Tensor> applyRuntime(List<Tensor> initial, List<Tensor> streams, List<Tensor> invariants,
                                             FunctionBody body, boolean fixedCarries) {
        var descriptors = body.inputDescriptors();
        if (streams.isEmpty() || body.outputs().size() < initial.size())
            throw new IllegalArgumentException("Runtime scan requires streams and one output per carry");
        if (descriptors.size() != initial.size() + streams.size() + invariants.size())
            throw new IllegalArgumentException("Runtime scan body input count does not match its operands");

        int slot = initial.size();
        Tensor limit = null;
        Dimension time = null;
        Tensor timeSource = null;
        Dimension historyTime = null;
        Tensor mismatch = null;
        for (var stream : streams) {
            var descriptor = stream.descriptor();
            var shape = descriptor.shape();
            if (shape.isRanked() && shape.rank() == 0)
                throw new IllegalArgumentException("Runtime scan needs a leading time axis");
            var sample = shape.isRanked() ? StructuredInference.sliceShape(shape) : shape;
            if (!descriptors.get(slot++).equals(descriptor.withShape(sample)))
                throw new IllegalArgumentException("Runtime scan sample descriptor does not match its formal");
            var extent = shape.isRanked() ? shape.dimension(0) : null;
            if (extent != null && (historyTime == null || !historyTime.isStatic() && extent.isStatic())) {
                timeSource = stream;
                historyTime = extent;
            }
            if (limit == null) {
                limit = RuntimeShapeOps.extent(stream, 0);
                time = extent;
            } else if (time == null || !time.equals(extent)) {
                if (time != null && extent != null && time.isStatic() && extent.isStatic())
                    throw new IllegalArgumentException("Runtime scan stream time extents must match");
                var different = limit.notEqualTo(RuntimeShapeOps.extent(stream, 0));
                mismatch = mismatch == null ? different : mismatch.logicalOr(different);
            }
        }
        for (var invariant : invariants)
            if (!descriptors.get(slot++).equals(invariant.descriptor()))
                throw new IllegalArgumentException("Runtime scan invariant descriptor does not match its formal");
        if (mismatch != null) {
            var zero = Tensor.full(Shape.of(1), ScalarValue.int64(0)).gather(mismatch.cast(DataType.INT64), 0);
            limit = limit.add(zero);
        }

        var index = Tensor.input(DataType.INT64, Shape.scalar());
        var active = Tensor.input(DataType.BOOL, Shape.scalar());
        var formals = new ArrayList<Tensor>(2 + descriptors.size());
        formals.add(index);
        formals.add(active);
        var arguments = new ArrayList<Tensor>(descriptors.size());
        for (int i = 0; i < initial.size(); i++) {
            var formal = Tensor.input(descriptors.get(i));
            formals.add(formal);
            arguments.add(formal);
        }
        for (var stream : streams) {
            var formal = Tensor.input(stream.descriptor());
            formals.add(formal);
            arguments.add(formal.gather(index, 0));
        }
        for (var invariant : invariants) {
            var formal = Tensor.input(invariant.descriptor());
            formals.add(formal);
            arguments.add(formal);
        }
        var captures = new ArrayList<Tensor>(streams.size() + invariants.size());
        captures.addAll(streams);
        captures.addAll(invariants);
        var next = new ArrayList<Tensor>(1 + body.outputs().size());
        next.add(active);
        next.addAll(TensorExpressions.inline(body, arguments));
        if (fixedCarries) for (int i = 0; i < initial.size(); i++) {
            var previous = arguments.get(i);
            var current = next.get(i + 1);
            var shape = previous.descriptor().shape();
            var nextShape = current.descriptor().shape();
            if (shape.isRanked() && nextShape.isRanked() && shape.rank() != nextShape.rank())
                throw new IllegalArgumentException("Scan carry " + i + " changed rank from "
                        + shape.rank() + " to " + nextShape.rank());
            if (current != previous && !(shape.isFullyStatic() && shape.equals(nextShape))) {
                var checked = RuntimeShapeOps.requireMatchingExtents(RuntimeShapeOps.shape(current), RuntimeShapeOps.shape(previous));
                next.set(i + 1, RuntimeShapeOps.reshape(current, checked, true, shape));
            }
        }
        var results = RuntimeControlOps.loop(limit, Tensor.scalar(ScalarValue.bool(true)),
                initial, captures, FunctionBody.recomputing(formals, next), true, false);
        if (historyTime == null || results.size() == initial.size()) return results;
        // The checked trip count is exactly the common stream extent. A generic Loop
        // erases it even when a stream proves it, so restore that fact on Scan histories.
        var shaped = new ArrayList<>(results);
        Tensor leading = null;
        for (int i = initial.size(); i < shaped.size(); i++) {
            var history = shaped.get(i);
            var shape = history.descriptor().shape();
            if (!shape.isRanked()) continue;
            var axes = shape.dimensions().toArray(Dimension[]::new);
            axes[0] = historyTime;
            var known = Shape.ofDimensions(axes);
            if (known.isFullyStatic()) shaped.set(i, history.reshape(known));
            else {
                if (leading == null) leading = RuntimeShapeOps.extent(timeSource, 0).expandDims(0);
                var actual = Tensor.concat(0, leading, RuntimeShapeOps.shape(history, 1, shape.rank()));
                shaped.set(i, RuntimeShapeOps.reshape(history, actual, true, known));
            }
        }
        return List.copyOf(shaped);
    }
}
