package io.github.pho001.synaptik.tensor.operation;

import io.github.pho001.synaptik.tensor.*;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.*;
import java.util.*;

/** Pure descriptor rules for explicit stochastic state and structured loops.
 * <p>Use this family-specific helper when the operation family is already known; {@link OperationInference} is the general entry point. Inference works on dtype/shape metadata and never evaluates tensor values. Symbolic dimensions retain deferred constraints where the operation permits them.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="stochasticInference"}
 *
 */
public final class StructuredInference {
    private static final TensorDescriptor STATE = new TensorDescriptor(DataType.INT64, Shape.of(2));
    private StructuredInference() {}
    /**
     * Validates ordered input descriptors and infers canonical output slots. Checks explicit RNG state, nested-body signatures, scan time and recurrent gate shapes. This method does not execute numerical values, allocate tensor storage or establish backend support.
     * <pre>{@code
     * var operation = new StructuredOperation.RngState(17L, 0L);
     * var outputs = StructuredInference.infer(operation, java.util.List.of());
     * // outputs[0] is INT64 [2], the explicit key/counter state descriptor.
     * }</pre>
     *
     * @param operation non-null immutable typed operation and its semantic parameters
     * @param inputs non-null descriptors in operation operand order, with no null elements
     * @return immutable descriptors in canonical output-slot order
     * @throws IllegalArgumentException if operand count, dtype category, shape or stored operation parameters are incompatible
     * @throws NullPointerException if the operation, input list or required descriptor metadata is null
     */
    public static List<TensorDescriptor> infer(StructuredOperation operation, List<TensorDescriptor> inputs) {
        Objects.requireNonNull(operation, "operation"); inputs = List.copyOf(inputs);
        return switch (operation) {
            case StructuredOperation.If conditional -> IfInference.infer(conditional, inputs);
            case StructuredOperation.While loop -> WhileInference.infer(loop, inputs);
            case StructuredOperation.RuntimeIf conditional -> RuntimeControlInference.conditional(conditional, inputs);
            case StructuredOperation.RuntimeLoop loop -> RuntimeControlInference.loop(loop, inputs);
            case StructuredOperation.RngState ignored -> { arity(inputs, 0); yield List.of(state()); }
            case StructuredOperation.RandomUniform sample -> sample(inputs, sample.shape(), sample.dataType());
            case StructuredOperation.RandomNormal sample -> sample(inputs, sample.shape(), sample.dataType());
            case StructuredOperation.RandomDraw draw -> {
                arity(inputs, draw.like() ? 2 : 1);
                if (draw.like() && !draw.shape().equals(inputs.getFirst().shape()))
                    throw new IllegalArgumentException("random draw shape must match template shape");
                if (!state().equals(inputs.getLast()))
                    throw new IllegalArgumentException("random state must be INT64[2]");
                yield List.of(new TensorDescriptor(draw.dataType(), draw.shape()), state());
            }
            case StructuredOperation.Dropout ignored -> {
                arity(inputs, 2);
                yield dropout(inputs.getFirst(), inputs.get(1));
            }
            case StructuredOperation.DropoutWithMode ignored -> {
                arity(inputs, 4);
                var ratio = inputs.get(1);
                var mode = inputs.get(2);
                if (!ratio.dataType().isFloating() || !ratio.shape().equals(Shape.scalar()))
                    throw new IllegalArgumentException("dropout ratio must be a floating scalar");
                if (mode.dataType() != DataType.BOOL || !mode.shape().equals(Shape.scalar()))
                    throw new IllegalArgumentException("dropout training mode must be a BOOL scalar");
                yield dropout(inputs.getFirst(), inputs.get(3));
            }
            case StructuredOperation.Scan scan -> scan(scan, inputs);
            case StructuredOperation.Rnn ignored -> recurrent(inputs, 1, false);
            case StructuredOperation.Gru ignored -> recurrent(inputs, 3, false);
            case StructuredOperation.Lstm ignored -> recurrent(inputs, 4, true);
        };
    }
    /**
     * Returns the canonical explicit RNG-state descriptor; its two INT64 elements hold key and counter bits.
     * <pre>{@code
     * var descriptor = StructuredInference.state();
     * // descriptor.dataType() == INT64; descriptor.shape() == Shape.of(2).
     * }</pre>
     *
     * @return immutable INT64 tensor descriptor with shape [2]
     */
    public static TensorDescriptor state() { return STATE; }

    private static List<TensorDescriptor> dropout(TensorDescriptor input, TensorDescriptor rng) {
        if (!input.dataType().isFloating())
            throw new IllegalArgumentException("dropout input data type must be floating: " + input.dataType());
        if (!state().equals(rng)) throw new IllegalArgumentException("dropout state must be INT64[2]");
        return List.of(input, new TensorDescriptor(DataType.BOOL, input.shape()), state());
    }

    private static List<TensorDescriptor> sample(List<TensorDescriptor> inputs, Shape shape, DataType dataType) {
        arity(inputs, 1);
        if (!state().equals(inputs.getFirst()))
            throw new IllegalArgumentException("random state must be INT64[2]");
        return List.of(new TensorDescriptor(dataType, shape), state());
    }
    private static void arity(List<?> inputs, int expected) {
        if (inputs.size() != expected) throw new IllegalArgumentException("expected " + expected + " inputs, got " + inputs.size());
    }
    /**
     * Removes the leading scan-time dimension without changing any remaining dimension identities. For example, [5,2,3] becomes [2,3].
     * <pre>{@code
     * var sequence = io.github.pho001.synaptik.tensor.shape.Shape.of(5, 2, 3);
     * var step = StructuredInference.sliceShape(sequence); // [2,3]
     * }</pre>
     *
     * @param shape non-null sequence shape containing at least a leading time dimension
     * @return per-step shape with rank one less than the sequence
     * @throws IllegalArgumentException if the shape is unranked or scalar
     */
    public static Shape sliceShape(Shape shape) {
        if (!shape.isRanked() || shape.rank() == 0)
            throw new IllegalArgumentException("scan sequence must have a known time axis");
        return Shape.ofDimensions(shape.dimensions().subList(1, shape.rank()).toArray(Dimension[]::new));
    }
    /**
     * Prepends a static scan-time dimension to a per-step shape. For example, shape [2,3] and time 5 produce [5,2,3].
     * <pre>{@code
     * var step = io.github.pho001.synaptik.tensor.shape.Shape.of(2, 3);
     * var history = StructuredInference.stacked(step, 5); // [5,2,3]
     * }</pre>
     *
     * @param shape non-null per-step value shape
     * @param time non-negative number of time positions in the history
     * @return history shape with the original dimensions following time
     * @throws IllegalArgumentException if time is negative or the per-step shape is unranked
     */
    public static Shape stacked(Shape shape, long time) {
        return stacked(shape, new StaticDimension(time));
    }

    private static Shape stacked(Shape shape, Dimension time) {
        if (!shape.isRanked()) throw new IllegalArgumentException("scan history requires ranked elements");
        var dimensions = new ArrayList<Dimension>(); dimensions.add(time); dimensions.addAll(shape.dimensions());
        return Shape.ofDimensions(dimensions.toArray(Dimension[]::new));
    }
    /**
     * Reads the static time extent from the first sequence operand after all scan carries. This helper expects the operation input ordering, not the body formal ordering.
     * <pre>{@code
     * var dtype = io.github.pho001.synaptik.tensor.dtype.DataType.FLOAT32;
     * var step = io.github.pho001.synaptik.tensor.Tensor.input(dtype,
     *     io.github.pho001.synaptik.tensor.shape.Shape.of(2));
     * var body = new io.github.pho001.synaptik.tensor.ScanBody(
     *     java.util.List.of(), java.util.List.of(step), java.util.List.of(),
     *     java.util.List.of(), java.util.List.of(step));
     * var scan = new StructuredOperation.Scan(body, false, false, 0, java.util.List.of());
     * var sequence = new io.github.pho001.synaptik.tensor.TensorDescriptor(dtype,
     *     io.github.pho001.synaptik.tensor.shape.Shape.of(5, 2));
     * long time = StructuredInference.time(scan, java.util.List.of(sequence)); // 5
     * }</pre>
     *
     * @param scan non-null scan descriptor identifying how many leading operands are carries
     * @param inputs ordered scan operand descriptors containing at least the first sequence
     * @return non-negative static leading extent of the first sequence
     * @throws IllegalArgumentException if that sequence is unranked, scalar or has a dynamic time dimension
     */
    public static long time(StructuredOperation.Scan scan, List<TensorDescriptor> inputs) {
        Shape sequence = inputs.get(scan.body().carry().size()).shape();
        if (!sequence.isRanked() || sequence.rank() == 0 || !(sequence.dimension(0) instanceof StaticDimension fixed))
            throw new IllegalArgumentException("scan time must be static");
        return fixed.size();
    }
    private static List<TensorDescriptor> scan(StructuredOperation.Scan scan, List<TensorDescriptor> inputs) {
        ScanBody body = scan.body(); int c = body.carry().size(), s = body.step().size(), n = body.formals().size();
        arity(inputs, n + (scan.lengthAware() ? 1 : 0));
        Shape sequence = inputs.get(c).shape();
        if (!sequence.isRanked() || sequence.rank() == 0)
            throw new IllegalArgumentException("scan sequence must have a known time axis");
        Dimension time = sequence.dimension(0);
        for (int i = 0; i < n; i++) {
            TensorDescriptor actual = inputs.get(i); Shape shape = actual.shape();
            if (i >= c && i < c + s) {
                if (!shape.isRanked() || shape.rank() == 0 || !shape.dimension(0).equals(time))
                    throw new IllegalArgumentException("scan sequence time mismatch");
                shape = sliceShape(shape);
            }
            if (!actual.withShape(shape).equals(body.formals().get(i).descriptor()))
                throw new IllegalArgumentException("scan formal descriptor mismatch at " + i);
            actual.shape().knownElementCount();
        }
        if (scan.lengthAware()) ScanSemantics.validate(scan, inputs);
        var outputs = new ArrayList<TensorDescriptor>();
        for (Tensor value : body.nextCarry()) outputs.add(value.descriptor());
        var histories = new ArrayList<>(body.emissions()); histories.addAll(body.retainedValues());
        for (Tensor value : histories) {
            Shape shape = stacked(value.descriptor().shape(), time); shape.knownElementCount();
            outputs.add(value.descriptor().withShape(shape));
        }
        return List.copyOf(outputs);
    }
    private static List<TensorDescriptor> recurrent(List<TensorDescriptor> inputs, int gates, boolean lstm) {
        int minimum = lstm ? 6 : 5;
        if (inputs.size() != minimum && inputs.size() != minimum + 1)
            throw new IllegalArgumentException("invalid recurrent input count");
        TensorDescriptor input = inputs.getFirst(); DataType type = input.dataType();
        if (!type.isFloating()) throw new IllegalArgumentException("recurrent scan input must be floating");
        Shape x = staticRank(input, 3, "input"); long t = size(x, 0), b = size(x, 1), f = size(x, 2);
        if (f == 0) throw new IllegalArgumentException("recurrent scan inputSize must be positive");
        TensorDescriptor lengths = inputs.get(1);
        if (lengths.dataType() != DataType.INT64 || lengths.hasLogicalFormat())
            throw new IllegalArgumentException("recurrent validLengths must be ordinary INT64");
        exactShape(staticRank(lengths, 1, "validLengths"), Shape.of(b), "validLengths");
        TensorDescriptor hidden = inputs.get(2); exactType(hidden, type, "initialHidden");
        Shape h = staticRank(hidden, 2, "initialHidden");
        if (size(h, 0) != b) throw new IllegalArgumentException("recurrent hidden batch mismatch");
        long width = size(h, 1); if (width == 0) throw new IllegalArgumentException("recurrent hiddenSize must be positive");
        int weight = lstm ? 4 : 3;
        if (lstm) { exactType(inputs.get(3), type, "initialCell"); exactShape(staticRank(inputs.get(3), 2, "initialCell"), h, "initialCell"); }
        long packed;
        try { packed = Math.multiplyExact(gates, width); }
        catch (ArithmeticException overflow) { throw new IllegalArgumentException("recurrent packed gate extent overflow", overflow); }
        exactType(inputs.get(weight), type, "inputWeight");
        exactShape(staticRank(inputs.get(weight), 2, "inputWeight"), Shape.of(packed, f), "inputWeight");
        exactType(inputs.get(weight + 1), type, "hiddenWeight");
        exactShape(staticRank(inputs.get(weight + 1), 2, "hiddenWeight"), Shape.of(packed, width), "hiddenWeight");
        if (inputs.size() > minimum) {
            exactType(inputs.get(weight + 2), type, "bias");
            exactShape(staticRank(inputs.get(weight + 2), 1, "bias"), Shape.of(packed), "bias");
        }
        TensorDescriptor output = new TensorDescriptor(type, Shape.of(t, b, width));
        return lstm ? List.of(output, hidden, inputs.get(3)) : List.of(output, hidden);
    }
    private static long size(Shape shape, int axis) { return ((StaticDimension) shape.dimension(axis)).size(); }
    private static Shape staticRank(TensorDescriptor descriptor, int rank, String role) {
        if (!descriptor.shape().isFullyStatic() || descriptor.shape().rank() != rank)
            throw new IllegalArgumentException("recurrent " + role + " must have static rank " + rank);
        return descriptor.shape();
    }
    private static void exactType(TensorDescriptor value, DataType type, String role) {
        if (value.dataType() != type) throw new IllegalArgumentException("recurrent " + role + " type mismatch");
    }
    private static void exactShape(Shape value, Shape expected, String role) {
        if (!value.equals(expected)) throw new IllegalArgumentException("recurrent " + role + " shape mismatch");
    }
}
