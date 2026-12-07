package io.github.pho001.synaptik.tensor.operation;

import io.github.pho001.synaptik.tensor.ScanBody;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.OptionalInt;

/** Explicit graph state and structured, non-unrolled loops.
 * <p>Nested bodies bind explicit formal operands; no Java callback is executed by these descriptors. RNG state is an ordinary INT64[2] value, so callers thread the returned state into subsequent sampling. Scan histories prepend time, and reverse traversal does not reverse the published time coordinates. Loop and branch signature checks are delegated to {@link StructuredInference}.</p>
 * <p>Semantic example (construction does not execute the described values):</p>
 * <pre>{@code
 * var seed = new StructuredOperation.RngState(42, 0);
 * var uniform = new StructuredOperation.RandomUniform(
 *         io.github.pho001.synaptik.tensor.shape.Shape.of(2, 3),
 *         io.github.pho001.synaptik.tensor.dtype.DataType.FLOAT32);
 * // seed: INT64 [2]; uniform consumes a state and returns FLOAT32 [2,3], next INT64 [2].
 * }</pre>
 */
public sealed interface StructuredOperation extends Operation {
    /** Lazy scalar-predicate selection, followed by private true/false residual ports.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opIfOpsApply"}
     *
     * @param whenTrue non-null branch body selected when the scalar BOOL predicate is true
     * @param whenFalse non-null branch body selected when the scalar BOOL predicate is false
     */
    record If(FunctionBody whenTrue, FunctionBody whenFalse) implements StructuredOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opIfOpsApply"}
         *
         * @param whenTrue non-null branch body selected when the scalar BOOL predicate is true
         * @param whenFalse non-null branch body selected when the scalar BOOL predicate is false
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public If {
            Objects.requireNonNull(whenTrue, "whenTrue");
            Objects.requireNonNull(whenFalse, "whenFalse");
        }
    }
    /** Pre-test dynamic loop with invariant carry descriptors and explicit invariant operands.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opWhileOpsApply"}
     *
     * @param condition non-null loop condition returning one scalar BOOL for carry and invariant inputs
     * @param body non-null nested graph containing the step or loop body and its formal ports
     * @param carryCount positive number of leading loop operands replaced by each body result
     */
    record While(FunctionBody condition, FunctionBody body, int carryCount) implements StructuredOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opWhileOpsApply"}
         *
         * @param condition non-null loop condition returning one scalar BOOL for carry and invariant inputs
         * @param body non-null nested graph containing the step or loop body and its formal ports
         * @param carryCount positive number of leading loop operands replaced by each body result
         * @throws NullPointerException if required metadata or a copied list element is null
         * @throws IllegalArgumentException if stored numeric metadata or its cardinalities violate the descriptor constraints
         */
        public While {
            Objects.requireNonNull(condition, "condition");
            Objects.requireNonNull(body, "body");
            if (carryCount < 1) throw new IllegalArgumentException("while requires at least one carry");
        }
    }

    /**
     * Host-directed lazy selection with potentially different branch result ranks and extents.
     * @param whenTrue closed body selected when the predicate is true
     * @param whenFalse closed body selected when the predicate is false
     */
    record RuntimeIf(FunctionBody whenTrue, FunctionBody whenFalse) implements StructuredOperation {
        public RuntimeIf {
            Objects.requireNonNull(whenTrue, "whenTrue");
            Objects.requireNonNull(whenFalse, "whenFalse");
        }
    }

    /**
     * Host-directed loop with optional limit/condition, shape-varying carries and emission histories.
     * An unranked carry formal permits rank variation. Emission ranks may be resolved at
     * execution. All elements of each dense history must have the same concrete shape.
     * @param body closed step body
     * @param carryCount number of carries before the invariant captures
     * @param hasLimit whether execution tests the iteration limit
     * @param usesCondition whether execution tests the loop condition
     */
    record RuntimeLoop(FunctionBody body, int carryCount, boolean hasLimit,
                       boolean usesCondition) implements StructuredOperation {
        public RuntimeLoop {
            Objects.requireNonNull(body, "body");
            if (carryCount < 0) throw new IllegalArgumentException("runtime loop carry count is negative");
        }
    }

    /**
     * Creates an explicit INT64[2] key/counter state without sampling; equal descriptor values do not imply producer identity.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opInitialState"}
     *
     * @param key opaque signed 64-bit key bits identifying the random stream
     * @param counter opaque signed 64-bit counter bits locating the random stream position
     */
    record RngState(long key, long counter) implements StructuredOperation {}
    /** Unit-uniform floating samples and the next explicit key/counter state.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opUniform"}
     *
     * @param shape non-null logical result shape, independent of storage allocation
     * @param dataType non-null result element dtype, subject to the operation-specific category restriction
     */
    record RandomUniform(Shape shape, DataType dataType) implements StructuredOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opUniform"}
         *
         * @param shape non-null logical result shape, independent of storage allocation
         * @param dataType non-null result element dtype, subject to the operation-specific category restriction
         * @throws NullPointerException if required metadata or a copied list element is null
         * @throws IllegalArgumentException if stored numeric metadata or its cardinalities violate the descriptor constraints
         */
        public RandomUniform {
            Objects.requireNonNull(shape, "shape");
            if (!Objects.requireNonNull(dataType, "dataType").isFloating())
                throw new IllegalArgumentException("Random samples require a floating data type: " + dataType);
        }
    }
    /** Standard-normal floating samples and the next explicit key/counter state.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opNormal"}
     *
     * @param shape non-null logical result shape, independent of storage allocation
     * @param dataType non-null result element dtype, subject to the operation-specific category restriction
     */
    record RandomNormal(Shape shape, DataType dataType) implements StructuredOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opNormal"}
         *
         * @param shape non-null logical result shape, independent of storage allocation
         * @param dataType non-null result element dtype, subject to the operation-specific category restriction
         * @throws NullPointerException if required metadata or a copied list element is null
         * @throws IllegalArgumentException if stored numeric metadata or its cardinalities violate the descriptor constraints
         */
        public RandomNormal {
            Objects.requireNonNull(shape, "shape");
            if (!Objects.requireNonNull(dataType, "dataType").isFloating())
                throw new IllegalArgumentException("Random samples require a floating data type: " + dataType);
        }
    }
    /**
     * Parameterized uniform or normal samples with an explicit successor RNG state.
     * A like operand contributes its shape, never its values.
     *
     * @param shape logical result shape, equal to the template shape if {@code like}
     * @param dataType floating sample dtype
     * @param normal true for a normal draw, false for a uniform draw
     * @param first mean or lower bound
     * @param second standard deviation or upper bound
     * @param seed optional float seed selecting the draw's stream key without resetting its counter
     * @param like whether a template operand precedes the RNG state
     */
    record RandomDraw(Shape shape, DataType dataType, boolean normal, float first, float second,
                      Optional<Float> seed, boolean like) implements StructuredOperation {
        public RandomDraw {
            Objects.requireNonNull(shape, "shape");
            Objects.requireNonNull(seed, "seed");
            switch (Objects.requireNonNull(dataType, "dataType")) {
                case FLOAT16, BFLOAT16, FLOAT32, FLOAT64 -> { }
                default -> throw new IllegalArgumentException("Unsupported random draw data type: " + dataType);
            }
            if (!Float.isFinite(first) || !Float.isFinite(second))
                throw new IllegalArgumentException("Random draw parameters must be finite");
            if (normal ? second < 0 : first > second)
                throw new IllegalArgumentException(normal ? "Random normal scale must be nonnegative"
                        : "Random uniform lower bound must not exceed its upper bound");
        }
    }
    /**
     * State-threaded inverted dropout with inputs [floating input, RNG state], returning output, BOOL saved mask and next RNG state, in that order.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opDropout"}
     *
     * @param probability finite drop probability in [0,1); surviving elements are scaled by 1/(1-probability)
     */
    record Dropout(double probability) implements StructuredOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opDropout"}
         *
         * @param probability finite drop probability in [0,1); surviving elements are scaled by 1/(1-probability)
         * @throws IllegalArgumentException if stored numeric metadata or its cardinalities violate the descriptor constraints
         */
        public Dropout {
            if (!Double.isFinite(probability) || probability < 0 || probability >= 1)
                throw new IllegalArgumentException("probability must be finite and in [0.0, 1.0): " + probability);
        }
    }

    /**
     * State-threaded inverted dropout with operands [input, ratio, training mode, RNG state].
     * Returns [output, BOOL mask, next RNG state]. Ratio is a floating scalar and mode a BOOL scalar.
     * Inference mode ignores the ratio; in training mode the ratio must be in [0,1).
     * Inference and zero ratio return the input, an all-true mask, and unchanged state.
     *
     * @param seed optional sampling key override; does not replace the key in the returned state
     */
    record DropoutWithMode(Optional<Long> seed) implements StructuredOperation {
        /**
         * Creates the immutable operation descriptor.
         *
         * @param seed non-null optional sampling key
         */
        public DropoutWithMode {
            Objects.requireNonNull(seed, "seed");
        }
    }

    /**
     * Structured scan over a static leading time dimension. Carry descriptors remain invariant; row declarations govern length-aware masking and isolation.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScanOpsApply"}
     *
     * @param body non-null nested graph containing the step or loop body and its formal ports
     * @param reverse whether traversal proceeds from the final logical time or axis coordinate toward zero
     * @param lengthAware whether an additional INT64 row-length vector restricts each row to its valid prefix
     * @param rowCarryCount number of leading carries with a leading row axis; remaining carries are shared
     * @param sequenceRowAxes non-null per-step sequence row-axis declarations; empty entries mark shared sequences
     */
    record Scan(ScanBody body, boolean reverse, boolean lengthAware, int rowCarryCount,
                List<OptionalInt> sequenceRowAxes) implements StructuredOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScanOpsApply"}
         *
         * @param body non-null nested graph containing the step or loop body and its formal ports
         * @param reverse whether traversal proceeds from the final logical time or axis coordinate toward zero
         * @param lengthAware whether an additional INT64 row-length vector restricts each row to its valid prefix
         * @param rowCarryCount number of leading carries with a leading row axis; remaining carries are shared
         * @param sequenceRowAxes non-null per-step sequence row-axis declarations; empty entries mark shared sequences
         * @throws NullPointerException if required metadata or a copied list element is null
         * @throws IllegalArgumentException if stored numeric metadata or its cardinalities violate the descriptor constraints
         */
        public Scan {
            Objects.requireNonNull(body, "body");
            sequenceRowAxes = List.copyOf(sequenceRowAxes);
            if (rowCarryCount < 0 || rowCarryCount > body.carry().size())
                throw new IllegalArgumentException("invalid row carry count");
            if (lengthAware && sequenceRowAxes.size() != body.step().size())
                throw new IllegalArgumentException("sequence row axes count mismatch");
            for (OptionalInt axis : sequenceRowAxes)
                if (axis.isPresent() && axis.getAsInt() < 0)
                    throw new IllegalArgumentException("sequence row axes must be nonnegative");
            if (!lengthAware && (rowCarryCount != 0 || !sequenceRowAxes.isEmpty()))
                throw new IllegalArgumentException("all-valid scan has no row declarations");
        }
    }
    /**
     * Tanh recurrence with ordered operands [x, lengths, initialHidden, inputWeight,
     * hiddenWeight, optionalBias] and results [sequence, finalHidden].
     * Here T is time extent, B batch size, F input width and H hidden width.
     * Shapes are x [T,B,F], INT64 lengths [B], initialHidden [B,H],
     * inputWeight [H,F], hiddenWeight [H,H], optional bias [H]; results are
     * [T,B,H] and [B,H]. All shapes are fully static, F and H are positive,
     * and all operands except lengths share one floating dtype, also used by results.
     * At each valid step h = tanh(x W_input^T + h_previous W_hidden^T + bias);
     * omitted bias is zero. There is one unpacked hidden block (no gate packing).
     * Length values must lie in [0,T], checked during execution, not descriptor inference.
     * Row b is active only at t &lt; lengths[b]: inactive sequence entries are zero
     * and hidden state is retained. Length zero returns the initial hidden row unchanged.
     * FORWARD visits each valid prefix in increasing time; REVERSE in decreasing time.
     * Sequence results retain original time coordinates, not traversal coordinates.
     * <p>Initialized descriptor-only example (no numerical execution):</p>
     * <pre>{@code
     * var f32 = io.github.pho001.synaptik.tensor.dtype.DataType.FLOAT32;
     * var i64 = io.github.pho001.synaptik.tensor.dtype.DataType.INT64;
     * var x = new io.github.pho001.synaptik.tensor.TensorDescriptor(f32,
     *     io.github.pho001.synaptik.tensor.shape.Shape.of(3, 2, 4));
     * var lengths = new io.github.pho001.synaptik.tensor.TensorDescriptor(i64,
     *     io.github.pho001.synaptik.tensor.shape.Shape.of(2));
     * var h = new io.github.pho001.synaptik.tensor.TensorDescriptor(f32,
     *     io.github.pho001.synaptik.tensor.shape.Shape.of(2, 5));
     * var wx = new io.github.pho001.synaptik.tensor.TensorDescriptor(f32,
     *     io.github.pho001.synaptik.tensor.shape.Shape.of(5, 4));
     * var wh = new io.github.pho001.synaptik.tensor.TensorDescriptor(f32,
     *     io.github.pho001.synaptik.tensor.shape.Shape.of(5, 5));
     * var results = StructuredInference.infer(new StructuredOperation.Rnn(RecurrentDirection.FORWARD),
     *     java.util.List.of(x, lengths, h, wx, wh));
     * // FLOAT32 sequence [3,2,5], final hidden [2,5].
     * // With lengths values [3,0], row 1 emits zeros and retains its initial h.
     * }</pre>
     * @see StructuredInference
     * @see io.github.pho001.synaptik.tensor.RecurrentScan
     * @see io.github.pho001.synaptik.tensor.ops.RecurrentOps
     *
     * @param direction non-null traversal of each row valid prefix without changing output time coordinates
     */
    record Rnn(RecurrentDirection direction) implements StructuredOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         * @param direction non-null traversal of each row valid prefix without changing output time coordinates
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public Rnn { Objects.requireNonNull(direction, "direction"); }
    }
    /**
     * GRU with ordered operands [x, lengths, initialHidden, inputWeight, hiddenWeight,
     * optionalBias] and results [sequence, finalHidden].
     * Here T is time extent, B batch size, F input width and H hidden width.
     * Shapes are x [T,B,F], INT64 lengths [B], initialHidden [B,H], inputWeight [3H,F],
     * hiddenWeight [3H,H], optional bias [3H]; results are [T,B,H], [B,H].
     * Shapes must be fully static, F/H positive; all non-length operands and results
     * share one floating dtype. Packed rows are reset, update, candidate, each H wide.
     * Define p = x W_input^T + bias and q = h_previous W_hidden^T, split into
     * r/z/n blocks. Then r = sigmoid(p_r+q_r), z = sigmoid(p_z+q_z),
     * n = tanh(p_n+r*q_n), h = n+z*(h_previous-n); products are elementwise.
     * Bias is applied to the input projection only; omitted bias is zero.
     * <p>Lengths must have values in [0,T] (execution checks them). Only t &lt;
     * lengths[b] is active: masked emissions are zero and state is unchanged.
     * Zero-length rows return initial state. Direction traverses valid prefixes
     * forward or backward while keeping original output time coordinates.</p>
     * <p>Initialized descriptor-only example:</p>
     * <pre>{@code
     * var f32 = io.github.pho001.synaptik.tensor.dtype.DataType.FLOAT32;
     * var i64 = io.github.pho001.synaptik.tensor.dtype.DataType.INT64;
     * var x = new io.github.pho001.synaptik.tensor.TensorDescriptor(f32,
     *     io.github.pho001.synaptik.tensor.shape.Shape.of(3, 2, 4));
     * var lengths = new io.github.pho001.synaptik.tensor.TensorDescriptor(i64,
     *     io.github.pho001.synaptik.tensor.shape.Shape.of(2));
     * var h = new io.github.pho001.synaptik.tensor.TensorDescriptor(f32,
     *     io.github.pho001.synaptik.tensor.shape.Shape.of(2, 5));
     * var wx = new io.github.pho001.synaptik.tensor.TensorDescriptor(f32,
     *     io.github.pho001.synaptik.tensor.shape.Shape.of(15, 4));
     * var wh = new io.github.pho001.synaptik.tensor.TensorDescriptor(f32,
     *     io.github.pho001.synaptik.tensor.shape.Shape.of(15, 5));
     * var bias = new io.github.pho001.synaptik.tensor.TensorDescriptor(f32,
     *     io.github.pho001.synaptik.tensor.shape.Shape.of(15));
     * var results = StructuredInference.infer(new StructuredOperation.Gru(RecurrentDirection.REVERSE),
     *     java.util.List.of(x, lengths, h, wx, wh, bias));
     * // FLOAT32 [3,2,5], [2,5]; packed rows 0..4 reset, 5..9 update, 10..14 candidate.
     * // With lengths [2,0], row 0 visits t=1 then t=0; t=2 emits zero.
     * }</pre>
     * @see Rnn
     * @see io.github.pho001.synaptik.tensor.RecurrentScan
     * @see io.github.pho001.synaptik.tensor.ops.RecurrentOps
     *
     * @param direction non-null traversal of each row valid prefix without changing output time coordinates
     */
    record Gru(RecurrentDirection direction) implements StructuredOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         * @param direction non-null traversal of each row valid prefix without changing output time coordinates
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public Gru { Objects.requireNonNull(direction, "direction"); }
    }
    /**
     * LSTM with operands [x, lengths, initialHidden, initialCell, inputWeight,
     * hiddenWeight, optionalBias] and results [sequence, finalHidden, finalCell].
     * Here T is time extent, B batch size, F input width and H hidden/cell width.
     * Shapes are x [T,B,F], INT64 lengths [B], hidden/cell [B,H], inputWeight
     * [4H,F], hiddenWeight [4H,H], optional bias [4H]; results are [T,B,H],
     * [B,H], [B,H]. All shapes are fully static, F/H positive; all non-length
     * operands and results share one floating dtype. Packed H-wide gate blocks are
     * input, forget, candidate, output (i,f,g,o), in that order.
     * For a = x W_input^T + h_previous W_hidden^T + bias, apply sigmoid to
     * a_i/a_f/a_o and tanh to a_g; c = f*c_previous+i*g and h = o*tanh(c).
     * Products are elementwise; omitted bias is zero.
     * <p>Lengths must lie in [0,T], checked at execution. Only t &lt; lengths[b]
     * updates hidden/cell; inactive emissions are zero and both states are retained.
     * Zero-length rows return both initial states unchanged. Direction traverses
     * each valid prefix forward or backward without reordering output time coordinates.</p>
     * <p>Initialized descriptor-only example:</p>
     * <pre>{@code
     * var f32 = io.github.pho001.synaptik.tensor.dtype.DataType.FLOAT32;
     * var i64 = io.github.pho001.synaptik.tensor.dtype.DataType.INT64;
     * var x = new io.github.pho001.synaptik.tensor.TensorDescriptor(f32,
     *     io.github.pho001.synaptik.tensor.shape.Shape.of(3, 2, 4));
     * var lengths = new io.github.pho001.synaptik.tensor.TensorDescriptor(i64,
     *     io.github.pho001.synaptik.tensor.shape.Shape.of(2));
     * var h = new io.github.pho001.synaptik.tensor.TensorDescriptor(f32,
     *     io.github.pho001.synaptik.tensor.shape.Shape.of(2, 5));
     * var cell = new io.github.pho001.synaptik.tensor.TensorDescriptor(f32,
     *     io.github.pho001.synaptik.tensor.shape.Shape.of(2, 5));
     * var wx = new io.github.pho001.synaptik.tensor.TensorDescriptor(f32,
     *     io.github.pho001.synaptik.tensor.shape.Shape.of(20, 4));
     * var wh = new io.github.pho001.synaptik.tensor.TensorDescriptor(f32,
     *     io.github.pho001.synaptik.tensor.shape.Shape.of(20, 5));
     * var results = StructuredInference.infer(new StructuredOperation.Lstm(RecurrentDirection.FORWARD),
     *     java.util.List.of(x, lengths, h, cell, wx, wh));
     * // FLOAT32 [3,2,5], [2,5], [2,5], with zero implicit bias.
     * // With lengths [3,0], row 1 emits zero and retains both initial states.
     * }</pre>
     * @see Rnn
     * @see Gru
     * @see io.github.pho001.synaptik.tensor.RecurrentScan
     * @see io.github.pho001.synaptik.tensor.ops.RecurrentOps
     *
     * @param direction non-null traversal of each row valid prefix without changing output time coordinates
     */
    record Lstm(RecurrentDirection direction) implements StructuredOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         * @param direction non-null traversal of each row valid prefix without changing output time coordinates
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public Lstm { Objects.requireNonNull(direction, "direction"); }
    }
}
