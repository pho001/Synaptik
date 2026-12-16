package io.github.pho001.synaptik.tensor;

import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.initialization.TensorInitializer;
import io.github.pho001.synaptik.tensor.internal.CallbackProvenance;
import io.github.pho001.synaptik.tensor.ops.BinaryOps;
import io.github.pho001.synaptik.tensor.ops.CreationOps;
import io.github.pho001.synaptik.tensor.ops.EinsumOps;
import io.github.pho001.synaptik.tensor.ops.LinearOps;
import io.github.pho001.synaptik.tensor.ops.ReductionOps;
import io.github.pho001.synaptik.tensor.ops.TransformOps;
import io.github.pho001.synaptik.tensor.ops.UnaryOps;
import io.github.pho001.synaptik.tensor.ops.ScalarOps;
import io.github.pho001.synaptik.tensor.ops.ComparisonOps;
import io.github.pho001.synaptik.tensor.ops.LogicalOps;
import io.github.pho001.synaptik.tensor.ops.SelectionOps;
import io.github.pho001.synaptik.tensor.operation.ArgExtremaTiePolicy;
import io.github.pho001.synaptik.tensor.operation.AveragePool1dAttrs;
import io.github.pho001.synaptik.tensor.operation.AveragePool2dAttrs;
import io.github.pho001.synaptik.tensor.operation.AveragePool3dAttrs;
import io.github.pho001.synaptik.tensor.operation.Conv1dAttrs;
import io.github.pho001.synaptik.tensor.operation.Conv2dAttrs;
import io.github.pho001.synaptik.tensor.operation.Conv3dAttrs;
import io.github.pho001.synaptik.tensor.operation.MaxPool1dAttrs;
import io.github.pho001.synaptik.tensor.operation.MaxPool2dAttrs;
import io.github.pho001.synaptik.tensor.operation.MaxPool3dAttrs;
import io.github.pho001.synaptik.tensor.operation.Window2dAttrs;
import io.github.pho001.synaptik.tensor.operation.Window3dAttrs;
import io.github.pho001.synaptik.tensor.ops.ConvolutionOps;
import io.github.pho001.synaptik.tensor.ops.PoolingOps;
import io.github.pho001.synaptik.tensor.ops.WindowOps;
import io.github.pho001.synaptik.tensor.ops.IndexOps;
import io.github.pho001.synaptik.tensor.ops.CompositionOps;
import io.github.pho001.synaptik.tensor.operation.ScatterReduction;
import io.github.pho001.synaptik.tensor.ops.NormalizationOps;
import io.github.pho001.synaptik.tensor.ops.LossOps;
import io.github.pho001.synaptik.tensor.ops.AttentionOps;
import io.github.pho001.synaptik.tensor.operation.LossReduction;
import io.github.pho001.synaptik.tensor.operation.ScaledDotProductAttentionParameters;
import io.github.pho001.synaptik.tensor.ops.RandomOps;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.Objects;
import java.util.Optional;

/**
 * Immutable symbolic tensor value, containing a logical descriptor and optional producer port.
 *
 * <p>Calling an operation creates an expression; it does not allocate element storage, invoke a
 * backend, or make values available as Java arrays. Unbound inputs are identified by object
 * identity even when their descriptors are equal. Use the execution module to bind concrete
 * host values and evaluate an expression. {@link #backward()} likewise constructs symbolic
 * derivative expressions rather than executing a numerical backward pass.</p>
 *
 * <p>Tensor operands use operation-specific dtype promotion and shape broadcasting. Explicit
 * scalar arithmetic parameters match the input dtype, while {@code double} arithmetic overloads
 * create FLOAT64 scalars and require FLOAT64 input. Backend capability and finite-precision arithmetic remain
 * separate from frontend descriptor validity.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="lazyConstants"}
 *
 * @see TensorDescriptor
 * @see io.github.pho001.synaptik.tensor.ops.CreationOps
 * @see io.github.pho001.synaptik.tensor.dtype.DataTypePromotion
 * @see io.github.pho001.synaptik.tensor.shape.ShapeBroadcast
 */
public final class Tensor {
    private final TensorDescriptor descriptor;
    private final Optional<TensorProvenance> provenance;

    Tensor(TensorDescriptor descriptor, Optional<TensorProvenance> provenance) {
        this.descriptor = Objects.requireNonNull(descriptor, "descriptor");
        this.provenance = Objects.requireNonNull(provenance, "provenance");
    }

    /**
     * Declares an unbound symbolic leaf, identified by object identity rather than by its descriptor.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opInput"}
     * @param descriptor non-null logical dtype and shape of the unbound input
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @see TensorDescriptor
     */
    public static Tensor input(TensorDescriptor descriptor) {
        return new Tensor(descriptor, Optional.empty());
    }

    /**
     * Declares an unbound symbolic leaf, identified by object identity rather than by its descriptor.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opInput"}
     * @param dataType requested logical element type; iota accepts only INT32 or INT64
     * @param shape non-null requested logical dimensions, independent of physical storage
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @see TensorDescriptor
     */
    public static Tensor input(DataType dataType, Shape shape) {
        return input(new TensorDescriptor(dataType, shape));
    }

    /**
     * Invokes a seeded symbolic initializer and requires the requested dtype and shape; no storage is allocated.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opInitialized"}
     * @param shape non-null requested logical dimensions, independent of physical storage
     * @param dataType requested logical element type; iota accepts only INT32 or INT64
     * @param initializer symbolic seeded recipe required to return exactly the requested dtype and shape
     * @param seed deterministic seed passed unchanged to the symbolic initializer
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.CreationOps
     */
    public static Tensor initialized(Shape shape, DataType dataType, TensorInitializer initializer, long seed) {
        return CreationOps.initialized(shape, dataType, initializer, seed);
    }

    /**
     * Describes an exact constant fill whose scalar determines the element dtype.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opFull"}
     * @param shape non-null requested logical dimensions, independent of physical storage
     * @param value non-null exact typed scalar defining the constant value and dtype
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @see io.github.pho001.synaptik.tensor.ops.CreationOps
     */
    public static Tensor full(Shape shape, ScalarValue value) {
        return CreationOps.full(shape, value);
    }

    /**
     * Describes zero-based INT32 or INT64 coordinates along one axis, repeated on the other axes.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opIota"}
     * @param shape non-null requested logical dimensions, independent of physical storage
     * @param axis selected axis; negative indices count from the end of the input rank
     * @param dataType requested logical element type; iota accepts only INT32 or INT64
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.CreationOps
     */
    public static Tensor iota(Shape shape, int axis, DataType dataType) {
        return CreationOps.iota(shape, axis, dataType);
    }

    /**
     * Describes one exact rank-zero constant with one logical element.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScalar"}
     * @param value non-null exact typed scalar defining the constant value and dtype
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @see io.github.pho001.synaptik.tensor.ops.CreationOps
     */
    public static Tensor scalar(ScalarValue value) {
        return CreationOps.scalar(value);
    }

    /**
     * Inspects logical dtype and shape without evaluation or download.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opDescriptor"}
     * @return the immutable logical descriptor
     * @see TensorDescriptor
     */
    public TensorDescriptor descriptor() {
        return descriptor;
    }

    /**
     * Inspects the canonical producer and output position; unbound inputs have no producer.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opProvenance"}
     * @return empty for an unbound input, otherwise the producer and canonical output index
     * @see TensorDescriptor
     */
    public Optional<TensorProvenance> provenance() {
        CallbackProvenance.observe(this);
        return provenance;
    }

    // Lexical graph validation follows dependencies without exposing them to a callback.
    Optional<TensorProvenance> graphProvenance() { return provenance; }

    /**
     * Constructs symbolic reverse-mode gradients of this floating scalar; it does not execute a numerical backward pass.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opBackward"}
     * @return immutable symbolic derivatives, composable for higher derivatives
     * @throws IllegalArgumentException if this value is not a floating scalar
     * @see io.github.pho001.synaptik.tensor.ops.BinaryOps
     */
    public Gradients backward() {
        return Autograd.backward(this);
    }

    /**
     * Describes elementwise addition with same-category numeric promotion and right-aligned broadcasting for tensor operands.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAdd"}
     * @param right ordered right-hand tensor operand, with dtype and shape compatibility required by this operation
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.BinaryOps
     */
    public Tensor add(Tensor right) {
        return BinaryOps.add(this, right);
    }

    /**
     * Describes ordered elementwise subtraction with same-category numeric promotion and broadcasting for tensor operands.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSub"}
     * @param right ordered right-hand tensor operand, with dtype and shape compatibility required by this operation
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.BinaryOps
     */
    public Tensor sub(Tensor right) {
        return BinaryOps.sub(this, right);
    }

    /**
     * Describes elementwise multiplication with same-category numeric promotion and broadcasting for tensor operands.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMul"}
     * @param right ordered right-hand tensor operand, with dtype and shape compatibility required by this operation
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.BinaryOps
     */
    public Tensor mul(Tensor right) {
        return BinaryOps.mul(this, right);
    }

    /**
     * Describes floating elementwise division with promoted, broadcast tensor operands; runtime zero denominators are not checked during construction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opDiv"}
     * @param right ordered right-hand tensor operand, with dtype and shape compatibility required by this operation
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.BinaryOps
     */
    public Tensor div(Tensor right) {
        return BinaryOps.div(this, right);
    }

    /**
     * Describes floating negation or modular signed-integer negation, preserving dtype and shape; BOOL is rejected.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opNeg"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.UnaryOps
     */
    public Tensor neg() {
        return UnaryOps.neg(this);
    }

    /**
     * Describes floating 1/x with derivative -1/(x*x); runtime zero values are not checked.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opReciprocal"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.UnaryOps
     */
    public Tensor reciprocal() {
        return UnaryOps.reciprocal(this);
    }

    /**
     * Describes floating natural exponential with derivative exp(x).
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opExp"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.UnaryOps
     */
    public Tensor exp() {
        return UnaryOps.exp(this);
    }

    /**
     * Describes floating natural logarithm with derivative 1/x; runtime domain validity is not checked.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLog"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.UnaryOps
     */
    public Tensor log() {
        return UnaryOps.log(this);
    }

    /**
     * Describes floating principal square root with derivative 1/(2*sqrt(x)), singular at zero.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSqrt"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.UnaryOps
     */
    public Tensor sqrt() {
        return UnaryOps.sqrt(this);
    }

    /**
     * Inserts an explicit same-shape dtype conversion, including same-dtype requests; only floating-to-floating crossings propagate gradients.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opCast"}
     * @param targetDataType non-null logical dtype of each converted element
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.UnaryOps
     */
    public Tensor cast(DataType targetDataType) {
        return UnaryOps.cast(this, targetDataType);
    }

    /**
     * Sums numeric values over selected axes, preserving dtype; the empty-domain identity is typed zero.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSum"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor sum() {
        return ReductionOps.sum(this);
    }

    /**
     * Sums numeric values over selected axes, preserving dtype; the empty-domain identity is typed zero.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSum"}
     * @param axes unique selected axes; negative entries count from the end, and an explicit empty array selects no axes
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor sum(int... axes) {
        return ReductionOps.sum(this, axes);
    }

    /**
     * Sums numeric values over selected axes, preserving dtype; the empty-domain identity is typed zero.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSum"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @param keepDimensions whether each reduced axis remains as a singleton instead of being removed
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor sum(int axis, boolean keepDimensions) {
        return ReductionOps.sum(this, axis, keepDimensions);
    }

    /**
     * Sums numeric values over selected axes, preserving dtype; the empty-domain identity is typed zero.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSum"}
     * @param axes unique selected axes; negative entries count from the end, and an explicit empty array selects no axes
     * @param keepDimensions whether each reduced axis remains as a singleton instead of being removed
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor sum(int[] axes, boolean keepDimensions) {
        return ReductionOps.sum(this, axes, keepDimensions);
    }

    /**
     * Changes logical shape without changing logical element order; known element counts must agree and no physical layout is prescribed.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opReshape"}
     * @param targetShape exact output dimensions; known element counts must match the input
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.TransformOps
     */
    public Tensor reshape(Shape targetShape) {
        return TransformOps.reshape(this, targetShape);
    }

    /**
     * Changes logical shape without changing logical element order; known element counts must agree and no physical layout is prescribed.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opReshape"}
     * @param requestedShape static target sizes with at most one inferred -1; element counts must agree
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.TransformOps
     */
    public Tensor reshape(long... requestedShape) {
        return TransformOps.reshape(this, requestedShape);
    }

    /**
     * Broadcasts singleton or leading axes directionally to an exact shape; reverse mode sums duplicated contributions.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opExpand"}
     * @param targetShape target of at least input rank; right-aligned input extents must equal the target or be singleton
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.TransformOps
     */
    public Tensor expand(Shape targetShape) {
        return TransformOps.expand(this, targetShape);
    }

    /**
     * Broadcasts singleton or leading axes directionally to an exact shape; reverse mode sums duplicated contributions.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opExpand"}
     * @param requestedShape nonnegative target sizes satisfying directional broadcast compatibility
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.TransformOps
     */
    public Tensor expand(long... requestedShape) {
        return TransformOps.expand(this, requestedShape);
    }

    /**
     * Sums leading and aligned broadcast axes to an exact target shape, preserving the numeric dtype unless active autocast changes it. Compatibility of symbolic aligned extents is deferred.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSumToShape"}
     * @param targetShape target of rank no greater than the input; each right-aligned target extent must equal the input extent or be singleton
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor sumToShape(Shape targetShape) {
        return ReductionOps.sumToShape(this, targetShape);
    }

    /**
     * Inserts one statically singleton axis while preserving dtype and logical values.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opExpandDims"}
     * @param axis insertion position in [-rank-1,rank], normalized against the output rank
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.TransformOps
     */
    public Tensor expandDims(int axis) {
        return TransformOps.expandDims(this, axis);
    }

    /**
     * Removes one statically known singleton axis while preserving dtype and logical values.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSqueeze"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.TransformOps
     */
    public Tensor squeeze(int axis) {
        return TransformOps.squeeze(this, axis);
    }

    /**
     * Contracts vector/matrix inner dimensions and broadcasts leading batch axes; scalar operands are rejected.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMatmul"}
     * @param right ordered right-hand tensor operand, with dtype and shape compatibility required by this operation
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.LinearOps
     */
    public Tensor matmul(Tensor right) {
        return LinearOps.matmul(this, right);
    }

    /**
     * Computes a determinant per square matrix in the two trailing axes.
     * @return floating determinant tensor with both matrix axes removed
     */
    public Tensor determinant() {
        return LinearOps.determinant(this);
    }

    /**
     * Contracts tensor dimensions using Einstein notation.
     * @param equation subscript terms, optionally followed by explicit output subscripts after {@code ->}
     * @param inputs tensors in subscript term order
     * @return symbolic einsum result
     */
    public static Tensor einsum(String equation, Tensor... inputs) {
        return EinsumOps.einsum(equation, inputs);
    }

    /**
     * Applies input.matmul(weight.transpose()); input has rank at least one and weight is [outFeatures,inFeatures]. Operands must both be floating or both signed integral; widths may promote.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLinear"}
     * @param weight rank-two numeric matrix [outFeatures,inFeatures], in the same numeric category as this input
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.LinearOps
     */
    public Tensor linear(Tensor weight) {
        return LinearOps.linear(this, weight);
    }

    /**
     * Applies input.matmul(weight.transpose()) plus a rank-one [outFeatures] bias. Input has rank at least one; all operands must be in the same floating or signed-integral category, with width promotion.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLinear"}
     * @param weight rank-two numeric matrix [outFeatures,inFeatures], in the same numeric category as this input
     * @param bias numeric additive offset of exactly rank one and shape [outFeatures], in the same numeric category as input and weight
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.LinearOps
     */
    public Tensor linear(Tensor weight, Tensor bias) {
        return LinearOps.linear(this, weight, bias);
    }

    /**
     * Selects elementwise numeric minima; floating gradients split equally at equal operands.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMinimum"}
     * @param right ordered right-hand tensor operand, with dtype and shape compatibility required by this operation
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.BinaryOps
     */
    public Tensor minimum(Tensor right) { return BinaryOps.minimum(this, right); }

    /**
     * Selects elementwise numeric maxima; floating gradients split equally at equal operands.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMaximum"}
     * @param right ordered right-hand tensor operand, with dtype and shape compatibility required by this operation
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.BinaryOps
     */
    public Tensor maximum(Tensor right) { return BinaryOps.maximum(this, right); }

    /**
     * Describes floating exponentiation; runtime real-domain validity is not checked and exponent derivatives use log(base).
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opPow"}
     * @param right ordered right-hand tensor operand, with dtype and shape compatibility required by this operation
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.BinaryOps
     */
    public Tensor pow(Tensor right) { return BinaryOps.pow(this, right); }

    /**
     * Describes floating or signed integer absolute value; floating autograd chooses derivative zero at zero.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAbs"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.UnaryOps
     */
    public Tensor abs() { return UnaryOps.abs(this); }

    /**
     * Describes floating log(1+x) with derivative 1/(1+x).
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLog1p"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.UnaryOps
     */
    public Tensor log1p() { return UnaryOps.log1p(this); }

    /**
     * Describes floating exp(x)-1 with derivative exp(x).
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opExpm1"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.UnaryOps
     */
    public Tensor expm1() { return UnaryOps.expm1(this); }

    /**
     * Describes floating sine in radians with local derivative cosine.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSin"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.UnaryOps
     */
    public Tensor sin() { return UnaryOps.sin(this); }

    /**
     * Describes floating cosine in radians with local derivative negative sine.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opCos"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.UnaryOps
     */
    public Tensor cos() { return UnaryOps.cos(this); }

    /** Returns elementwise floating inverse cosine in radians. */
    public Tensor acos() { return UnaryOps.acos(this); }

    /** Returns elementwise floating inverse sine in radians. */
    public Tensor asin() { return UnaryOps.asin(this); }

    /** Returns elementwise floating inverse tangent in radians. */
    public Tensor atan() { return UnaryOps.atan(this); }

    /** Returns elementwise floating inverse hyperbolic cosine. */
    public Tensor acosh() { return UnaryOps.acosh(this); }

    /** Returns elementwise floating inverse hyperbolic sine. */
    public Tensor asinh() { return UnaryOps.asinh(this); }

    /** Returns elementwise floating inverse hyperbolic tangent. */
    public Tensor atanh() { return UnaryOps.atanh(this); }

    /** Returns elementwise floating hyperbolic cosine. */
    public Tensor cosh() { return UnaryOps.cosh(this); }

    /** Returns elementwise floating hyperbolic sine. */
    public Tensor sinh() { return UnaryOps.sinh(this); }

    /** Returns elementwise floating tangent of angles in radians. */
    public Tensor tan() { return UnaryOps.tan(this); }

    /** Rounds floating elements to the nearest integer in the input dtype, with ties to even. */
    public Tensor round() { return UnaryOps.round(this); }

    /**
     * Describes floating error function with derivative 2*exp(-x*x)/sqrt(pi).
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opErf"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.UnaryOps
     */
    public Tensor erf() { return UnaryOps.erf(this); }

    /**
     * Describes floating reciprocal square root with derivative -1/(2*x*sqrt(x)).
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opRsqrt"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.UnaryOps
     */
    public Tensor rsqrt() { return UnaryOps.rsqrt(this); }

    /**
     * Rounds floating values toward negative infinity; autograd chooses an identically zero derivative.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opFloor"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.UnaryOps
     */
    public Tensor floor() { return UnaryOps.floor(this); }

    /**
     * Rounds floating values toward positive infinity; autograd chooses an identically zero derivative.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opCeil"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.UnaryOps
     */
    public Tensor ceil() { return UnaryOps.ceil(this); }

    /**
     * Describes floating sign values; autograd chooses an identically zero derivative.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSign"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.UnaryOps
     */
    public Tensor sign() { return UnaryOps.sign(this); }

    /**
     * Describes numeric max(x,0), with floating derivative one only for strictly positive x.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opRelu"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.UnaryOps
     */
    public Tensor relu() { return UnaryOps.relu(this); }

    /**
     * Describes floating logistic activation 1/(1+exp(-x)), with derivative y*(1-y).
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSigmoid"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.UnaryOps
     */
    public Tensor sigmoid() { return UnaryOps.sigmoid(this); }

    /**
     * Describes floating hyperbolic tangent with derivative 1-y*y.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opTanh"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.UnaryOps
     */
    public Tensor tanh() { return UnaryOps.tanh(this); }

    /**
     * Describes Gaussian error linear activation x*(1+erf(x/sqrt(2)))/2, not its tanh approximation.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opGelu"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.UnaryOps
     */
    public Tensor gelu() { return UnaryOps.gelu(this); }

    /**
     * Describes GELU using the tanh approximation with cubic coefficient 0.044715; autograd differentiates this approximation.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opGeluTanhApproximation"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.UnaryOps
     */
    public Tensor geluTanhApproximation() { return UnaryOps.geluTanhApproximation(this); }

    /**
     * Describes floating x*sigmoid(x), with derivative sigmoid(x)*(1+x*(1-sigmoid(x))).
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSilu"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.UnaryOps
     */
    public Tensor silu() { return UnaryOps.silu(this); }

    /**
     * Tests floating elements for neither NaN nor infinity, returning same-shape BOOL with no gradient through the predicate.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opIsFinite"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.UnaryOps
     */
    public Tensor isFinite() { return UnaryOps.isFinite(this); }

    /**
     * Tests floating elements for NaN, returning same-shape BOOL with no gradient through the predicate.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opIsNaN"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.UnaryOps
     */
    public Tensor isNaN() { return UnaryOps.isNaN(this); }

    /**
     * Tests floating elements for either signed infinity, returning same-shape BOOL with no gradient through the predicate.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opIsInf"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.UnaryOps
     */
    public Tensor isInf() { return UnaryOps.isInf(this); }

    /**
     * Describes numeric greater-than comparison after same-category promotion and broadcasting, returning nondifferentiable BOOL.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opGreaterThan"}
     * @param right ordered right-hand tensor operand, with dtype and shape compatibility required by this operation
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ComparisonOps
     */
    public Tensor greaterThan(Tensor right) { return ComparisonOps.greaterThan(this, right); }

    /**
     * Describes numeric greater-than-or-equal comparison after same-category promotion and broadcasting, returning nondifferentiable BOOL.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opGreaterOrEqual"}
     * @param right ordered right-hand tensor operand, with dtype and shape compatibility required by this operation
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ComparisonOps
     */
    public Tensor greaterOrEqual(Tensor right) { return ComparisonOps.greaterOrEqual(this, right); }

    /**
     * Describes numeric less-than comparison after same-category promotion and broadcasting, returning nondifferentiable BOOL.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLessThan"}
     * @param right ordered right-hand tensor operand, with dtype and shape compatibility required by this operation
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ComparisonOps
     */
    public Tensor lessThan(Tensor right) { return ComparisonOps.lessThan(this, right); }

    /**
     * Describes numeric less-than-or-equal comparison after same-category promotion and broadcasting, returning nondifferentiable BOOL.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLessOrEqual"}
     * @param right ordered right-hand tensor operand, with dtype and shape compatibility required by this operation
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ComparisonOps
     */
    public Tensor lessOrEqual(Tensor right) { return ComparisonOps.lessOrEqual(this, right); }

    /**
     * Describes numeric equality comparison after same-category promotion and broadcasting, returning nondifferentiable BOOL.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opEqualTo"}
     * @param right ordered right-hand tensor operand, with dtype and shape compatibility required by this operation
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ComparisonOps
     */
    public Tensor equalTo(Tensor right) { return ComparisonOps.equalTo(this, right); }

    /**
     * Describes numeric inequality comparison after same-category promotion and broadcasting, returning nondifferentiable BOOL.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opNotEqualTo"}
     * @param right ordered right-hand tensor operand, with dtype and shape compatibility required by this operation
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ComparisonOps
     */
    public Tensor notEqualTo(Tensor right) { return ComparisonOps.notEqualTo(this, right); }

    /**
     * Describes broadcast BOOL conjunction; both operands must be BOOL, with no numeric promotion or derivatives.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLogicalAnd"}
     * @param right BOOL tensor broadcast-compatible with this BOOL input; no numeric promotion occurs
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.LogicalOps
     */
    public Tensor logicalAnd(Tensor right) { return LogicalOps.logicalAnd(this, right); }

    /**
     * Describes broadcast BOOL disjunction; both operands must be BOOL, with no numeric promotion or derivatives.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLogicalOr"}
     * @param right BOOL tensor broadcast-compatible with this BOOL input; no numeric promotion occurs
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.LogicalOps
     */
    public Tensor logicalOr(Tensor right) { return LogicalOps.logicalOr(this, right); }

    /**
     * Describes same-shape BOOL negation, which is nondifferentiable.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLogicalNot"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.LogicalOps
     */
    public Tensor logicalNot() { return LogicalOps.logicalNot(this); }

    /**
     * Selects branch values under a broadcast BOOL condition. Floating gradients route to the selected branch.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opWhere"}
     * @param condition BOOL selection condition broadcast with both branch tensors
     * @param ifTrue numeric or BOOL values chosen where the broadcast condition is true
     * @param ifFalse compatible numeric or BOOL values chosen where the broadcast condition is false
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.SelectionOps
     */
    public static Tensor where(Tensor condition, Tensor ifTrue, Tensor ifFalse) {
        return SelectionOps.where(condition, ifTrue, ifFalse);
    }

    /**
     * Adds an exact-dtype numeric scalar to each element, preserving shape and dtype without promotion.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAdd"}
     * @param value scalar operand matching input dtype exactly; double overloads create FLOAT64 and require FLOAT64 input, without promotion
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ScalarOps
     */
    public Tensor add(ScalarValue value) { return ScalarOps.add(this, value); }

    /**
     * Adds a FLOAT64 scalar to each element of a FLOAT64 input, preserving shape and dtype.
     * The double convenience form creates FLOAT64 constants and requires FLOAT64 input; it never rounds to the receiver dtype.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAdd"}
     * @param value scalar operand matching input dtype exactly; double overloads create FLOAT64 and require FLOAT64 input, without promotion
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ScalarOps
     */
    public Tensor add(double value) { return ScalarOps.add(this, value); }

    /**
     * Subtracts an exact-dtype numeric scalar from each element, preserving shape and dtype without promotion.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSub"}
     * @param value scalar operand matching input dtype exactly; double overloads create FLOAT64 and require FLOAT64 input, without promotion
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ScalarOps
     */
    public Tensor sub(ScalarValue value) { return ScalarOps.sub(this, value); }

    /**
     * Subtracts a FLOAT64 scalar from each element of a FLOAT64 input, preserving shape and dtype.
     * The double convenience form creates FLOAT64 constants and requires FLOAT64 input; it never rounds to the receiver dtype.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSub"}
     * @param value scalar operand matching input dtype exactly; double overloads create FLOAT64 and require FLOAT64 input, without promotion
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ScalarOps
     */
    public Tensor sub(double value) { return ScalarOps.sub(this, value); }

    /**
     * Multiplies each element by an exact-dtype numeric scalar, preserving shape and dtype without promotion.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMul"}
     * @param value scalar operand matching input dtype exactly; double overloads create FLOAT64 and require FLOAT64 input, without promotion
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ScalarOps
     */
    public Tensor mul(ScalarValue value) { return ScalarOps.mul(this, value); }

    /**
     * Multiplies each element of a FLOAT64 input by a FLOAT64 scalar, preserving shape and dtype.
     * The double convenience form creates FLOAT64 constants and requires FLOAT64 input; it never rounds to the receiver dtype.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMul"}
     * @param value scalar operand matching input dtype exactly; double overloads create FLOAT64 and require FLOAT64 input, without promotion
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ScalarOps
     */
    public Tensor mul(double value) { return ScalarOps.mul(this, value); }

    /**
     * Divides each element by an exact-dtype floating scalar without promotion; runtime zero denominators are not checked during construction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opDiv"}
     * @param value scalar operand matching input dtype exactly; double overloads create FLOAT64 and require FLOAT64 input, without promotion
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ScalarOps
     */
    public Tensor div(ScalarValue value) { return ScalarOps.div(this, value); }

    /**
     * Divides each FLOAT64 input element by a FLOAT64 scalar; runtime zero denominators are not checked during construction.
     * The double convenience form creates FLOAT64 constants and requires FLOAT64 input; it never rounds to the receiver dtype.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opDiv"}
     * @param value scalar operand matching input dtype exactly; double overloads create FLOAT64 and require FLOAT64 input, without promotion
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ScalarOps
     */
    public Tensor div(double value) { return ScalarOps.div(this, value); }

    /**
     * Selects elementwise numeric minima; floating gradients split equally at equal operands.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMinimum"}
     * @param value scalar operand matching input dtype exactly; double overloads create FLOAT64 and require FLOAT64 input, without promotion
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ScalarOps
     */
    public Tensor minimum(ScalarValue value) { return ScalarOps.minimum(this, value); }

    /**
     * Selects elementwise numeric minima; floating gradients split equally at equal operands.
     * The double convenience form creates FLOAT64 constants and requires FLOAT64 input; it never rounds to the receiver dtype.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMinimum"}
     * @param value scalar operand matching input dtype exactly; double overloads create FLOAT64 and require FLOAT64 input, without promotion
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ScalarOps
     */
    public Tensor minimum(double value) { return ScalarOps.minimum(this, value); }

    /**
     * Selects elementwise numeric maxima; floating gradients split equally at equal operands.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMaximum"}
     * @param value scalar operand matching input dtype exactly; double overloads create FLOAT64 and require FLOAT64 input, without promotion
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ScalarOps
     */
    public Tensor maximum(ScalarValue value) { return ScalarOps.maximum(this, value); }

    /**
     * Selects elementwise numeric maxima; floating gradients split equally at equal operands.
     * The double convenience form creates FLOAT64 constants and requires FLOAT64 input; it never rounds to the receiver dtype.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMaximum"}
     * @param value scalar operand matching input dtype exactly; double overloads create FLOAT64 and require FLOAT64 input, without promotion
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ScalarOps
     */
    public Tensor maximum(double value) { return ScalarOps.maximum(this, value); }

    /**
     * Describes floating exponentiation; runtime real-domain validity is not checked and exponent derivatives use log(base).
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opPow"}
     * @param value scalar operand matching input dtype exactly; double overloads create FLOAT64 and require FLOAT64 input, without promotion
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ScalarOps
     */
    public Tensor pow(ScalarValue value) { return ScalarOps.pow(this, value); }

    /**
     * Describes floating exponentiation; runtime real-domain validity is not checked and exponent derivatives use log(base).
     * The double convenience form creates FLOAT64 constants and requires FLOAT64 input; it never rounds to the receiver dtype.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opPow"}
     * @param value scalar operand matching input dtype exactly; double overloads create FLOAT64 and require FLOAT64 input, without promotion
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ScalarOps
     */
    public Tensor pow(double value) { return ScalarOps.pow(this, value); }

    /**
     * Clips floating values between two bounds; endpoint derivatives follow successive half-tie extrema rules.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opClamp"}
     * @param minValue lower clipping bound; explicit ScalarValue must match the input dtype
     * @param maxValue upper clipping bound; explicit ScalarValue must match the input dtype
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ScalarOps
     */
    public Tensor clamp(ScalarValue minValue, ScalarValue maxValue) {
        return ScalarOps.clamp(this, minValue, maxValue);
    }

    /**
     * Clips floating values between two bounds; endpoint derivatives follow successive half-tie extrema rules.
     * The double convenience form creates FLOAT64 constants and requires FLOAT64 input; it never rounds to the receiver dtype.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opClamp"}
     * @param minValue lower clipping bound represented as FLOAT64; input must be FLOAT64
     * @param maxValue upper clipping bound represented as FLOAT64; input must be FLOAT64
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ScalarOps
     */
    public Tensor clamp(double minValue, double maxValue) {
        return ScalarOps.clamp(this, minValue, maxValue);
    }

    /**
     * Clips numeric values below a bound; floating autograd chooses derivative one half at the boundary.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opClampMin"}
     * @param minValue lower clipping bound; explicit ScalarValue must match the input dtype
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ScalarOps
     */
    public Tensor clampMin(ScalarValue minValue) { return ScalarOps.clampMin(this, minValue); }

    /**
     * Clips numeric values below a bound; floating autograd chooses derivative one half at the boundary.
     * The double convenience form creates FLOAT64 constants and requires FLOAT64 input; it never rounds to the receiver dtype.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opClampMin"}
     * @param minValue lower clipping bound represented as FLOAT64; input must be FLOAT64
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ScalarOps
     */
    public Tensor clampMin(double minValue) { return ScalarOps.clampMin(this, minValue); }

    /**
     * Clips numeric values above a bound; floating autograd chooses derivative one half at the boundary.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opClampMax"}
     * @param maxValue upper clipping bound; explicit ScalarValue must match the input dtype
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ScalarOps
     */
    public Tensor clampMax(ScalarValue maxValue) { return ScalarOps.clampMax(this, maxValue); }

    /**
     * Clips numeric values above a bound; floating autograd chooses derivative one half at the boundary.
     * The double convenience form creates FLOAT64 constants and requires FLOAT64 input; it never rounds to the receiver dtype.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opClampMax"}
     * @param maxValue upper clipping bound represented as FLOAT64; input must be FLOAT64
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ScalarOps
     */
    public Tensor clampMax(double maxValue) { return ScalarOps.clampMax(this, maxValue); }

    /**
     * Sums numeric values over selected axes, preserving dtype; the empty-domain identity is typed zero.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSum"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor sum(int axis) { return ReductionOps.sum(this, axis, false); }

    /**
     * Averages floating values over selected axes; reverse mode divides the broadcast cotangent by the reduced count.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMean"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor mean() { return ReductionOps.mean(this); }

    /**
     * Averages floating values over selected axes; reverse mode divides the broadcast cotangent by the reduced count.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMean"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor mean(int axis) { return ReductionOps.mean(this, axis, false); }

    /**
     * Averages floating values over selected axes; reverse mode divides the broadcast cotangent by the reduced count.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMean"}
     * @param axes unique selected axes; negative entries count from the end, and an explicit empty array selects no axes
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor mean(int... axes) { return ReductionOps.mean(this, axes); }

    /**
     * Averages floating values over selected axes; reverse mode divides the broadcast cotangent by the reduced count.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMean"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @param keepDimensions whether each reduced axis remains as a singleton instead of being removed
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor mean(int axis, boolean keepDimensions) { return ReductionOps.mean(this, axis, keepDimensions); }

    /**
     * Averages floating values over selected axes; reverse mode divides the broadcast cotangent by the reduced count.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMean"}
     * @param axes unique selected axes; negative entries count from the end, and an explicit empty array selects no axes
     * @param keepDimensions whether each reduced axis remains as a singleton instead of being removed
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor mean(int[] axes, boolean keepDimensions) { return ReductionOps.mean(this, axes, keepDimensions); }

    /**
     * Multiplies numeric values over selected axes, preserving dtype; the empty-domain identity is typed one.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opProd"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor prod() { return ReductionOps.prod(this); }

    /**
     * Multiplies numeric values over selected axes, preserving dtype; the empty-domain identity is typed one.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opProd"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor prod(int axis) { return ReductionOps.prod(this, axis, false); }

    /**
     * Multiplies numeric values over selected axes, preserving dtype; the empty-domain identity is typed one.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opProd"}
     * @param axes unique selected axes; negative entries count from the end, and an explicit empty array selects no axes
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor prod(int... axes) { return ReductionOps.prod(this, axes); }

    /**
     * Multiplies numeric values over selected axes, preserving dtype; the empty-domain identity is typed one.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opProd"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @param keepDimensions whether each reduced axis remains as a singleton instead of being removed
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor prod(int axis, boolean keepDimensions) { return ReductionOps.prod(this, axis, keepDimensions); }

    /**
     * Multiplies numeric values over selected axes, preserving dtype; the empty-domain identity is typed one.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opProd"}
     * @param axes unique selected axes; negative entries count from the end, and an explicit empty array selects no axes
     * @param keepDimensions whether each reduced axis remains as a singleton instead of being removed
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor prod(int[] axes, boolean keepDimensions) { return ReductionOps.prod(this, axes, keepDimensions); }

    /**
     * Reduces numeric minima over selected axes; floating reverse mode distributes cotangents across tied extrema.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMin"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor min() { return ReductionOps.min(this); }

    /**
     * Reduces numeric minima over selected axes; floating reverse mode distributes cotangents across tied extrema.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMin"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor min(int axis) { return ReductionOps.min(this, axis, false); }

    /**
     * Reduces numeric minima over selected axes; floating reverse mode distributes cotangents across tied extrema.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMin"}
     * @param axes unique selected axes; negative entries count from the end, and an explicit empty array selects no axes
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor min(int... axes) { return ReductionOps.min(this, axes); }

    /**
     * Reduces numeric minima over selected axes; floating reverse mode distributes cotangents across tied extrema.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMin"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @param keepDimensions whether each reduced axis remains as a singleton instead of being removed
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor min(int axis, boolean keepDimensions) { return ReductionOps.min(this, axis, keepDimensions); }

    /**
     * Reduces numeric minima over selected axes; floating reverse mode distributes cotangents across tied extrema.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMin"}
     * @param axes unique selected axes; negative entries count from the end, and an explicit empty array selects no axes
     * @param keepDimensions whether each reduced axis remains as a singleton instead of being removed
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor min(int[] axes, boolean keepDimensions) { return ReductionOps.min(this, axes, keepDimensions); }

    /**
     * Reduces numeric maxima over selected axes; floating reverse mode distributes cotangents across tied extrema.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMax"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor max() { return ReductionOps.max(this); }

    /**
     * Reduces numeric maxima over selected axes; floating reverse mode distributes cotangents across tied extrema.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMax"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor max(int axis) { return ReductionOps.max(this, axis, false); }

    /**
     * Reduces numeric maxima over selected axes; floating reverse mode distributes cotangents across tied extrema.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMax"}
     * @param axes unique selected axes; negative entries count from the end, and an explicit empty array selects no axes
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor max(int... axes) { return ReductionOps.max(this, axes); }

    /**
     * Reduces numeric maxima over selected axes; floating reverse mode distributes cotangents across tied extrema.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMax"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @param keepDimensions whether each reduced axis remains as a singleton instead of being removed
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor max(int axis, boolean keepDimensions) { return ReductionOps.max(this, axis, keepDimensions); }

    /**
     * Reduces numeric maxima over selected axes; floating reverse mode distributes cotangents across tied extrema.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMax"}
     * @param axes unique selected axes; negative entries count from the end, and an explicit empty array selects no axes
     * @param keepDimensions whether each reduced axis remains as a singleton instead of being removed
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor max(int[] axes, boolean keepDimensions) { return ReductionOps.max(this, axes, keepDimensions); }

    /**
     * Reduces BOOL conjunction with empty-domain identity true; the operation is nondifferentiable.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAll"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor all() { return ReductionOps.all(this); }

    /**
     * Reduces BOOL conjunction with empty-domain identity true; the operation is nondifferentiable.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAll"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor all(int axis) { return ReductionOps.all(this, axis, false); }

    /**
     * Reduces BOOL conjunction with empty-domain identity true; the operation is nondifferentiable.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAll"}
     * @param axes unique selected axes; negative entries count from the end, and an explicit empty array selects no axes
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor all(int... axes) { return ReductionOps.all(this, axes); }

    /**
     * Reduces BOOL conjunction with empty-domain identity true; the operation is nondifferentiable.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAll"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @param keepDimensions whether each reduced axis remains as a singleton instead of being removed
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor all(int axis, boolean keepDimensions) { return ReductionOps.all(this, axis, keepDimensions); }

    /**
     * Reduces BOOL conjunction with empty-domain identity true; the operation is nondifferentiable.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAll"}
     * @param axes unique selected axes; negative entries count from the end, and an explicit empty array selects no axes
     * @param keepDimensions whether each reduced axis remains as a singleton instead of being removed
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor all(int[] axes, boolean keepDimensions) { return ReductionOps.all(this, axes, keepDimensions); }

    /**
     * Reduces BOOL disjunction with empty-domain identity false; the operation is nondifferentiable.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAny"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor any() { return ReductionOps.any(this); }

    /**
     * Reduces BOOL disjunction with empty-domain identity false; the operation is nondifferentiable.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAny"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor any(int axis) { return ReductionOps.any(this, axis, false); }

    /**
     * Reduces BOOL disjunction with empty-domain identity false; the operation is nondifferentiable.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAny"}
     * @param axes unique selected axes; negative entries count from the end, and an explicit empty array selects no axes
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor any(int... axes) { return ReductionOps.any(this, axes); }

    /**
     * Reduces BOOL disjunction with empty-domain identity false; the operation is nondifferentiable.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAny"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @param keepDimensions whether each reduced axis remains as a singleton instead of being removed
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor any(int axis, boolean keepDimensions) { return ReductionOps.any(this, axis, keepDimensions); }

    /**
     * Reduces BOOL disjunction with empty-domain identity false; the operation is nondifferentiable.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAny"}
     * @param axes unique selected axes; negative entries count from the end, and an explicit empty array selects no axes
     * @param keepDimensions whether each reduced axis remains as a singleton instead of being removed
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor any(int[] axes, boolean keepDimensions) { return ReductionOps.any(this, axes, keepDimensions); }

    /**
     * Sums numeric values over selected axes, preserving dtype; the empty-domain identity is typed zero.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSum"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @param mask BOOL keep-mask broadcast over the input or attention score domain
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor sum(int axis, Tensor mask) { return ReductionOps.sum(this, axis, mask); }

    /**
     * Averages floating values over selected axes; reverse mode divides the broadcast cotangent by the reduced count.
     * With no axis argument all axes are reduced; an explicit empty axes array is an identity reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMean"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @param mask BOOL keep-mask broadcast over the input or attention score domain
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor mean(int axis, Tensor mask) { return ReductionOps.mean(this, axis, mask); }

    /**
     * Describes stable floating log(sum(exp(x))) over explicit axes using a maximum shift.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLogSumExp"}
     * @param axes unique selected axes; negative entries count from the end, and an explicit empty array selects no axes
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor logSumExp(int... axes) { return ReductionOps.logSumExp(this, axes); }

    /**
     * Describes stable floating log(sum(exp(x))) over explicit axes using a maximum shift.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLogSumExp"}
     * @param axes unique selected axes; negative entries count from the end, and an explicit empty array selects no axes
     * @param keepDimensions whether each reduced axis remains as a singleton instead of being removed
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor logSumExp(int[] axes, boolean keepDimensions) { return ReductionOps.logSumExp(this, axes, keepDimensions); }

    /**
     * Describes floating sum((x-mean(x))^2)/(N-correction), with correction defaulting to zero.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opVariance"}
     * @param axes unique selected axes; negative entries count from the end, and an explicit empty array selects no axes
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor variance(int... axes) { return ReductionOps.variance(this, axes); }

    /**
     * Describes floating sum((x-mean(x))^2)/(N-correction), with correction defaulting to zero.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opVariance"}
     * @param axes unique selected axes; negative entries count from the end, and an explicit empty array selects no axes
     * @param keepDimensions whether each reduced axis remains as a singleton instead of being removed
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor variance(int[] axes, boolean keepDimensions) { return ReductionOps.variance(this, axes, keepDimensions); }

    /**
     * Describes square root of floating variance, with correction defaulting to zero; zero variance is a singular point mathematically.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opStandardDeviation"}
     * @param axes unique selected axes; negative entries count from the end, and an explicit empty array selects no axes
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor standardDeviation(int... axes) { return ReductionOps.standardDeviation(this, axes); }

    /**
     * Describes square root of floating variance, with correction defaulting to zero; zero variance is a singular point mathematically.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opStandardDeviation"}
     * @param axes unique selected axes; negative entries count from the end, and an explicit empty array selects no axes
     * @param keepDimensions whether each reduced axis remains as a singleton instead of being removed
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor standardDeviation(int[] axes, boolean keepDimensions) { return ReductionOps.standardDeviation(this, axes, keepDimensions); }

    /**
     * Sums floating absolute values over selected axes; the chosen derivative at zero is zero.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opL1Norm"}
     * @param axes unique selected axes; negative entries count from the end, and an explicit empty array selects no axes
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor l1Norm(int... axes) { return ReductionOps.l1Norm(this, axes); }

    /**
     * Sums floating absolute values over selected axes; the chosen derivative at zero is zero.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opL1Norm"}
     * @param axes unique selected axes; negative entries count from the end, and an explicit empty array selects no axes
     * @param keepDimensions whether each reduced axis remains as a singleton instead of being removed
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor l1Norm(int[] axes, boolean keepDimensions) { return ReductionOps.l1Norm(this, axes, keepDimensions); }

    /**
     * Describes floating sqrt(sum(x*x)) over selected axes; zero norm is a singular point mathematically.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opL2Norm"}
     * @param axes unique selected axes; negative entries count from the end, and an explicit empty array selects no axes
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor l2Norm(int... axes) { return ReductionOps.l2Norm(this, axes); }

    /**
     * Describes floating sqrt(sum(x*x)) over selected axes; zero norm is a singular point mathematically.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opL2Norm"}
     * @param axes unique selected axes; negative entries count from the end, and an explicit empty array selects no axes
     * @param keepDimensions whether each reduced axis remains as a singleton instead of being removed
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor l2Norm(int[] axes, boolean keepDimensions) { return ReductionOps.l2Norm(this, axes, keepDimensions); }

    /**
     * Describes floating sum((x-mean(x))^2)/(N-correction), with correction defaulting to zero.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opVariance"}
     * @param axes unique selected axes; negative entries count from the end, and an explicit empty array selects no axes
     * @param keepDimensions whether each reduced axis remains as a singleton instead of being removed
     * @param correction nonnegative degrees-of-freedom subtraction in the variance denominator N-correction
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor variance(int[] axes, boolean keepDimensions, long correction) { return ReductionOps.variance(this, axes, keepDimensions, correction); }

    /**
     * Describes square root of floating variance, with correction defaulting to zero; zero variance is a singular point mathematically.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opStandardDeviation"}
     * @param axes unique selected axes; negative entries count from the end, and an explicit empty array selects no axes
     * @param keepDimensions whether each reduced axis remains as a singleton instead of being removed
     * @param correction nonnegative degrees-of-freedom subtraction in the variance denominator N-correction
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor standardDeviation(int[] axes, boolean keepDimensions, long correction) { return ReductionOps.standardDeviation(this, axes, keepDimensions, correction); }

    /**
     * Returns INT64 minimum indices along one numeric axis; tie policy defaults to FIRST_INDEX and indices are nondifferentiable.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opArgMin"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor argMin(int axis) { return ReductionOps.argMin(this, axis); }

    /**
     * Returns INT64 minimum indices along one numeric axis; tie policy defaults to FIRST_INDEX and indices are nondifferentiable.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opArgMin"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @param keepDimensions whether each reduced axis remains as a singleton instead of being removed
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor argMin(int axis, boolean keepDimensions) { return ReductionOps.argMin(this, axis, keepDimensions); }

    /**
     * Returns INT64 minimum indices along one numeric axis; tie policy defaults to FIRST_INDEX and indices are nondifferentiable.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opArgMin"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @param keepDimensions whether each reduced axis remains as a singleton instead of being removed
     * @param tiePolicy deterministic choice of source index when multiple extrema compare equal
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor argMin(int axis, boolean keepDimensions, ArgExtremaTiePolicy tiePolicy) { return ReductionOps.argMin(this, axis, keepDimensions, tiePolicy); }

    /**
     * Returns INT64 maximum indices along one numeric axis; tie policy defaults to FIRST_INDEX and indices are nondifferentiable.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opArgMax"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor argMax(int axis) { return ReductionOps.argMax(this, axis); }

    /**
     * Returns INT64 maximum indices along one numeric axis; tie policy defaults to FIRST_INDEX and indices are nondifferentiable.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opArgMax"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @param keepDimensions whether each reduced axis remains as a singleton instead of being removed
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor argMax(int axis, boolean keepDimensions) { return ReductionOps.argMax(this, axis, keepDimensions); }

    /**
     * Returns INT64 maximum indices along one numeric axis; tie policy defaults to FIRST_INDEX and indices are nondifferentiable.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opArgMax"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @param keepDimensions whether each reduced axis remains as a singleton instead of being removed
     * @param tiePolicy deterministic choice of source index when multiple extrema compare equal
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor argMax(int axis, boolean keepDimensions, ArgExtremaTiePolicy tiePolicy) { return ReductionOps.argMax(this, axis, keepDimensions, tiePolicy); }

    /**
     * Describes a same-shape cumulative numeric sum; default order is inclusive and forward.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opCumSum"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor cumSum(int axis) { return ReductionOps.cumSum(this, axis); }

    /**
     * Describes a same-shape cumulative numeric sum; default order is inclusive and forward.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opCumSum"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @param exclusive whether each prefix excludes the element at the current position
     * @param reverse whether to traverse from the last coordinate toward the first
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor cumSum(int axis, boolean exclusive, boolean reverse) { return ReductionOps.cumSum(this, axis, exclusive, reverse); }

    /**
     * Describes a same-shape cumulative numeric product; default order is inclusive and forward.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opCumProd"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor cumProd(int axis) { return ReductionOps.cumProd(this, axis); }

    /**
     * Describes a same-shape cumulative numeric product; default order is inclusive and forward.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opCumProd"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @param exclusive whether each prefix excludes the element at the current position
     * @param reverse whether to traverse from the last coordinate toward the first
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor cumProd(int axis, boolean exclusive, boolean reverse) { return ReductionOps.cumProd(this, axis, exclusive, reverse); }

    /**
     * Orders values along one axis, ascending by default; BOOL is also admitted by descriptor inference and floating gradients follow the selected permutation.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSort"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor sort(int axis) { return ReductionOps.sort(this, axis); }

    /**
     * Orders values along one axis, ascending by default; BOOL is also admitted by descriptor inference and floating gradients follow the selected permutation.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSort"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @param descending whether to reverse the default ascending value ordering
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor sort(int axis, boolean descending) { return ReductionOps.sort(this, axis, descending); }

    /**
     * Returns INT64 ordering indices along one axis, ascending by default; BOOL is also admitted by descriptor inference and indices are nondifferentiable.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opArgsort"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor argsort(int axis) { return ReductionOps.argsort(this, axis); }

    /**
     * Returns INT64 ordering indices along one axis, ascending by default; BOOL is also admitted by descriptor inference and indices are nondifferentiable.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opArgsort"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @param descending whether to reverse the default ascending value ordering
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public Tensor argsort(int axis, boolean descending) { return ReductionOps.argsort(this, axis, descending); }

    /**
     * Selects values and INT64 source indices; defaults to the largest values in sorted order.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opTopK"}
     * @param k number of retained elements along the selected axis, bounded by its extent
     * @param axis selected axis; negative indices count from the end of the input rank
     * @return symbolic selected values and INT64 source indices
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public TopKResult topK(long k, int axis) { return ReductionOps.topK(this, k, axis); }

    /**
     * Selects values and INT64 source indices; defaults to the largest values in sorted order.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opTopK"}
     * @param k number of retained elements along the selected axis, bounded by its extent
     * @param axis selected axis; negative indices count from the end of the input rank
     * @param largest whether to select largest rather than smallest values
     * @param sorted whether selected top-k outputs are ordered by selected value
     * @return symbolic selected values and INT64 source indices
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ReductionOps
     */
    public TopKResult topK(long k, int axis, boolean largest, boolean sorted) { return ReductionOps.topK(this, k, axis, largest, sorted); }

    /**
     * Describes 1D channel-first grouped floating cross-correlation with optional per-output-channel bias.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opConv1d"}
     * @param weight floating convolution kernels [outChannels,inChannels/groups,spatial...] or linear matrix [outFeatures,inFeatures]
     * @param geometry validated spatial kernel, stride, padding, dilation and grouping or ceil-mode configuration
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ConvolutionOps
     */
    public Tensor conv1d(Tensor weight, Conv1dAttrs geometry) {
        return ConvolutionOps.conv1d(this, weight, geometry);
    }

    /**
     * Describes 1D channel-first grouped floating cross-correlation with optional per-output-channel bias.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opConv1d"}
     * @param weight floating convolution kernels [outChannels,inChannels/groups,spatial...] or linear matrix [outFeatures,inFeatures]
     * @param bias floating additive offset; for linear it broadcasts over the output feature axis, and for convolution it is one value per output channel
     * @param geometry validated spatial kernel, stride, padding, dilation and grouping or ceil-mode configuration
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ConvolutionOps
     */
    public Tensor conv1d(Tensor weight, Tensor bias, Conv1dAttrs geometry) {
        return ConvolutionOps.conv1d(this, weight, bias, geometry);
    }

    /**
     * Describes 2D channel-first grouped floating cross-correlation with optional per-output-channel bias.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opConv2d"}
     * @param weight floating convolution kernels [outChannels,inChannels/groups,spatial...] or linear matrix [outFeatures,inFeatures]
     * @param geometry validated spatial kernel, stride, padding, dilation and grouping or ceil-mode configuration
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ConvolutionOps
     */
    public Tensor conv2d(Tensor weight, Conv2dAttrs geometry) {
        return ConvolutionOps.conv2d(this, weight, geometry);
    }

    /**
     * Describes 2D channel-first grouped floating cross-correlation with optional per-output-channel bias.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opConv2d"}
     * @param weight floating convolution kernels [outChannels,inChannels/groups,spatial...] or linear matrix [outFeatures,inFeatures]
     * @param bias floating additive offset; for linear it broadcasts over the output feature axis, and for convolution it is one value per output channel
     * @param geometry validated spatial kernel, stride, padding, dilation and grouping or ceil-mode configuration
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ConvolutionOps
     */
    public Tensor conv2d(Tensor weight, Tensor bias, Conv2dAttrs geometry) {
        return ConvolutionOps.conv2d(this, weight, bias, geometry);
    }

    /**
     * Describes 3D channel-first grouped floating cross-correlation with optional per-output-channel bias.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opConv3d"}
     * @param weight floating convolution kernels [outChannels,inChannels/groups,spatial...] or linear matrix [outFeatures,inFeatures]
     * @param geometry validated spatial kernel, stride, padding, dilation and grouping or ceil-mode configuration
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ConvolutionOps
     */
    public Tensor conv3d(Tensor weight, Conv3dAttrs geometry) {
        return ConvolutionOps.conv3d(this, weight, geometry);
    }

    /**
     * Describes 3D channel-first grouped floating cross-correlation with optional per-output-channel bias.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opConv3d"}
     * @param weight floating convolution kernels [outChannels,inChannels/groups,spatial...] or linear matrix [outFeatures,inFeatures]
     * @param bias floating additive offset; for linear it broadcasts over the output feature axis, and for convolution it is one value per output channel
     * @param geometry validated spatial kernel, stride, padding, dilation and grouping or ceil-mode configuration
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.ConvolutionOps
     */
    public Tensor conv3d(Tensor weight, Tensor bias, Conv3dAttrs geometry) {
        return ConvolutionOps.conv3d(this, weight, bias, geometry);
    }

    /**
     * Selects floating maxima in 1D channel-first spatial windows, preserving batch/channel axes.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMaxPool1d"}
     * @param geometry validated spatial kernel, stride, padding, dilation and grouping or ceil-mode configuration
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.PoolingOps
     */
    public Tensor maxPool1d(MaxPool1dAttrs geometry) {
        return PoolingOps.maxPool1d(this, geometry);
    }

    /**
     * Selects floating maxima in 2D channel-first spatial windows, preserving batch/channel axes.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMaxPool2d"}
     * @param geometry validated spatial kernel, stride, padding, dilation and grouping or ceil-mode configuration
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.PoolingOps
     */
    public Tensor maxPool2d(MaxPool2dAttrs geometry) {
        return PoolingOps.maxPool2d(this, geometry);
    }

    /**
     * Selects floating maxima in 3D channel-first spatial windows, preserving batch/channel axes.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMaxPool3d"}
     * @param geometry validated spatial kernel, stride, padding, dilation and grouping or ceil-mode configuration
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.PoolingOps
     */
    public Tensor maxPool3d(MaxPool3dAttrs geometry) {
        return PoolingOps.maxPool3d(this, geometry);
    }

    /**
     * Averages floating values in 1D channel-first spatial windows, dividing by the fixed kernel element count including padded positions.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAveragePool1d"}
     * @param geometry validated spatial kernel, stride, padding, dilation and grouping or ceil-mode configuration
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.PoolingOps
     */
    public Tensor averagePool1d(AveragePool1dAttrs geometry) {
        return PoolingOps.averagePool1d(this, geometry);
    }

    /**
     * Averages floating values in 2D channel-first spatial windows, dividing by the fixed kernel element count including padded positions.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAveragePool2d"}
     * @param geometry validated spatial kernel, stride, padding, dilation and grouping or ceil-mode configuration
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.PoolingOps
     */
    public Tensor averagePool2d(AveragePool2dAttrs geometry) {
        return PoolingOps.averagePool2d(this, geometry);
    }

    /**
     * Averages floating values in 3D channel-first spatial windows, dividing by the fixed kernel element count including padded positions.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAveragePool3d"}
     * @param geometry validated spatial kernel, stride, padding, dilation and grouping or ceil-mode configuration
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.PoolingOps
     */
    public Tensor averagePool3d(AveragePool3dAttrs geometry) {
        return PoolingOps.averagePool3d(this, geometry);
    }

    /**
     * Extracts fixed-size windows along a static axis, replacing it by window count and appending the window-size axis.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opUnfold"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @param size positive number of elements in each extracted window
     * @param step nonzero slice stride, or positive distance between adjacent windows for unfold/fold
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.WindowOps
     */
    public Tensor unfold(int axis, long size, long step) {
        return WindowOps.unfold(this, axis, size, step);
    }

    /**
     * Sums windows back into one axis of an explicit output extent, accumulating overlaps. Input rank must be at least two; axes are normalized against input rank minus one, excluding the trailing window-size axis.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opFoldAxis"}
     * @param axis reconstructed axis normalized against effective rank {@code descriptor().shape().rank()-1}, excluding the trailing window-size axis; valid range is [-effectiveRank,effectiveRank-1]
     * @param outputSize nonnegative extent of the reconstructed fold axis
     * @param step nonzero slice stride, or positive distance between adjacent windows for unfold/fold
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.WindowOps
     */
    public Tensor foldAxis(int axis, long outputSize, long step) {
        return WindowOps.foldAxis(this, axis, outputSize, step);
    }

    /**
     * Extracts 2D spatial windows as [batch,channel-times-kernel,window-count] columns; default padding is typed zero.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opUnfold2d"}
     * @param window validated kernel, stride, padding, dilation and ceil-mode geometry for window extraction or overlap summation
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.WindowOps
     */
    public Tensor unfold2d(Window2dAttrs window) {
        return WindowOps.unfold2d(this, window);
    }

    /**
     * Extracts 2D spatial windows as [batch,channel-times-kernel,window-count] columns; default padding is typed zero.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opUnfold2d"}
     * @param window validated kernel, stride, padding, dilation and ceil-mode geometry for window extraction or overlap summation
     * @param paddingValue exact scalar used for out-of-domain window coordinates, matching the input dtype
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.WindowOps
     */
    public Tensor unfold2d(Window2dAttrs window, ScalarValue paddingValue) {
        return WindowOps.unfold2d(this, window, paddingValue);
    }

    /**
     * Sums overlapping 2D window columns into an exact output shape; this is an adjoint, not an overlap-normalized inverse.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opFold2d"}
     * @param outputShape exact target dimensions for the folded spatial tensor
     * @param window validated kernel, stride, padding, dilation and ceil-mode geometry for window extraction or overlap summation
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.WindowOps
     */
    public Tensor fold2d(Shape outputShape, Window2dAttrs window) {
        return WindowOps.fold2d(this, outputShape, window);
    }

    /**
     * Extracts 3D spatial windows as [batch,channel-times-kernel,window-count] columns; default padding is typed zero.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opUnfold3d"}
     * @param window validated kernel, stride, padding, dilation and ceil-mode geometry for window extraction or overlap summation
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.WindowOps
     */
    public Tensor unfold3d(Window3dAttrs window) {
        return WindowOps.unfold3d(this, window);
    }

    /**
     * Extracts 3D spatial windows as [batch,channel-times-kernel,window-count] columns; default padding is typed zero.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opUnfold3d"}
     * @param window validated kernel, stride, padding, dilation and ceil-mode geometry for window extraction or overlap summation
     * @param paddingValue exact scalar used for out-of-domain window coordinates, matching the input dtype
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.WindowOps
     */
    public Tensor unfold3d(Window3dAttrs window, ScalarValue paddingValue) {
        return WindowOps.unfold3d(this, window, paddingValue);
    }

    /**
     * Sums overlapping 3D window columns into an exact output shape; this is an adjoint, not an overlap-normalized inverse.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opFold3d"}
     * @param outputShape exact target dimensions for the folded spatial tensor
     * @param window validated kernel, stride, padding, dilation and ceil-mode geometry for window extraction or overlap summation
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.WindowOps
     */
    public Tensor fold3d(Shape outputShape, Window3dAttrs window) {
        return WindowOps.fold3d(this, outputShape, window);
    }

    /**
     * Reorders every logical axis using a complete duplicate-free permutation; reverse mode applies its inverse.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opPermute"}
     * @param requestedAxes complete duplicate-free input-axis permutation in output-axis order
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.TransformOps
     */
    public Tensor permute(int... requestedAxes) {
        return TransformOps.permute(this, requestedAxes);
    }

    /**
     * Swaps the two axes of a rank-two tensor; use permute for other ranks.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opTranspose"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @throws IllegalStateException if this tensor does not have rank two
     * @see io.github.pho001.synaptik.tensor.ops.TransformOps
     */
    public Tensor transpose() {
        return TransformOps.transpose(this);
    }

    /**
     * Creates a logical contiguous marker without allocation or a physical runtime-layout guarantee.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opContiguous"}
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @see io.github.pho001.synaptik.tensor.ops.TransformOps
     */
    public Tensor contiguous() {
        return TransformOps.contiguous(this);
    }

    /**
     * Selects end-exclusive strided slices; selected axes require static extents for end normalization.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSlice"}
     * @param starts per-selected-axis starting coordinates; explicit-length forms require nonnegative starts
     * @param ends exclusive per-selected-axis slice endpoints, normalized against static extents
     * @param axes unique selected axes; negative entries count from the end, and an explicit empty array selects no axes
     * @param steps nonzero per-selected-axis strides; negative strides reverse coordinate order
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.TransformOps
     */
    public Tensor slice(long[] starts, long[] ends, int[] axes, long[] steps) {
        return TransformOps.slice(this, starts, ends, axes, steps);
    }

    /**
     * Selects explicit-length strided slices, retaining deferred upper-bound checks for symbolic extents.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSliceByLength"}
     * @param starts per-selected-axis starting coordinates; explicit-length forms require nonnegative starts
     * @param lengths nonnegative number of selected elements per explicitly listed slice axis
     * @param axes unique selected axes; negative entries count from the end, and an explicit empty array selects no axes
     * @param steps nonzero per-selected-axis strides; negative strides reverse coordinate order
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.TransformOps
     */
    public Tensor sliceByLength(long[] starts, long[] lengths, int[] axes, long[] steps) {
        return TransformOps.sliceByLength(this, starts, lengths, axes, steps);
    }

    /**
     * Selects one end-exclusive strided axis slice; the default step is one.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSliceAxis"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @param fromInclusive first included coordinate, normalized against the selected static extent
     * @param toExclusive exclusive slice boundary after endpoint normalization
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.TransformOps
     */
    public Tensor sliceAxis(int axis, long fromInclusive, long toExclusive) {
        return TransformOps.sliceAxis(this, axis, fromInclusive, toExclusive);
    }

    /**
     * Selects one end-exclusive strided axis slice; the default step is one.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSliceAxis"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @param fromInclusive first included coordinate, normalized against the selected static extent
     * @param toExclusive exclusive slice boundary after endpoint normalization
     * @param step nonzero slice stride, or positive distance between adjacent windows for unfold/fold
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.TransformOps
     */
    public Tensor sliceAxis(int axis, long fromInclusive, long toExclusive, long step) {
        return TransformOps.sliceAxis(this, axis, fromInclusive, toExclusive, step);
    }

    /**
     * Reverses selected axes of a ranked tensor, including axes with symbolic extents.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opFlip"}
     * @param axes unique selected axes; negative entries count from the end, and an explicit empty array selects no axes
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.TransformOps
     */
    public Tensor flip(int... axes) {
        return TransformOps.flip(this, axes);
    }

    /**
     * Replaces a region in a new expression with matching-dtype, matching-rank updates; no tensor is mutated.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSliceUpdate"}
     * @param update same-dtype replacement or additive region values with the selected region shape
     * @param starts per-selected-axis starting coordinates; explicit-length forms require nonnegative starts
     * @param axes unique selected axes; negative entries count from the end, and an explicit empty array selects no axes
     * @param steps nonzero per-selected-axis strides; negative strides reverse coordinate order
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.TransformOps
     */
    public Tensor sliceUpdate(Tensor update, long[] starts, int[] axes, long[] steps) {
        return TransformOps.sliceUpdate(this, update, starts, axes, steps);
    }

    /**
     * Replaces a region in a new expression with matching-dtype, matching-rank updates; no tensor is mutated.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSliceUpdate"}
     * @param update same-dtype replacement or additive region values with the selected region shape
     * @param prefixShape nonnegative per-axis offsets of the selected region, encoded as a same-rank shape
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.TransformOps
     */
    public Tensor sliceUpdate(Tensor update, Shape prefixShape) {
        return TransformOps.sliceUpdate(this, update, prefixShape);
    }

    /**
     * Extracts an exact shape starting at the per-axis offsets in prefixShape.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opCropToShape"}
     * @param targetShape exact output dimensions of the same rank as input and prefixShape; each known offset plus target extent must not exceed the input extent
     * @param prefixShape nonnegative per-axis starting offsets, encoded as a shape of the same rank as input and targetShape
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.TransformOps
     */
    public Tensor cropToShape(Shape targetShape, Shape prefixShape) {
        return TransformOps.cropToShape(this, targetShape, prefixShape);
    }

    /**
     * Adds an update into a region of a new expression, accumulating rather than replacing existing values.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAddSlice"}
     * @param update same-dtype replacement or additive region values with the selected region shape
     * @param prefixShape nonnegative per-axis offsets of the selected region, encoded as a same-rank shape
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.TransformOps
     */
    public Tensor addSlice(Tensor update, Shape prefixShape) {
        return TransformOps.addSlice(this, update, prefixShape);
    }

    /**
     * Adds an update into a region of a new expression, accumulating rather than replacing existing values.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAddSlice"}
     * @param update same-dtype replacement or additive region values with the selected region shape
     * @param starts per-selected-axis starting coordinates; explicit-length forms require nonnegative starts
     * @param axes unique selected axes; negative entries count from the end, and an explicit empty array selects no axes
     * @param steps nonzero per-selected-axis strides; negative strides reverse coordinate order
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.TransformOps
     */
    public Tensor addSlice(Tensor update, long[] starts, int[] axes, long[] steps) {
        return TransformOps.addSlice(this, update, starts, axes, steps);
    }

    /**
     * Selects a coordinate and removes its axis; a negative index requires a static extent for normalization.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSelect"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @param index coordinate to select; negative coordinates require a static selected extent
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.IndexOps
     */
    public Tensor select(int axis, long index) {
        return IndexOps.select(this, axis, index);
    }

    /**
     * Replaces one data axis by the complete integral-index tensor shape; repeated indices accumulate data gradients.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opGather"}
     * @param indices INT32 or INT64 coordinates interpreted according to this indexing operation
     * @param axis selected axis; negative indices count from the end of the input rank
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.IndexOps
     */
    public Tensor gather(Tensor indices, int axis) {
        return IndexOps.gather(this, indices, axis);
    }

    /**
     * Gathers rows from this rank-two floating table using integral IDs; output shape is indices.shape followed by embedding width.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opEmbedding"}
     * @param indices INT32 or INT64 coordinates interpreted according to this indexing operation
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.IndexOps
     */
    public Tensor embedding(Tensor indices) {
        return IndexOps.embedding(this, indices);
    }

    /**
     * Appends a positive-depth BOOL indicator axis to integral indices; the result is nondifferentiable.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opOneHot"}
     * @param depth positive number of categories appended as the final BOOL indicator dimension
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.IndexOps
     */
    public Tensor oneHot(long depth) {
        return IndexOps.oneHot(this, depth);
    }

    /**
     * Gathers elements along one axis; indices have the data rank and do not exceed data extents on other axes.
     * The result has the indices shape.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opGatherElements"}
     * @param indices INT32 or INT64 coordinates in the range from zero to the selected data extent (exclusive)
     * @param axis selected axis; negative axes count from the end of the input rank
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.IndexOps
     */
    public Tensor gatherElements(Tensor indices, int axis) {
        return IndexOps.gatherElements(this, indices, axis);
    }

    /**
     * Gathers integral coordinate tuples with statically known last-axis tuple depth; batchDimensions defaults to zero.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opGatherNd"}
     * @param indices INT32 or INT64 coordinates interpreted according to this indexing operation
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.IndexOps
     */
    public Tensor gatherNd(Tensor indices) {
        return IndexOps.gatherNd(this, indices);
    }

    /**
     * Gathers integral coordinate tuples with statically known last-axis tuple depth; batchDimensions defaults to zero.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opGatherNd"}
     * @param indices INT32 or INT64 coordinates interpreted according to this indexing operation
     * @param batchDimensions number of leading data/index axes treated as matching independent batches, default zero
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.IndexOps
     */
    public Tensor gatherNd(Tensor indices, int batchDimensions) {
        return IndexOps.gatherNd(this, indices, batchDimensions);
    }

    /**
     * Updates coordinate-tuple destinations in a new tensor; updates have the corresponding gatherNd shape and base dtype.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScatterNd"}
     * @param indices INT32 or INT64 coordinates interpreted according to this indexing operation
     * @param updates same-dtype values with the exact shape prescribed by the corresponding gather operation
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.IndexOps
     */
    public Tensor scatterNd(Tensor indices, Tensor updates) {
        return IndexOps.scatterNd(this, indices, updates);
    }

    /**
     * Updates coordinate-tuple destinations in a new tensor; updates have the corresponding gatherNd shape and base dtype.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScatterNd"}
     * @param indices INT32 or INT64 coordinates interpreted according to this indexing operation
     * @param updates same-dtype values with the exact shape prescribed by the corresponding gather operation
     * @param reduction conflict-combination rule NONE, ADD, MUL, MIN or MAX as supported by ScatterReduction
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.IndexOps
     */
    public Tensor scatterNd(Tensor indices, Tensor updates, ScatterReduction reduction) {
        return IndexOps.scatterNd(this, indices, updates, reduction);
    }

    /**
     * Updates coordinate-tuple destinations in a new tensor; updates have the corresponding gatherNd shape and base dtype.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScatterNd"}
     * @param indices INT32 or INT64 coordinates interpreted according to this indexing operation
     * @param updates same-dtype values with the exact shape prescribed by the corresponding gather operation
     * @param reduction conflict-combination rule NONE, ADD, MUL, MIN or MAX as supported by ScatterReduction
     * @param batchDimensions number of leading data/index axes treated as matching independent batches, default zero
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.IndexOps
     */
    public Tensor scatterNd(Tensor indices, Tensor updates, ScatterReduction reduction, int batchDimensions) {
        return IndexOps.scatterNd(this, indices, updates, reduction, batchDimensions);
    }

    /**
     * Updates elements along one axis with replacement. Indices and updates have the same shape and data rank,
     * with nonselected extents no larger than the corresponding data extents.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScatterElements"}
     * @param indices INT32 or INT64 coordinates in the range from zero to the selected data extent (exclusive)
     * @param updates same-dtype values with exactly the indices shape
     * @param axis selected axis; negative axes count from the end of the input rank
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.IndexOps
     */
    public Tensor scatterElements(Tensor indices, Tensor updates, int axis) {
        return IndexOps.scatterElements(this, indices, updates, axis);
    }

    /**
     * Adds gather-shaped updates at integral-indexed destinations, accumulating repeats without mutating the base.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScatterAdd"}
     * @param indices INT32 or INT64 coordinates interpreted according to this indexing operation
     * @param updates same-dtype values with the exact shape prescribed by the corresponding gather operation
     * @param axis selected axis; negative indices count from the end of the input rank
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.IndexOps
     */
    public Tensor scatterAdd(Tensor indices, Tensor updates, int axis) {
        return IndexOps.scatterAdd(this, indices, updates, axis);
    }

    /**
     * Updates elements along one axis with the supplied reduction. Indices and updates have the same shape
     * and data rank, with nonselected extents no larger than the corresponding data extents.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScatterElements"}
     * @param indices INT32 or INT64 coordinates in the range from zero to the selected data extent (exclusive)
     * @param updates same-dtype values with exactly the indices shape
     * @param axis selected axis; negative axes count from the end of the input rank
     * @param reduction conflict-combination rule NONE, ADD, MUL, MIN or MAX as supported by ScatterReduction
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.IndexOps
     */
    public Tensor scatterElements(Tensor indices, Tensor updates, int axis, ScatterReduction reduction) {
        return IndexOps.scatterElements(this, indices, updates, axis, reduction);
    }

    /**
     * Pads each axis by nonnegative before/after counts using an exactly dtype-matching scalar constant.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opPad"}
     * @param before nonnegative padding count before the input along each axis, with one entry per rank
     * @param after nonnegative padding count after the input along each axis, with one entry per rank
     * @param constantValue padding fill represented in exactly the input dtype; the double overload creates a FLOAT64 scalar
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.TransformOps
     */
    public Tensor pad(long[] before, long[] after, double constantValue) {
        return TransformOps.pad(this, before, after, constantValue);
    }

    /**
     * Pads each axis by nonnegative before/after counts using an exactly dtype-matching scalar constant.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opPad"}
     * @param before nonnegative padding count before the input along each axis, with one entry per rank
     * @param after nonnegative padding count after the input along each axis, with one entry per rank
     * @param constantValue padding fill represented in exactly the input dtype; the double overload creates a FLOAT64 scalar
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.TransformOps
     */
    public Tensor pad(long[] before, long[] after, ScalarValue constantValue) {
        return TransformOps.pad(this, before, after, constantValue);
    }

    /**
     * Repeats logical values by one nonnegative count per axis; reverse mode sums repeated contributions.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opTile"}
     * @param repeats one nonnegative logical repetition count per input axis
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.TransformOps
     */
    public Tensor tile(long... repeats) {
        return TransformOps.tile(this, repeats);
    }

    /**
     * Joins nonempty same-dtype inputs along an existing axis, requiring all other dimensions to match.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opConcat"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @param inputs nonempty ordered input sequence; composition requires matching dtypes and compatible shapes
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.CompositionOps
     */
    public static Tensor concat(int axis, Tensor... inputs) {
        return CompositionOps.concat(axis, inputs);
    }

    /**
     * Inserts an axis enumerating nonempty same-dtype, identical-shape inputs.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opStack"}
     * @param axis insertion position in [-rank-1,rank], normalized against the output rank
     * @param inputs nonempty ordered input sequence; composition requires matching dtypes and compatible shapes
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.CompositionOps
     */
    public static Tensor stack(int axis, Tensor... inputs) {
        return CompositionOps.stack(axis, inputs);
    }

    /**
     * Returns ordered selections along a statically known axis, removing it from each output.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opUnstack"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @return immutable ordered symbolic selections
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.CompositionOps
     */
    public java.util.List<Tensor> unstack(int axis) {
        return CompositionOps.unstack(this, axis);
    }

    /**
     * Normalizes floating values along one axis using a maximum shift, preserving shape.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSoftmax"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.NormalizationOps
     */
    public Tensor softmax(int axis) {
        return NormalizationOps.softmax(this, axis);
    }

    /**
     * Describes stable floating log probabilities directly, rather than logging an already rounded softmax.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLogSoftmax"}
     * @param axis selected axis; negative indices count from the end of the input rank
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.NormalizationOps
     */
    public Tensor logSoftmax(int axis) {
        return NormalizationOps.logSoftmax(this, axis);
    }

    /**
     * Normalizes exact trailing normalizedShape by population mean/variance with optional scale and bias.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLayerNorm"}
     * @param normalizedShape exact trailing dimensions to normalize; affine parameters have this shape
     * @param epsilon finite positive stabilizer: FLOAT64/FLOAT32/BFLOAT16 matching the promoted result dtype, or required FLOAT32 metadata for FLOAT16/FP8 results
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.NormalizationOps
     */
    public Tensor layerNorm(Shape normalizedShape, ScalarValue epsilon) {
        return NormalizationOps.layerNorm(this, normalizedShape, epsilon);
    }

    /**
     * Normalizes exact trailing normalizedShape by population mean/variance with optional scale and bias.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLayerNorm"}
     * @param normalizedShape exact trailing dimensions to normalize; affine parameters have this shape
     * @param scale floating multiplicative affine coefficient matching normalizedShape or channel extent
     * @param bias floating additive coefficient whose exact shape equals normalizedShape, shared over prefix dimensions
     * @param epsilon finite positive stabilizer: FLOAT64/FLOAT32/BFLOAT16 matching the promoted result dtype, or required FLOAT32 metadata for FLOAT16/FP8 results
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.NormalizationOps
     */
    public Tensor layerNorm(Shape normalizedShape, Tensor scale, Tensor bias, ScalarValue epsilon) {
        return NormalizationOps.layerNorm(this, normalizedShape, scale, bias, epsilon);
    }

    /**
     * Normalizes exact trailing normalizedShape by root mean square plus epsilon, without mean subtraction and with optional scale.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opRmsNorm"}
     * @param normalizedShape exact trailing dimensions to normalize; affine parameters have this shape
     * @param epsilon finite positive stabilizer: FLOAT64/FLOAT32/BFLOAT16 matching the promoted result dtype, or required FLOAT32 metadata for FLOAT16/FP8 results
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.NormalizationOps
     */
    public Tensor rmsNorm(Shape normalizedShape, ScalarValue epsilon) {
        return NormalizationOps.rmsNorm(this, normalizedShape, epsilon);
    }

    /**
     * Normalizes exact trailing normalizedShape by root mean square plus epsilon, without mean subtraction and with optional scale.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opRmsNorm"}
     * @param normalizedShape exact trailing dimensions to normalize; affine parameters have this shape
     * @param scale floating multiplicative affine coefficient matching normalizedShape or channel extent
     * @param epsilon finite positive stabilizer: FLOAT64/FLOAT32/BFLOAT16 matching the promoted result dtype, or required FLOAT32 metadata for FLOAT16/FP8 results
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.NormalizationOps
     */
    public Tensor rmsNorm(Shape normalizedShape, Tensor scale, ScalarValue epsilon) {
        return NormalizationOps.rmsNorm(this, normalizedShape, scale, epsilon);
    }

    /**
     * Normalizes using explicit per-channel running statistics, scale and bias, without mutating state.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opBatchNormInference"}
     * @param channelAxis channel dimension whose extent matches the rank-one affine parameters and running statistics
     * @param scale floating multiplicative affine coefficient matching normalizedShape or channel extent
     * @param bias rank-one floating additive coefficient with one element per selected channel
     * @param runningMean explicit rank-one per-channel mean; training returns a new expression rather than mutating it
     * @param runningVariance explicit rank-one per-channel variance; training returns a new expression rather than mutating it
     * @param epsilon finite positive stabilizer: FLOAT64/FLOAT32/BFLOAT16 matching the promoted result dtype, or required FLOAT32 metadata for FLOAT16/FP8 results
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.NormalizationOps
     */
    public Tensor batchNormInference(int channelAxis, Tensor scale, Tensor bias, Tensor runningMean, Tensor runningVariance, ScalarValue epsilon) {
        return NormalizationOps.batchNormInference(this, channelAxis, scale, bias, runningMean, runningVariance, epsilon);
    }

    /**
     * Normalizes using current batch statistics and returns symbolic updated running mean/variance alongside output.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opBatchNormTraining"}
     * @param channelAxis channel dimension whose extent matches the rank-one affine parameters and running statistics
     * @param scale floating multiplicative affine coefficient matching normalizedShape or channel extent
     * @param bias rank-one floating additive coefficient with one element per selected channel
     * @param runningMean explicit rank-one per-channel mean; training returns a new expression rather than mutating it
     * @param runningVariance explicit rank-one per-channel variance; training returns a new expression rather than mutating it
     * @param momentum finite weight on the new running statistic in [0,1]: FLOAT64/FLOAT32/BFLOAT16 matching the promoted result dtype, or required FLOAT32 for FLOAT16/FP8 results
     * @param epsilon finite positive stabilizer: FLOAT64/FLOAT32/BFLOAT16 matching the promoted result dtype, or required FLOAT32 metadata for FLOAT16/FP8 results
     * @return symbolic normalized output and updated running-statistic values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.NormalizationOps
     */
    public BatchNormTrainingResult batchNormTraining(int channelAxis, Tensor scale, Tensor bias, Tensor runningMean, Tensor runningVariance, ScalarValue momentum, ScalarValue epsilon) {
        return NormalizationOps.batchNormTraining(this, channelAxis, scale, bias, runningMean, runningVariance, momentum, epsilon);
    }

    /**
     * Computes squared prediction error under an explicit NONE, SUM or MEAN loss reduction.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMeanSquaredError"}
     * @param target floating regression target with the same logical shape as this prediction; no broadcasting is performed
     * @param reduction NONE to preserve the unreduced loss shape, SUM for total loss, or MEAN for its valid-element average
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.LossOps
     */
    public Tensor meanSquaredError(Tensor target, LossReduction reduction) {
        return LossOps.meanSquaredError(this, target, reduction);
    }

    /**
     * Computes stable categorical cross entropy along classAxis; floating targets are dense weights and integral targets are class IDs.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opCategoricalCrossEntropyWithLogits"}
     * @param target dense floating class weights matching logits, or INT32/INT64 IDs with the class axis removed
     * @param classAxis logit dimension enumerating classes, removed from sparse target and unreduced loss shapes
     * @param reduction NONE to preserve the unreduced loss shape, SUM for total loss, or MEAN for its valid-element average
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.LossOps
     */
    public Tensor categoricalCrossEntropyWithLogits(Tensor target, int classAxis, LossReduction reduction) {
        return LossOps.categoricalCrossEntropyWithLogits(this, target, classAxis, reduction);
    }

    /**
     * Computes stable categorical cross entropy along classAxis; floating targets are dense weights and integral targets are class IDs.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opCategoricalCrossEntropyWithLogits"}
     * @param target INT32/INT64 class IDs with the class axis removed; ignoreIndex excludes matching IDs from loss and MEAN count
     * @param classAxis logit dimension enumerating classes, removed from sparse target and unreduced loss shapes
     * @param reduction NONE to preserve the unreduced loss shape, SUM for total loss, or MEAN for its valid-element average
     * @param ignoreIndex exact integral class ID to omit, in exactly the target dtype, including from MEAN denominator
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.LossOps
     */
    public Tensor categoricalCrossEntropyWithLogits(Tensor target, int classAxis, LossReduction reduction, ScalarValue ignoreIndex) {
        return LossOps.categoricalCrossEntropyWithLogits(this, target, classAxis, reduction, ignoreIndex);
    }

    /**
     * Describes softmax(scale*query*key^T)*value with optional BOOL keep-mask and causal restriction; default scale is inverse square root of query depth.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScaledDotProductAttention"}
     * @param key attention keys with trailing [keyLength,queryDepth] and compatible batch dimensions
     * @param value attention values with trailing [keyLength,valueDepth] and compatible batch dimensions
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.AttentionOps
     */
    public Tensor scaledDotProductAttention(Tensor key, Tensor value) {
        return AttentionOps.scaledDotProductAttention(this, key, value);
    }

    /**
     * Describes softmax(scale*query*key^T)*value with optional BOOL keep-mask and causal restriction; default scale is inverse square root of query depth.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScaledDotProductAttention"}
     * @param key attention keys with trailing [keyLength,queryDepth] and compatible batch dimensions
     * @param value attention values with trailing [keyLength,valueDepth] and compatible batch dimensions
     * @param parameters attention scale override and causal-mask policy; omission selects inverse-square-root depth scale and noncausal behavior
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.AttentionOps
     */
    public Tensor scaledDotProductAttention(Tensor key, Tensor value, ScaledDotProductAttentionParameters parameters) {
        return AttentionOps.scaledDotProductAttention(this, key, value, parameters);
    }

    /**
     * Describes softmax(scale*query*key^T)*value with optional BOOL keep-mask and causal restriction; default scale is inverse square root of query depth.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScaledDotProductAttention"}
     * @param key attention keys with trailing [keyLength,queryDepth] and compatible batch dimensions
     * @param value attention values with trailing [keyLength,valueDepth] and compatible batch dimensions
     * @param mask BOOL keep-mask broadcast over the input or attention score domain
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.AttentionOps
     */
    public Tensor scaledDotProductAttention(Tensor key, Tensor value, Tensor mask) {
        return AttentionOps.scaledDotProductAttention(this, key, value, mask);
    }

    /**
     * Describes softmax(scale*query*key^T)*value with optional BOOL keep-mask and causal restriction; default scale is inverse square root of query depth.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScaledDotProductAttention"}
     * @param key attention keys with trailing [keyLength,queryDepth] and compatible batch dimensions
     * @param value attention values with trailing [keyLength,valueDepth] and compatible batch dimensions
     * @param mask BOOL keep-mask broadcast over the input or attention score domain
     * @param parameters attention scale override and causal-mask policy; omission selects inverse-square-root depth scale and noncausal behavior
     * @return a symbolic result; construction does not allocate device storage or read element values
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.AttentionOps
     */
    public Tensor scaledDotProductAttention(Tensor key, Tensor value, Tensor mask, ScaledDotProductAttentionParameters parameters) {
        return AttentionOps.scaledDotProductAttention(this, key, value, mask, parameters);
    }

    /**
     * Returns attention output and canonical normalized probability weights from one producer.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScaledDotProductAttentionWithWeights"}
     * @param key attention keys with trailing [keyLength,queryDepth] and compatible batch dimensions
     * @param value attention values with trailing [keyLength,valueDepth] and compatible batch dimensions
     * @return symbolic attention output and normalized attention probability weights
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.AttentionOps
     */
    public ScaledDotProductAttentionResult scaledDotProductAttentionWithWeights(Tensor key, Tensor value) {
        return AttentionOps.scaledDotProductAttentionWithWeights(this, key, value);
    }

    /**
     * Returns attention output and canonical normalized probability weights from one producer.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScaledDotProductAttentionWithWeights"}
     * @param key attention keys with trailing [keyLength,queryDepth] and compatible batch dimensions
     * @param value attention values with trailing [keyLength,valueDepth] and compatible batch dimensions
     * @param parameters attention scale override and causal-mask policy; omission selects inverse-square-root depth scale and noncausal behavior
     * @return symbolic attention output and normalized attention probability weights
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.AttentionOps
     */
    public ScaledDotProductAttentionResult scaledDotProductAttentionWithWeights(Tensor key, Tensor value, ScaledDotProductAttentionParameters parameters) {
        return AttentionOps.scaledDotProductAttentionWithWeights(this, key, value, parameters);
    }

    /**
     * Returns attention output and canonical normalized probability weights from one producer.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScaledDotProductAttentionWithWeights"}
     * @param key attention keys with trailing [keyLength,queryDepth] and compatible batch dimensions
     * @param value attention values with trailing [keyLength,valueDepth] and compatible batch dimensions
     * @param mask BOOL keep-mask broadcast over the input or attention score domain
     * @return symbolic attention output and normalized attention probability weights
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.AttentionOps
     */
    public ScaledDotProductAttentionResult scaledDotProductAttentionWithWeights(Tensor key, Tensor value, Tensor mask) {
        return AttentionOps.scaledDotProductAttentionWithWeights(this, key, value, mask);
    }

    /**
     * Returns attention output and canonical normalized probability weights from one producer.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScaledDotProductAttentionWithWeights"}
     * @param key attention keys with trailing [keyLength,queryDepth] and compatible batch dimensions
     * @param value attention values with trailing [keyLength,valueDepth] and compatible batch dimensions
     * @param mask BOOL keep-mask broadcast over the input or attention score domain
     * @param parameters attention scale override and causal-mask policy; omission selects inverse-square-root depth scale and noncausal behavior
     * @return symbolic attention output and normalized attention probability weights
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.AttentionOps
     */
    public ScaledDotProductAttentionResult scaledDotProductAttentionWithWeights(Tensor key, Tensor value, Tensor mask, ScaledDotProductAttentionParameters parameters) {
        return AttentionOps.scaledDotProductAttentionWithWeights(this, key, value, mask, parameters);
    }

    /**
     * Applies inverted floating dropout using explicit graph RNG state and returns both output and continuation state.
     * <p>Example of this operation family (including prerequisites):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opDropout"}
     * @param probability finite probability of dropping each element, in [0,1); retained values are divided by 1-probability
     * @param state explicit RNG key/counter graph value; pass the returned nextState to advance the stream
     * @return symbolic output and explicit continuation RNG state
     * @throws NullPointerException if a required reference argument is null
     * @throws IllegalArgumentException if the operation dtype, shape or configuration requirements are violated
     * @see io.github.pho001.synaptik.tensor.ops.RandomOps
     */
    public DropoutResult dropout(double probability, GraphRngState state) {
        return RandomOps.dropout(this, probability, state);
    }
}
