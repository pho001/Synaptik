package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataTypeRules;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation.CastRounding;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.ReductionInference;
import io.github.pho001.synaptik.tensor.operation.ReductionOperation;
import io.github.pho001.synaptik.tensor.operation.ArgExtremaTiePolicy;
import io.github.pho001.synaptik.tensor.TopKResult;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.ShapeReduction;
import io.github.pho001.synaptik.tensor.precision.AutocastRules;

import java.util.Arrays;
import java.util.List;
import java.util.Objects;
import java.util.stream.IntStream;

/**
 * Constructs lazy reductions with canonical axes and shared descriptor inference.
 * <p>Floating value reductions participate in automatic differentiation; Boolean
 * results, arg-extrema and sorting indices do not carry derivatives. Sorting values
 * retain a source permutation for routing gradients. Exclusive cumulative sums start
 * with zero and exclusive products with one; an empty product also uses one.
 * Variance and standard-deviation overloads without correction use zero (population
 * statistics). A statically known contributor count not exceeding correction is
 * rejected; unresolved counts remain an execution concern. Sorting is stable, so
 * equally ordered elements retain source order.
 * <p>Initialized call forms:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSum"}
 *
 */
public final class ReductionOps {
    private ReductionOps() {
    }

    /**
     * Sums every axis of a numeric tensor to a scalar, preserving its data type.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSum"}
     * @see Tensor
     * @param input non-null numeric input
     * @return a fresh scalar sum; empty domains have the typed zero identity
     * @throws NullPointerException if input is null
     * @throws IllegalArgumentException if input is Boolean
     */
    public static Tensor sum(Tensor input) {
        Objects.requireNonNull(input, "input");
        if (!input.descriptor().shape().isRanked()) return reduceAll(input, Operation.ReduceKind.SUM);
        return sum(input, IntStream.range(0, input.descriptor().shape().rank()).toArray(), false);
    }

    /**
     * Sums selected axes and removes them. An explicit empty array is an identity reduction.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSum"}
     * @see Tensor
     * @param input non-null numeric input
     * @param axes non-null unique axes, allowing negative indices
     * @return a fresh reduction expression
     * @throws NullPointerException if input or axes is null
     * @throws IndexOutOfBoundsException if an axis is invalid
     * @throws IllegalArgumentException if input is Boolean or axes repeat
     */
    public static Tensor sum(Tensor input, int... axes) {
        return sum(input, axes, false);
    }

    /**
     * Sums one axis, optionally retaining it as a singleton.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSum"}
     * @see Tensor
     * @param input non-null numeric input
     * @param axis selected axis, allowing negative indices
     * @param keepDimensions whether the selected dimension remains as one
     * @return a fresh reduction expression
     * @throws NullPointerException if input is null
     * @throws IndexOutOfBoundsException if axis is invalid
     * @throws IllegalArgumentException if input is Boolean
     */
    public static Tensor sum(Tensor input, int axis, boolean keepDimensions) {
        return sum(input, new int[] {axis}, keepDimensions);
    }

    /**
     * Sums explicit axes in caller order using the original multi-axis reduction rules.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSum"}
     * @see Tensor
     * @param input non-null numeric input
     * @param axes non-null unique axes, allowing negative indices; not retained
     * @param keepDimensions whether selected dimensions remain as ones
     * @return a fresh reduction expression preserving the input type
     * @throws NullPointerException if input or axes is null
     * @throws IndexOutOfBoundsException if an axis is invalid
     * @throws IllegalArgumentException if input is Boolean or axes repeat
     */
    public static Tensor sum(Tensor input, int[] axes, boolean keepDimensions) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(axes, "axes");
        // Preserve the original public API's dtype-before-axis validation order.
        DataTypeRules.requireNumeric(input.descriptor().dataType(), "input");
        if (!input.descriptor().shape().isRanked())
            return produce(input, new ReductionOperation.Reduce(explicitAxes(input, axes), Operation.ReduceKind.SUM, keepDimensions));
        return AutocastRules.produce(
                new Operation.Sum(ShapeReduction.normalizeAxes(input.descriptor().shape(), axes), keepDimensions),
                List.of(input)).output(0);
    }

    /**
     * Sums leading and aligned broadcast axes to a target shape, preserving the numeric type unless active autocast changes it. Compatibility of symbolic aligned extents is deferred.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSumToShape"}
     * @see Tensor
     * @param input non-null numeric input
     * @param targetShape non-null target of rank no greater than input; each right-aligned target extent must equal the input extent or be singleton
     * @return a fresh reduction retaining the exact target shape
     * @throws NullPointerException if an argument is null
     * @throws IllegalArgumentException for Boolean inputs, rank growth or known incompatible sizes
     */
    public static Tensor sumToShape(Tensor input, Shape targetShape) {
        Objects.requireNonNull(input, "input");
        return AutocastRules.produce(new Operation.SumToShape(targetShape), List.of(input)).output(0);
    }

    private static int[] fullAxes(Tensor input) {
        Objects.requireNonNull(input, "input");
        return IntStream.range(0, input.descriptor().shape().rank()).toArray();
    }

    private static Tensor produce(Tensor input, ReductionOperation operation) {
        return AutocastRules.produce(operation, List.of(input)).output(0);
    }

    private static Tensor reduceAll(Tensor input, Operation.ReduceKind kind) {
        var axes = Tensor.full(Shape.of(0), ScalarValue.int64(0));
        return AutocastRules.produce(new Operation.ReduceWithAxes(Shape.scalar(), kind, false, false),
                List.of(input, axes)).output(0);
    }

    private static List<Integer> explicitAxes(Tensor input, int[] axes) {
        Shape shape = input.descriptor().shape();
        return shape.isRanked() ? ShapeReduction.normalizeAxes(shape, axes) : Arrays.stream(axes).boxed().toList();
    }

    private static int explicitAxis(Tensor input, int axis) {
        Shape shape = input.descriptor().shape();
        return shape.isRanked() ? shape.normalizeAxis(axis) : axis;
    }

    private static List<Integer> numericAxes(Tensor input, int[] axes) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(axes, "axes");
        DataTypeRules.requireNumeric(input.descriptor().dataType(), "input");
        return explicitAxes(input, axes);
    }

    private static List<Integer> floatingAxes(Tensor input, int[] axes, long correction) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(axes, "axes");
        DataTypeRules.requireFloating(input.descriptor().dataType(), "input");
        if (correction < 0) throw new IllegalArgumentException("correction must be non-negative: " + correction);
        return explicitAxes(input, axes);
    }

    private static List<Integer> booleanAxes(Tensor input, int[] axes) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(axes, "axes");
        requireBoolean(input);
        return explicitAxes(input, axes);
    }

    private static void requireBoolean(Tensor input) {
        if (input.descriptor().dataType() != DataType.BOOL) {
            throw new IllegalArgumentException("input must have BOOL data type, but was " + input.descriptor().dataType());
        }
    }

    /**
     * Constructs the arithmetic mean. Uses floating input. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions. Selected axes are removed unless keep is true. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMean"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor mean(Tensor input) {
        Objects.requireNonNull(input, "input");
        if (input.descriptor().shape().isRanked()) return mean(input, fullAxes(input), false);
        if (EncodedOps.isUnsigned(input)) return RuntimeShapeOps.reduce(input,
                Tensor.full(Shape.of(0), ScalarValue.int64(0)), Operation.ReduceKind.MEAN, false, false);
        DataTypeRules.requireFloating(input.descriptor().dataType(), "input");
        return reduceAll(input, Operation.ReduceKind.MEAN);
    }
    /**
     * Constructs a floating arithmetic mean or an exact truncating UINT32/UINT64 mean. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMean"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axes unique selected axes; negative values count from the end
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor mean(Tensor input, int... axes) { return mean(input, axes, false); }
    /**
     * Constructs a floating arithmetic mean or an exact truncating UINT32/UINT64 mean along one axis.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMean"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axis selected axis; negative values count from the end
     * @param keep whether reduced axes remain as singleton dimensions
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor mean(Tensor input, int axis, boolean keep) { return mean(input, new int[]{axis}, keep); }
    /**
     * Constructs a floating arithmetic mean or an exact truncating UINT32/UINT64 mean. Explicit empty axes select no dimensions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMean"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axes unique selected axes; negative values count from the end
     * @param keep whether reduced axes remain as singleton dimensions
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor mean(Tensor input, int[] axes, boolean keep) {
        if (EncodedOps.isUnsigned(input)) return EncodedOps.unsignedMean(input,
                explicitAxes(input, axes).stream().mapToInt(Integer::intValue).toArray(), keep);
        return produce(input, new ReductionOperation.Mean(floatingAxes(input, axes, 0), keep));
    }

    /**
     * Constructs the product. Uses numeric input. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions. Selected axes are removed unless keep is true. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opProd"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor prod(Tensor input) {
        Objects.requireNonNull(input, "input");
        if (input.descriptor().shape().isRanked()) return prod(input, fullAxes(input), false);
        return reduceAll(input, Operation.ReduceKind.PROD);
    }
    /**
     * Constructs the product. Uses numeric input. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions. Selected axes are removed unless keep is true. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opProd"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axes unique selected axes; negative values count from the end
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor prod(Tensor input, int... axes) { return prod(input, axes, false); }
    /**
     * Constructs the product. Uses numeric input. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions. Selected axes are removed unless keep is true. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opProd"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axis selected axis; negative values count from the end
     * @param keep whether reduced axes remain as singleton dimensions
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor prod(Tensor input, int axis, boolean keep) { return prod(input, new int[]{axis}, keep); }
    /**
     * Constructs the product. Uses numeric input. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions. Selected axes are removed unless keep is true. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opProd"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axes unique selected axes; negative values count from the end
     * @param keep whether reduced axes remain as singleton dimensions
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor prod(Tensor input, int[] axes, boolean keep) {
        return produce(input, new ReductionOperation.Prod(numericAxes(input, axes), keep));
    }

    /**
     * Constructs the minimum. Uses numeric input. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions. Selected axes are removed unless keep is true. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMin"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor min(Tensor input) {
        Objects.requireNonNull(input, "input");
        if (input.descriptor().shape().isRanked()) return min(input, fullAxes(input), false);
        DataTypeRules.requireNumeric(input.descriptor().dataType(), "input");
        return reduceAll(input, Operation.ReduceKind.MIN);
    }
    /**
     * Constructs the minimum. Uses numeric input. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions. Selected axes are removed unless keep is true. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMin"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axes unique selected axes; negative values count from the end
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor min(Tensor input, int... axes) { return min(input, axes, false); }
    /**
     * Constructs the minimum. Uses numeric input. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions. Selected axes are removed unless keep is true. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMin"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axis selected axis; negative values count from the end
     * @param keep whether reduced axes remain as singleton dimensions
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor min(Tensor input, int axis, boolean keep) { return min(input, new int[]{axis}, keep); }
    /**
     * Constructs the minimum. Uses numeric input. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions. Selected axes are removed unless keep is true. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMin"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axes unique selected axes; negative values count from the end
     * @param keep whether reduced axes remain as singleton dimensions
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor min(Tensor input, int[] axes, boolean keep) {
        return produce(input, new ReductionOperation.Min(numericAxes(input, axes), keep));
    }

    /**
     * Constructs the maximum. Uses numeric input. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions. Selected axes are removed unless keep is true. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMax"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor max(Tensor input) {
        Objects.requireNonNull(input, "input");
        if (input.descriptor().shape().isRanked()) return max(input, fullAxes(input), false);
        DataTypeRules.requireNumeric(input.descriptor().dataType(), "input");
        return reduceAll(input, Operation.ReduceKind.MAX);
    }
    /**
     * Constructs the maximum. Uses numeric input. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions. Selected axes are removed unless keep is true. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMax"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axes unique selected axes; negative values count from the end
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor max(Tensor input, int... axes) { return max(input, axes, false); }
    /**
     * Constructs the maximum. Uses numeric input. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions. Selected axes are removed unless keep is true. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMax"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axis selected axis; negative values count from the end
     * @param keep whether reduced axes remain as singleton dimensions
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor max(Tensor input, int axis, boolean keep) { return max(input, new int[]{axis}, keep); }
    /**
     * Constructs the maximum. Uses numeric input. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions. Selected axes are removed unless keep is true. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMax"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axes unique selected axes; negative values count from the end
     * @param keep whether reduced axes remain as singleton dimensions
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor max(Tensor input, int[] axes, boolean keep) {
        return produce(input, new ReductionOperation.Max(numericAxes(input, axes), keep));
    }

    /**
     * Constructs the Boolean conjunction. Uses BOOL input. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions. Selected axes are removed unless keep is true. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAll"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor all(Tensor input) {
        Objects.requireNonNull(input, "input");
        if (input.descriptor().shape().isRanked()) return all(input, fullAxes(input), false);
        requireBoolean(input);
        return reduceAll(input, Operation.ReduceKind.MIN);
    }
    /**
     * Constructs the Boolean conjunction. Uses BOOL input. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions. Selected axes are removed unless keep is true. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAll"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axes unique selected axes; negative values count from the end
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor all(Tensor input, int... axes) { return all(input, axes, false); }
    /**
     * Constructs the Boolean conjunction. Uses BOOL input. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions. Selected axes are removed unless keep is true. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAll"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axis selected axis; negative values count from the end
     * @param keep whether reduced axes remain as singleton dimensions
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor all(Tensor input, int axis, boolean keep) { return all(input, new int[]{axis}, keep); }
    /**
     * Constructs the Boolean conjunction. Uses BOOL input. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions. Selected axes are removed unless keep is true. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAll"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axes unique selected axes; negative values count from the end
     * @param keep whether reduced axes remain as singleton dimensions
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor all(Tensor input, int[] axes, boolean keep) {
        return produce(input, new ReductionOperation.All(booleanAxes(input, axes), keep));
    }

    /**
     * Constructs the Boolean disjunction. Uses BOOL input. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions. Selected axes are removed unless keep is true. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAny"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor any(Tensor input) {
        Objects.requireNonNull(input, "input");
        if (input.descriptor().shape().isRanked()) return any(input, fullAxes(input), false);
        requireBoolean(input);
        return reduceAll(input, Operation.ReduceKind.MAX);
    }
    /**
     * Constructs the Boolean disjunction. Uses BOOL input. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions. Selected axes are removed unless keep is true. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAny"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axes unique selected axes; negative values count from the end
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor any(Tensor input, int... axes) { return any(input, axes, false); }
    /**
     * Constructs the Boolean disjunction. Uses BOOL input. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions. Selected axes are removed unless keep is true. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAny"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axis selected axis; negative values count from the end
     * @param keep whether reduced axes remain as singleton dimensions
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor any(Tensor input, int axis, boolean keep) { return any(input, new int[]{axis}, keep); }
    /**
     * Constructs the Boolean disjunction. Uses BOOL input. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions. Selected axes are removed unless keep is true. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAny"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axes unique selected axes; negative values count from the end
     * @param keep whether reduced axes remain as singleton dimensions
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor any(Tensor input, int[] axes, boolean keep) {
        return produce(input, new ReductionOperation.Any(booleanAxes(input, axes), keep));
    }

    /**
     * Constructs the stable logarithm of the sum of exponentials. Uses floating input. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions. Selected axes are removed unless keep is true. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLogSumExp"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axes unique selected axes; negative values count from the end
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor logSumExp(Tensor input, int... axes) { return logSumExp(input, axes, false); }
    /**
     * Constructs the stable logarithm of the sum of exponentials. Uses floating input. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions. Selected axes are removed unless keep is true. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLogSumExp"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axes unique selected axes; negative values count from the end
     * @param keep whether reduced axes remain as singleton dimensions
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor logSumExp(Tensor input, int[] axes, boolean keep) {
        return produce(input, new ReductionOperation.LogSumExp(floatingAxes(input, axes, 0), keep));
    }
    /**
     * Constructs the sum of absolute values. Uses floating input. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions. Selected axes are removed unless keep is true. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opL1Norm"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axes unique selected axes; negative values count from the end
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor l1Norm(Tensor input, int... axes) { return l1Norm(input, axes, false); }
    /**
     * Constructs the sum of absolute values. Uses floating input. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions. Selected axes are removed unless keep is true. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opL1Norm"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axes unique selected axes; negative values count from the end
     * @param keep whether reduced axes remain as singleton dimensions
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor l1Norm(Tensor input, int[] axes, boolean keep) {
        return produce(input, new ReductionOperation.L1Norm(floatingAxes(input, axes, 0), keep));
    }
    /**
     * Constructs the square root of the sum of squares. Uses floating input. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions. Selected axes are removed unless keep is true. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opL2Norm"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axes unique selected axes; negative values count from the end
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor l2Norm(Tensor input, int... axes) { return l2Norm(input, axes, false); }
    /**
     * Constructs the square root of the sum of squares. Uses floating input. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions. Selected axes are removed unless keep is true. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opL2Norm"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axes unique selected axes; negative values count from the end
     * @param keep whether reduced axes remain as singleton dimensions
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor l2Norm(Tensor input, int[] axes, boolean keep) {
        return produce(input, new ReductionOperation.L2Norm(floatingAxes(input, axes, 0), keep));
    }
    /**
     * Constructs the variance with divisor domainCount - correction. Uses floating input. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions. Selected axes are removed unless keep is true. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opVariance"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axes unique selected axes; negative values count from the end
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor variance(Tensor input, int... axes) { return variance(input, axes, false, 0); }
    /**
     * Constructs the variance with divisor domainCount - correction. Uses floating input. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions. Selected axes are removed unless keep is true. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opVariance"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axes unique selected axes; negative values count from the end
     * @param keep whether reduced axes remain as singleton dimensions
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor variance(Tensor input, int[] axes, boolean keep) { return variance(input, axes, keep, 0); }
    /**
     * Constructs the variance with divisor domainCount - correction. Uses floating input. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions. Selected axes are removed unless keep is true. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opVariance"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axes unique selected axes; negative values count from the end
     * @param keep whether reduced axes remain as singleton dimensions
     * @param correction non-negative degrees-of-freedom subtraction; known domain count must exceed it
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor variance(Tensor input, int[] axes, boolean keep, long correction) {
        return produce(input, new ReductionOperation.Variance(floatingAxes(input, axes, correction), keep, correction));
    }
    /**
     * Constructs the square root of variance with divisor domainCount - correction. Uses floating input. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions. Selected axes are removed unless keep is true. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opStandardDeviation"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axes unique selected axes; negative values count from the end
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor standardDeviation(Tensor input, int... axes) {
        return standardDeviation(input, axes, false, 0);
    }
    /**
     * Constructs the square root of variance with divisor domainCount - correction. Uses floating input. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions. Selected axes are removed unless keep is true. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opStandardDeviation"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axes unique selected axes; negative values count from the end
     * @param keep whether reduced axes remain as singleton dimensions
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor standardDeviation(Tensor input, int[] axes, boolean keep) {
        return standardDeviation(input, axes, keep, 0);
    }
    /**
     * Constructs the square root of variance with divisor domainCount - correction. Uses floating input. Omitted axes reduce the whole tensor; explicit empty axes select no dimensions. Selected axes are removed unless keep is true. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opStandardDeviation"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axes unique selected axes; negative values count from the end
     * @param keep whether reduced axes remain as singleton dimensions
     * @param correction non-negative degrees-of-freedom subtraction; known domain count must exceed it
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor standardDeviation(Tensor input, int[] axes, boolean keep, long correction) {
        return produce(input, new ReductionOperation.StandardDeviation(floatingAxes(input, axes, correction), keep, correction));
    }

    /** Expands variance or standard deviation without narrowing the intermediate moments. */
    public static Tensor varianceComposition(Tensor input, ReductionOperation operation) {
        return switch (operation) {
            case ReductionOperation.Variance(var axes, var keep, var correction) ->
                    centeredVariance(input, operation, axes, keep, correction, false);
            case ReductionOperation.StandardDeviation(var axes, var keep, var correction) ->
                    centeredVariance(input, operation, axes, keep, correction, true);
            default -> throw new IllegalArgumentException("Expected variance or standard deviation");
        };
    }

    private static Tensor centeredVariance(Tensor input, ReductionOperation operation, List<Integer> axes,
                                            boolean keep, long correction, boolean standard) {
        var inputType = input.descriptor();
        var resultType = ReductionInference.infer(operation, List.of(inputType)).getFirst().dataType();
        var work = resultType == DataType.FLOAT64 ? resultType : DataType.FLOAT32;
        var x = input.cast(work);
        if (axes.isEmpty()) {
            var centered = x.sub(x);
            var squared = centered.mul(centered);
            return (standard ? squared.sqrt() : squared).cast(resultType);
        }

        long fixed = 1;
        Tensor count = null;
        var shape = inputType.shape();
        for (int axis : axes) {
            var extent = shape.isRanked() ? shape.dimension(axis).staticSize() : java.util.OptionalLong.empty();
            if (extent.isPresent()) fixed = Math.multiplyExact(fixed, extent.getAsLong());
            else {
                var actual = RuntimeShapeOps.extent(input, axis);
                count = count == null ? actual : count.mul(actual);
            }
        }
        Tensor divisor;
        if (count == null) {
            count = Tensor.scalar(ScalarValue.int64(fixed));
            divisor = Tensor.scalar(ScalarValue.int64(fixed - correction));
        } else {
            if (fixed != 1) count = count.mul(ScalarValue.int64(fixed));
            var degrees = ScalarValue.int64(correction);
            divisor = count.sub(degrees);
            // Reject invalid domains even when a different axis leaves no output elements.
            var bad = count.lessOrEqual(Tensor.scalar(degrees));
            x = RuntimeShapeOps.reshape(x, RuntimeShapeOps.shape(input).add(IndexOps.checkedZero(bad)), true, shape);
        }
        var selected = axes.stream().mapToInt(Integer::intValue).toArray();
        var mean = x.sum(selected, true).div(count.cast(work));
        var centered = x.sub(mean);
        var variance = centered.mul(centered).sum(selected, keep).div(divisor.cast(work));
        return (standard ? variance.sqrt() : variance).cast(resultType);
    }

    /** Expands masked sum or mean, ignoring excluded nonfinite payloads before summing. */
    public static Tensor maskedComposition(Tensor input, Tensor mask, ReductionOperation operation) {
        boolean mean = operation instanceof ReductionOperation.MaskedMean;
        int axis = switch (operation) {
            case ReductionOperation.MaskedMean reduction -> reduction.axis();
            case ReductionOperation.MaskedSum reduction -> reduction.axis();
            default -> throw new IllegalArgumentException("Expected masked sum or mean");
        };
        var type = ReductionInference.infer(operation, List.of(input.descriptor(), mask.descriptor())).getFirst().dataType();
        var shape = input.descriptor().shape();
        var maskShape = mask.descriptor().shape();
        if (!shape.isRanked() || !maskShape.isRanked())
            throw new IllegalArgumentException("Masked reduction composition requires ranked data and mask");
        if (shape.isFullyStatic() && maskShape.isFullyStatic()) {
            mask = mask.expand(shape);
        } else {
            var target = RuntimeShapeOps.shape(input);
            int prefix = shape.rank() - maskShape.rank();
            if (maskShape.rank() != 0) {
                var tail = RuntimeShapeOps.shape(input, prefix, shape.rank());
                var actual = RuntimeShapeOps.shape(mask);
                var bad = actual.notEqualTo(tail).logicalAnd(actual.notEqualTo(Tensor.scalar(ScalarValue.int64(1))));
                var invalid = bad.cast(DataType.INT64).max(0).greaterThan(Tensor.scalar(ScalarValue.int64(0)));
                target = target.add(IndexOps.checkedZero(invalid));
            }
            mask = new TensorProducer(new Operation.ExpandFromShape(shape), List.of(mask, target)).output(0);
        }
        var work = mean && type != DataType.FLOAT64 ? DataType.FLOAT32 : type;
        var x = input.cast(work);
        var values = Tensor.where(mask, x, Tensor.scalar(ScalarValue.zero(work)));
        var extent = shape.dimension(axis).staticSize();
        var total = extent.orElse(-1) == 1 ? values.squeeze(axis) : values.sum(axis, false);
        if (extent.isEmpty()) {
            // The native singleton reduction returns its lane, not a sum initialized with +0.
            var after = new long[shape.rank()];
            after[axis] = 1;
            var first = values.pad(new long[shape.rank()], after, ScalarValue.zero(work))
                    .gather(Tensor.scalar(ScalarValue.int64(0)), axis);
            var singleton = RuntimeShapeOps.extent(input, axis).equalTo(Tensor.scalar(ScalarValue.int64(1)));
            total = Tensor.where(singleton, first, total);
        }
        if (!mean) return total;
        return total.div(mask.cast(DataType.INT64).sum(axis, false).cast(work)).cast(type);
    }

    /**
     * Sums selected floating input values where the Boolean mask is true, removes the selected axis, and retains input dtype subject to active autocast.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSum"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axis selected axis; negative values count from the end
     * @param mask Boolean inclusion mask broadcastable exactly to the required data/score shape
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor sum(Tensor input, int axis, Tensor mask) {
        return masked(input, mask, axis, false);
    }
    /**
     * Constructs the arithmetic mean. Uses floating input. Only true mask entries contribute; the selected axis is removed. The result retains input dtype subject to active autocast rules.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMean"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axis selected axis; negative values count from the end
     * @param mask Boolean inclusion mask broadcastable exactly to the required data/score shape
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor mean(Tensor input, int axis, Tensor mask) {
        return masked(input, mask, axis, true);
    }
    private static Tensor masked(Tensor input, Tensor mask, int axis, boolean mean) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(mask, "mask");
        DataTypeRules.requireFloating(input.descriptor().dataType(), "input");
        if (mask.descriptor().dataType() != DataType.BOOL) {
            throw new IllegalArgumentException("mask must have BOOL data type, but was " + mask.descriptor().dataType());
        }
        int normalized = explicitAxis(input, axis);
        return AutocastRules.produce(mean ? new ReductionOperation.MaskedMean(normalized)
                : new ReductionOperation.MaskedSum(normalized), List.of(input, mask)).output(0);
    }

    /**
     * Constructs the index of the minimum. Returns INT64, removing the axis unless keep is true. The default tie policy is FIRST_INDEX; statically empty axes are rejected. Integer indices are not differentiable.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opArgMin"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axis selected axis; negative values count from the end
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor argMin(Tensor input, int axis) {
        return argMin(input, axis, false, ArgExtremaTiePolicy.FIRST_INDEX);
    }
    /**
     * Constructs the index of the minimum. Returns INT64, removing the axis unless keep is true. The default tie policy is FIRST_INDEX; statically empty axes are rejected. Integer indices are not differentiable.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opArgMin"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axis selected axis; negative values count from the end
     * @param keep whether reduced axes remain as singleton dimensions
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor argMin(Tensor input, int axis, boolean keep) {
        return argMin(input, axis, keep, ArgExtremaTiePolicy.FIRST_INDEX);
    }
    /**
     * Constructs the index of the minimum. Returns INT64, removing the axis unless keep is true. The default tie policy is FIRST_INDEX; statically empty axes are rejected. Integer indices are not differentiable.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opArgMin"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axis selected axis; negative values count from the end
     * @param keep whether reduced axes remain as singleton dimensions
     * @param tiePolicy policy selecting the first or last index among tied extrema
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor argMin(Tensor input, int axis, boolean keep, ArgExtremaTiePolicy tiePolicy) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(tiePolicy, "tiePolicy");
        DataTypeRules.requireNumeric(input.descriptor().dataType(), "input");
        if (input.descriptor().encodedDataType().isPresent()) input = orderedKey(input, false, false);
        return new TensorProducer(new ReductionOperation.ArgMin(
                explicitAxis(input, axis), keep, tiePolicy), List.of(input)).output(0);
    }
    /**
     * Constructs the index of the maximum. Returns INT64, removing the axis unless keep is true. The default tie policy is FIRST_INDEX; statically empty axes are rejected. Integer indices are not differentiable.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opArgMax"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axis selected axis; negative values count from the end
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor argMax(Tensor input, int axis) {
        return argMax(input, axis, false, ArgExtremaTiePolicy.FIRST_INDEX);
    }
    /**
     * Constructs the index of the maximum. Returns INT64, removing the axis unless keep is true. The default tie policy is FIRST_INDEX; statically empty axes are rejected. Integer indices are not differentiable.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opArgMax"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axis selected axis; negative values count from the end
     * @param keep whether reduced axes remain as singleton dimensions
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor argMax(Tensor input, int axis, boolean keep) {
        return argMax(input, axis, keep, ArgExtremaTiePolicy.FIRST_INDEX);
    }
    /**
     * Constructs the index of the maximum. Returns INT64, removing the axis unless keep is true. The default tie policy is FIRST_INDEX; statically empty axes are rejected. Integer indices are not differentiable.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opArgMax"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axis selected axis; negative values count from the end
     * @param keep whether reduced axes remain as singleton dimensions
     * @param tiePolicy policy selecting the first or last index among tied extrema
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor argMax(Tensor input, int axis, boolean keep, ArgExtremaTiePolicy tiePolicy) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(tiePolicy, "tiePolicy");
        DataTypeRules.requireNumeric(input.descriptor().dataType(), "input");
        if (input.descriptor().encodedDataType().isPresent()) input = orderedKey(input, false, true);
        return new TensorProducer(new ReductionOperation.ArgMax(
                explicitAxis(input, axis), keep, tiePolicy), List.of(input)).output(0);
    }

    /**
     * Constructs the cumulative sum. Output shape and dtype equal input; inclusive forward traversal is the default.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opCumSum"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axis selected axis; negative values count from the end
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor cumSum(Tensor input, int axis) { return cumSum(input, axis, false, false); }
    /**
     * Constructs the cumulative sum. Output shape and dtype equal input; inclusive forward traversal is the default.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opCumSum"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axis selected axis; negative values count from the end
     * @param exclusive whether each prefix excludes its current element; omitted means false
     * @param reverse whether traversal runs from the final time/axis position toward the first
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor cumSum(Tensor input, int axis, boolean exclusive, boolean reverse) {
        Objects.requireNonNull(input, "input");
        DataTypeRules.requireNumeric(input.descriptor().dataType(), "input");
        return new TensorProducer(new ReductionOperation.CumSum(
                explicitAxis(input, axis), exclusive, reverse), List.of(input)).output(0);
    }
    /**
     * Constructs the cumulative product. Output shape and dtype equal input; inclusive forward traversal is the default.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opCumProd"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axis selected axis; negative values count from the end
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor cumProd(Tensor input, int axis) { return cumProd(input, axis, false, false); }
    /**
     * Constructs the cumulative product. Output shape and dtype equal input; inclusive forward traversal is the default.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opCumProd"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axis selected axis; negative values count from the end
     * @param exclusive whether each prefix excludes its current element; omitted means false
     * @param reverse whether traversal runs from the final time/axis position toward the first
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor cumProd(Tensor input, int axis, boolean exclusive, boolean reverse) {
        Objects.requireNonNull(input, "input");
        DataTypeRules.requireNumeric(input.descriptor().dataType(), "input");
        return new TensorProducer(new ReductionOperation.CumProd(
                explicitAxis(input, axis), exclusive, reverse), List.of(input)).output(0);
    }

    /**
     * Returns integer comparison keys, keeping stored subnormals distinct and tying all NaNs.
     * The caller selects the signed-zero tie policy and which end of the order holds NaNs.
     * Logical floating formats are decoded for comparison only. Unsigned logical formats
     * are mapped without losing bits. Ordinary integers are keys and Boolean keys are zero or one.
     */
    public static Tensor orderedKey(Tensor input, boolean tieSignedZeros, boolean nanHigh) {
        var encoding = input.descriptor().encodedDataType().orElse(null);
        if (encoding != null) {
            if (encoding.unsigned()) return EncodedOps.unsignedOrderKey(input);
            input = EncodedOps.cast(input, null, DataType.FLOAT32, true, CastRounding.UP);
        }
        var type = input.descriptor().dataType();
        if (type.isIntegral()) return input;
        if (type.isBoolean()) return input.cast(DataType.INT32);
        var format = type == DataType.FLOAT64 ? type : DataType.FLOAT32;
        var keyType = format == DataType.FLOAT64 ? DataType.INT64 : DataType.INT32;
        var work = type == format ? input : input.cast(format);
        var bits = new TensorProducer(new ElementwiseOperation.BitCast(keyType), List.of(work)).output(0);
        var highest = Tensor.scalar(keyLimit(keyType, true));
        var magnitude = new TensorProducer(ElementwiseOperation.Bitwise.AND, List.of(bits, highest)).output(0);
        var negative = tieSignedZeros ? magnitude.neg()
                : new TensorProducer(ElementwiseOperation.Bitwise.XOR, List.of(bits, highest)).output(0);
        var ordered = Tensor.where(bits.lessThan(Tensor.scalar(ScalarValue.zero(keyType))), negative, bits);
        long lastOrdered = format.floatingOrderedMagnitudeLimit();
        var cutoff = Tensor.scalar(keyType == DataType.INT64 ? ScalarValue.int64(lastOrdered) : ScalarValue.int32((int) lastOrdered));
        return Tensor.where(magnitude.greaterThan(cutoff), nanHigh ? highest : Tensor.scalar(keyLimit(keyType, false)), ordered);
    }

    static ScalarValue keyLimit(DataType type, boolean high) {
        return type == DataType.INT64 ? ScalarValue.int64(high ? Long.MAX_VALUE : Long.MIN_VALUE)
                : ScalarValue.int32(high ? Integer.MAX_VALUE : Integer.MIN_VALUE);
    }

    /** Expresses stable full-axis ordering with a positive-count selection, including a runtime empty axis. */
    public static TopKResult sortComposition(Tensor input, int axis, boolean descending) {
        var shape = input.descriptor().shape();
        int selected = shape.normalizeAxis(axis);
        var keys = orderedKey(input, false, true);
        var extent = shape.dimension(selected).staticSize();
        if (extent.isPresent()) {
            var selectedKeys = keys.topK(extent.getAsLong(), selected, descending, true);
            return keys == input ? selectedKeys
                    : new TopKResult(input.gatherElements(selectedKeys.indices(), selected), selectedKeys.indices());
        }

        // The sentinel is no better than any input key, and its index loses every boundary tie.
        var after = new long[shape.rank()];
        after[selected] = 1;
        var padded = keys.pad(new long[shape.rank()], after, keyLimit(keys.descriptor().dataType(), !descending));
        var length = RuntimeShapeOps.shape(input, selected, selected + 1);
        var one = Tensor.full(Shape.of(1), ScalarValue.int64(1));
        var k = Tensor.where(length.lessThan(one), one, length);
        var picked = RuntimeShapeOps.topK(padded, k, selected, descending, true).indices();
        var zero = Tensor.full(Shape.of(1), ScalarValue.int64(0));
        var axes = Tensor.full(Shape.of(1), ScalarValue.int64(selected));
        var trimmed = RuntimeShapeOps.slice(picked, zero, length, axes, null, shape);
        var indices = RuntimeShapeOps.reshape(trimmed, RuntimeShapeOps.shape(input), true, shape);
        return new TopKResult(input.gatherElements(indices, selected), indices);
    }

    /**
     * Constructs the sorted values. Output shape equals input; argsort returns INT64 indices while sort preserves input dtype. The overload without descending uses ascending order.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSort"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axis selected axis; negative values count from the end
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor sort(Tensor input, int axis) { return sort(input, axis, false); }
    /**
     * Constructs the sorted values. Output shape equals input; argsort returns INT64 indices while sort preserves input dtype. The overload without descending uses ascending order.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSort"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axis selected axis; negative values count from the end
     * @param descending whether ordering is descending; omitted means ascending
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor sort(Tensor input, int axis, boolean descending) {
        Objects.requireNonNull(input, "input");
        var format = input.descriptor().encodedDataType().orElse(null);
        if (format != null) {
            var keys = orderedKey(input, false, true);
            return format.unsigned() ? EncodedOps.unsignedOrderValue(keys.sort(axis, descending), format)
                    : input.gatherElements(keys.argsort(axis, descending), axis);
        }
        return new TensorProducer(new ReductionOperation.Sort(
                explicitAxis(input, axis), descending), List.of(input)).output(0);
    }
    /**
     * Constructs the sorting permutation indices. Output shape equals input; argsort returns INT64 indices while sort preserves input dtype. The overload without descending uses ascending order.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opArgsort"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axis selected axis; negative values count from the end
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor argsort(Tensor input, int axis) { return argsort(input, axis, false); }
    /**
     * Constructs the sorting permutation indices. Output shape equals input; argsort returns INT64 indices while sort preserves input dtype. The overload without descending uses ascending order.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opArgsort"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axis selected axis; negative values count from the end
     * @param descending whether ordering is descending; omitted means ascending
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor argsort(Tensor input, int axis, boolean descending) {
        Objects.requireNonNull(input, "input");
        if (input.descriptor().encodedDataType().isPresent()) input = orderedKey(input, false, true);
        return new TensorProducer(new ReductionOperation.Argsort(
                explicitAxis(input, axis), descending), List.of(input)).output(0);
    }
    /**
     * Constructs the selected extreme values and their original indices. The selected axis becomes k; values retain input dtype and indices are INT64. The short overload selects largest values in sorted order.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opTopK"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param k number of selected elements, from zero through the selected extent
     * @param axis selected axis; negative values count from the end
     * @return selected values and matching INT64 source indices
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static TopKResult topK(Tensor input, long k, int axis) {
        return topK(input, k, axis, true, true);
    }
    /**
     * Constructs the selected extreme values and their original indices. The selected axis becomes k; values retain input dtype and indices are INT64. The short overload selects largest values in sorted order.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opTopK"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param k number of selected elements, from zero through the selected extent
     * @param axis selected axis; negative values count from the end
     * @param largest whether to choose largest rather than smallest values
     * @param sorted whether to return selected values in sorted order
     * @return selected values and matching INT64 source indices
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static TopKResult topK(Tensor input, long k, int axis, boolean largest, boolean sorted) {
        Objects.requireNonNull(input, "input");
        if (!input.descriptor().shape().isRanked()) {
            var count = Tensor.full(Shape.of(1), ScalarValue.int64(k));
            return RuntimeShapeOps.selectAlongRuntimeRank(input, count, axis, Shape.unranked(),
                    view -> topK(view, k, 1, largest, sorted));
        }
        var keys = input.descriptor().encodedDataType().isEmpty() ? input : orderedKey(input, false, true);
        TensorProducer producer = new TensorProducer(new ReductionOperation.TopK(
                explicitAxis(keys, axis), k, largest, sorted), List.of(keys));
        return selectedValues(input, keys, producer, axis);
    }

    static TopKResult selectedValues(Tensor input, Tensor keys, TensorProducer selection, int axis) {
        var values = selection.output(0);
        var indices = selection.output(1);
        if (keys != input) {
            var format = input.descriptor().encodedDataType().orElseThrow();
            values = format.unsigned() ? EncodedOps.unsignedOrderValue(values, format)
                    : input.gatherElements(indices, axis);
        }
        return new TopKResult(values, indices);
    }
}
