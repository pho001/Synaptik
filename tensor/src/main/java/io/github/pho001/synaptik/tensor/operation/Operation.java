package io.github.pho001.synaptik.tensor.operation;

import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.GridSampleOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.HashSet;
import java.util.List;
import java.util.Objects;
import java.util.Optional;

/**
 * Immutable descriptions of the supported symbolic operations.
 * Parameters are part of each operation's type and value; occurrence identity belongs to
 * {@link TensorProducer}. Descriptor rules are defined by {@link OperationInference}.
 *
 * <p>Arithmetic uses same-category promotion and the declared result dtype. Integral addition,
 * subtraction and multiplication are modulo that dtype's width. Floating execution algorithms,
 * working precision and private rounding order are backend-selected, not inherited from a
 * prescribed low-to-FLOAT32 emulation. Public dtype/shape boundaries and operation-specific
 * mathematical/special-value meanings remain. FLOAT64 is not implicitly reduced and does not
 * permit DAZ/FTZ. Floating NaN payload, sign and signaling bits are not numerical contracts.</p>
 * <p>Operation values are immutable semantic descriptors, not graph nodes. Constructing an equal record twice does not make its producer occurrences interchangeable. Use {@link OperationInference#infer} to validate descriptors before creating graph identity. Known shape constraints are checked symbolically; value-dependent bounds and backend availability are separate concerns.</p>
 * <p>Semantic example (construction does not execute the described values):</p>
 * <pre>{@code
 * var op = new Operation.Sum(java.util.List.of(1), true);
 * // Applied to FLOAT32 [[1,2,3],[4,5,6]] (shape [2,3]):
 * // FLOAT32 [[6],[15]], shape [2,1]; no sum executes at construction.
 * }</pre>
 */
public sealed interface Operation permits
        Operation.Add, Operation.Sub, Operation.Mul, Operation.Div,
        Operation.Neg, Operation.Reciprocal, Operation.Exp, Operation.Log, Operation.Sqrt,
        Operation.Sum, Operation.SumWithAxes, Operation.ReduceWithAxes, Operation.CumulativeWithAxis,
        Operation.Reshape, Operation.ReshapeFromShape,
        Operation.Expand, Operation.ExpandFromShape, Operation.FullFromShape, Operation.SliceFromBounds,
        Operation.SliceByDescriptor, Operation.TopKFromK, Operation.IotaFromSize, Operation.SumToShape,
        Operation.PadFromSizes, Operation.ShapeTransformFrom, Operation.RuntimeGridSample, Operation.RuntimeGridSampleVjp,
        Operation.ExpandDims, Operation.Squeeze, Operation.Cast, Operation.Full,
        ElementwiseOperation, ReductionOperation, IndexOperation, LinearOperation,
        SpatialOperation, NeuralOperation, StructuredOperation {
    /** Elementwise addition with same-category numeric promotion and right-aligned broadcasting.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAdd"}
     */
    record Add() implements Operation {
    }

    /** Ordered left-minus-right subtraction with numeric promotion and right-aligned broadcasting.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSub"}
     */
    record Sub() implements Operation {
    }

    /** Elementwise multiplication with same-category numeric promotion and right-aligned broadcasting.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMul"}
     */
    record Mul() implements Operation {
    }

    /**
     * Ordered floating left-divided-by-right arithmetic with promotion and broadcasting.
     * Zero divisors are not rejected during symbolic construction. Working results follow
     * floating division's special-value rules before any declared low-format narrowing.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opDiv"}
     *
     */
    record Div() implements Operation {
    }

    /**
     * Numeric negation, retaining the input type and exact shape; Boolean inputs are rejected.
     * Floating negation uses native backend arithmetic: finite values change sign, signed zeros
     * and infinities follow negation, and NaN remains NaN without a payload/signaling-bit promise.
     * Integral negation is modulo the declared width: INT32 and INT64 minima negate to themselves
     * without trapping, saturation or implicit promotion.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opNeg"}
     *
     */
    record Neg() implements Operation {
    }

    /**
     * A first-class floating reciprocal using a named 1/x division site.
     * Signed zero produces same-signed infinity and signed infinity produces same-signed zero
     * at the working type; NaN remains NaN. Arithmetic-site permissions and final low narrowing
     * follow the floating arithmetic contract. Construction does not inspect element values.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opReciprocal"}
     *
     */
    record Reciprocal() implements Operation {
    }

    /**
     * Natural floating exponential, retaining the input type and exact shape.
     * The mathematical reference maps negative infinity to positive zero, positive infinity
     * to positive infinity and NaN to NaN, before any declared format narrowing. Finite
     * overflow and underflow follow the result type. Finite accuracy is qualified per backend
     * route, not by a public error envelope; this description selects no implementation.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opExp"}
     *
     */
    record Exp() implements Operation {
    }

    /**
     * Natural floating logarithm, retaining the input type and exact shape.
     * Either signed zero maps to negative infinity; negative finite values and negative infinity
     * map to NaN. Positive infinity remains positive infinity, and NaN remains NaN, before any
     * declared format narrowing. Finite accuracy is qualified per backend route. Construction
     * does not inspect values, reject numerical domains or decompose the function.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLog"}
     *
     */
    record Log() implements Operation {
    }

    /**
     * Principal floating square root, retaining the input type and exact shape.
     * The mathematical reference preserves signed zero and positive infinity; negative finite
     * values and negative infinity map to NaN, and NaN remains NaN. Finite accuracy is qualified
     * per backend route. The function grants no arithmetic-site DAZ/FTZ permission for its
     * represented input or stored output and selects no execution algorithm.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSqrt"}
     *
     */
    record Sqrt() implements Operation {
    }

    /**
     * Numeric sum over explicit normalized axes; an empty list is an identity reduction.
     *
     * <p>Axes select contributors, not a sequential fold or physical traversal. Integral addition
     * is modular. Floating reduction order and working precision are backend-selected; low
     * result types do not imply a FLOAT32 accumulator. Required contributors and public
     * dtype/shape boundaries remain. NaN propagates and exceptional intermediate arithmetic
     * follows the selected algorithm. Empty domains produce positive zero; empty-axis and
     * single-contributor identities remain exact. This record selects no reduction algorithm.</p>
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSum"}
     *
     * @param axes non-null unique non-negative axes in caller order, defensively snapshotted
     * @param keepDimensions whether reduced axes remain as singleton dimensions
     */
    record Sum(List<Integer> axes, boolean keepDimensions) implements Operation {
        /**
         * Stores canonical axes; input-rank bounds are checked by descriptor inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSum"}
         *
         * @param axes non-null normalized axes without nulls or duplicates
         * @param keepDimensions whether to retain selected axes as ones
         * @throws NullPointerException if the axes list or an axis is null
         * @throws IllegalArgumentException if an axis is negative or repeated
         */
        public Sum {
            axes = List.copyOf(axes);
            var seen = new HashSet<Integer>();
            for (int axis : axes) {
                if (axis < 0 || !seen.add(axis)) {
                    throw new IllegalArgumentException("Sum requires unique normalized axes: " + axes);
                }
            }
        }
    }

    /**
     * Sums over an INT64 vector supplied by a graph input. Concrete specialization
     * reads the vector before executing the graph and checks the declared output shape.
     * @param outputShape symbolic shape of the reduction result
     * @param keepDimensions whether reduced dimensions remain as singleton axes
     * @param noopWithEmptyAxes whether an empty vector selects no axes
     */
    record SumWithAxes(Shape outputShape, boolean keepDimensions, boolean noopWithEmptyAxes) implements Operation {
        /**
         * Creates a shape-dependent inference reduction.
         * @param outputShape non-null shape after the selected reduction
         * @param keepDimensions whether to keep singleton axes
         * @param noopWithEmptyAxes whether an empty vector leaves the input unchanged
         */
        public SumWithAxes { Objects.requireNonNull(outputShape, "outputShape"); }
    }

    /** Dtype-preserving formulas selected by {@link ReduceWithAxes} or {@link ReductionOperation.Reduce}. */
    enum ReduceKind {
        SUM, MEAN, MIN, MAX, PROD, L1, L2, LOG_SUM, LOG_SUM_EXP, SUM_SQUARE
    }

    /**
     * Reduces over the axes in a rank-one INT64 operand, resolved before execution.
     * @param outputShape logical result shape, unranked when the number of axes is not known
     * @param kind reduction formula
     * @param keepDimensions whether to keep reduced dimensions with extent one
     * @param noopWithEmptyAxes whether an empty axis list selects no axes instead of all axes
     */
    record ReduceWithAxes(Shape outputShape, ReduceKind kind, boolean keepDimensions,
                          boolean noopWithEmptyAxes) implements Operation {
        public ReduceWithAxes {
            Objects.requireNonNull(outputShape, "outputShape");
            Objects.requireNonNull(kind, "kind");
        }
    }

    /**
     * Runs a cumulative operation along the axis in a length-one INT64 vector operand.
     * @param product whether to accumulate products rather than sums
     * @param exclusive whether to omit the current element
     * @param reverse whether to accumulate from the end of the selected axis
     */
    record CumulativeWithAxis(boolean product, boolean exclusive, boolean reverse) implements Operation {}

    /**
     * Reshapes a tensor using an INT64 shape vector evaluated before specialization.
     * @param outputShape logical output shape, unranked when the vector length is not known
     * @param allowZero whether a zero in the vector denotes a literal zero extent
     */
    record ReshapeFromShape(Shape outputShape, boolean allowZero) implements Operation {
        /**
         * Creates a reshape whose target values are supplied by the graph.
         * @param outputShape non-null symbolic output shape
         * @param allowZero whether zero is a literal extent
         */
        public ReshapeFromShape { Objects.requireNonNull(outputShape, "outputShape"); }
    }

    /**
     * Broadcasts a tensor against an INT64 shape vector evaluated before specialization.
     * @param outputShape logical output shape, unranked when the broadcast rank is not known
     */
    record ExpandFromShape(Shape outputShape) implements Operation {
        /**
         * Creates a broadcast whose requested shape is supplied by the graph.
         * @param outputShape non-null symbolic output shape
         */
        public ExpandFromShape { Objects.requireNonNull(outputShape, "outputShape"); }
    }

    /**
     * Fills the extents supplied by an INT64 shape vector evaluated before specialization.
     * @param outputShape logical output shape, unranked when the vector length is not known
     * @param value scalar stored in each output element
     */
    record FullFromShape(Shape outputShape, ScalarValue value) implements Operation {
        /**
         * Creates a fill whose extents are supplied by the graph.
         * @param outputShape non-null symbolic output shape
         * @param value non-null fill value
         */
        public FullFromShape {
            Objects.requireNonNull(outputShape, "outputShape");
            Objects.requireNonNull(value, "value");
        }
    }

    /**
     * Generates an INT64 vector {@code [0, size)} from a nonnegative size stored in an INT64[1] operand.
     * The runtime resolves the size before lowering the ordinary {@link IndexOperation.Iota}.
     * @param outputShape rank-one shape with the extent supplied by the operand
     */
    record IotaFromSize(Shape outputShape) implements Operation {
        public IotaFromSize { Objects.requireNonNull(outputShape, "outputShape"); }
    }

    /** Applies signed pads read before specialization. CONSTANT retains a scalar fill before the pads operand. */
    record PadFromSizes(Shape outputShape, IndexOperation.PadMode mode, boolean hasAxes) implements Operation {
        public PadFromSizes {
            Objects.requireNonNull(outputShape, "outputShape");
            Objects.requireNonNull(mode, "mode");
        }
    }

    /** Shape transforms taking an INT64 vector, or removing every singleton from the data descriptor. */
    enum ShapeTransform { TILE, SQUEEZE, UNSQUEEZE, SQUEEZE_ALL }

    /** Transforms a tensor using shape information resolved before specialization; the output may be unranked. */
    record ShapeTransformFrom(Shape outputShape, ShapeTransform kind) implements Operation {
        public ShapeTransformFrom {
            Objects.requireNonNull(outputShape, "outputShape");
            Objects.requireNonNull(kind, "kind");
        }
    }

    /**
     * Grid sampling whose ranked tensor program is constructed after the actual operand shapes are known.
     * @param mode interpolation mode
     * @param padding handling of coordinates outside the source domain
     * @param alignCorners whether normalized endpoints address the centers of the corner elements
     */
    record RuntimeGridSample(GridSampleOps.Mode mode, GridSampleOps.Padding padding, boolean alignCorners)
            implements Operation {
        public RuntimeGridSample {
            Objects.requireNonNull(mode, "mode");
            Objects.requireNonNull(padding, "padding");
        }
    }

    /**
     * Joint image and coordinate pullback of a runtime-rank sample. Inputs are the image,
     * coordinates, and a cotangent shaped exactly like the sample; outputs match the two primals.
     * @param sampling primal interpolation and boundary policy
     */
    record RuntimeGridSampleVjp(RuntimeGridSample sampling) implements Operation {
        public RuntimeGridSampleVjp {
            Objects.requireNonNull(sampling, "sampling");
        }
    }

    /**
     * Slices data using INT64 vectors evaluated before specialization. Operands are data, starts, ends,
     * then the axes and steps vectors when present. Omitted axes start at zero and omitted steps are one.
     * @param outputShape output rank and symbolic extents
     * @param hasAxes whether an axes vector is supplied
     * @param hasSteps whether a steps vector is supplied
     */
    record SliceFromBounds(Shape outputShape, boolean hasAxes, boolean hasSteps) implements Operation {
        /**
         * Creates a slice whose bounds are supplied by the graph.
         * @param outputShape non-null symbolic output shape
         * @param hasAxes whether an axes vector is supplied
         * @param hasSteps whether a steps vector is supplied
         */
        public SliceFromBounds { Objects.requireNonNull(outputShape, "outputShape"); }
    }

    /**
     * Selects values and indices using a positive runtime K carried by an INT64[1] input.
     * The graph resolves K before lowering to the fixed-capacity {@link ReductionOperation.TopK}.
     * @param outputShape shared symbolic shape of values and indices
     * @param axis normalized selection axis
     * @param largest select the largest rather than the smallest values
     * @param sorted return sorted selections
     */
    record TopKFromK(Shape outputShape, int axis, boolean largest, boolean sorted) implements Operation {
        public TopKFromK { Objects.requireNonNull(outputShape, "outputShape"); }
    }

    /**
     * Clips and slices the source using bounds derived from descriptors before lowering.
     * If either bound is symbolic, the original INT64 starts and ends vectors follow the
     * source operand to retain their graph dependencies; specialization uses only their
     * descriptor representation.
     * @param outputShape output shape, including deferred lengths on selected axes
     * @param axes distinct selected axes in parameter order
     */
    record SliceByDescriptor(Shape outputShape, List<SliceAxis> axes) implements Operation {
        public SliceByDescriptor {
            Objects.requireNonNull(outputShape, "outputShape");
            axes = List.copyOf(axes);
            boolean[] seen = new boolean[outputShape.rank()];
            for (var selection : axes) {
                int axis = selection.axis();
                if (axis >= seen.length || seen[axis])
                    throw new IllegalArgumentException("Invalid or duplicate descriptor slice axis: " + axis);
                seen[axis] = true;
            }
        }

        /** Whether the source is followed by the original starts and ends vectors. */
        public boolean hasBoundOperands() {
            return axes.stream().anyMatch(axis -> axis.start().extent().isPresent() || axis.end().extent().isPresent());
        }
    }

    /**
     * A descriptor slice's raw bounds and signed step on one normalized axis.
     * @param axis nonnegative axis index
     * @param step nonzero coordinate increment
     * @param start inclusive raw start bound
     * @param end exclusive raw end bound
     */
    record SliceAxis(int axis, long step, SliceBound start, SliceBound end) {
        public SliceAxis {
            if (axis < 0 || step == 0) throw new IllegalArgumentException("Invalid descriptor slice axis or step");
            Objects.requireNonNull(start, "start");
            Objects.requireNonNull(end, "end");
        }
    }

    /**
     * A signed raw slice bound expressed as an optional extent plus an offset.
     * @param offset signed constant, also representing the entire bound when extent is absent
     * @param extent optional descriptor-derived term
     */
    record SliceBound(long offset, Optional<Dimension> extent) {
        public SliceBound { Objects.requireNonNull(extent, "extent"); }
    }

    /**
     * Logical reshape; count equality may remain deferred for symbolic shapes.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opReshape"}
     *
     * @param targetShape non-null output shape without numeric inference sentinels
     */
    record Reshape(Shape targetShape) implements Operation {
        /**
         * Retains the target; descriptor inference checks known element counts.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opReshape"}
         *
         * @param targetShape non-null logical target
         * @throws NullPointerException if targetShape is null
         */
        public Reshape {
            Objects.requireNonNull(targetShape, "targetShape");
        }
    }

    /**
     * Directional right-aligned expansion, without a physical stride or copy decision.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opExpand"}
     *
     * @param targetShape non-null output shape
     */
    record Expand(Shape targetShape) implements Operation {
        /**
         * Retains the target; descriptor inference checks directional compatibility.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opExpand"}
         *
         * @param targetShape non-null logical target
         * @throws NullPointerException if targetShape is null
         */
        public Expand {
            Objects.requireNonNull(targetShape, "targetShape");
        }
    }

    /**
     * Numeric sum reversing a directional broadcast to the requested target.
     * Leading input axes are reduced. Aligned axes are reduced and retained when the bound target
     * extent is one, or preserved when it equals the bound input extent. Other bound pairs must
     * fail before execution, even when descriptor inference could not resolve them. Numeric
     * working precision, reduction order and empty identities follow {@link Sum}.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSumToShape"}
     *
     * @param targetShape non-null output shape
     */
    record SumToShape(Shape targetShape) implements Operation {
        /**
         * Retains the target; descriptor inference checks known aligned sizes.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSumToShape"}
         *
         * @param targetShape non-null logical target
         * @throws NullPointerException if targetShape is null
         */
        public SumToShape {
            Objects.requireNonNull(targetShape, "targetShape");
        }
    }

    /**
     * Insertion of one singleton axis without calculating a total element count.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opExpandDims"}
     *
     * @param axis non-negative normalized insertion position
     */
    record ExpandDims(int axis) implements Operation {
        /**
         * Stores a normalized insertion position.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opExpandDims"}
         *
         * @param axis normalized insertion position; bounds depend on the input rank
         * @throws IllegalArgumentException if axis is negative
         */
        public ExpandDims {
            if (axis < 0) {
                throw new IllegalArgumentException("axis must be non-negative: " + axis);
            }
        }
    }

    /**
     * Removal of one statically known singleton axis.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSqueeze"}
     *
     * @param axis non-negative normalized input axis
     */
    record Squeeze(int axis) implements Operation {
        /**
         * Stores a normalized axis to remove.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSqueeze"}
         *
         * @param axis normalized input axis; bounds depend on the input rank
         * @throws IllegalArgumentException if axis is negative
         */
        public Squeeze {
            if (axis < 0) {
                throw new IllegalArgumentException("axis must be non-negative: " + axis);
            }
        }
    }

    /**
     * An explicit elementwise conversion preserving the input shape.
     * Floating results use the backend's native numerical conversion. Inexact rounding,
     * overflow/underflow (including flushing source or result subnormals) and NaN encodings
     * follow the backend. NaN sign, payload and quiet/signaling bits are not an execution contract.
     * Floating-to-integral conversion truncates and saturates, mapping NaN to zero; integral
     * narrowing retains low bits. Numeric-to-Boolean conversion is false only for numeric zero.
     * These value rules do not relax raw scalar storage, constants or checkpoint byte preservation.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opCast"}
     *
     * @param targetDataType non-null result type; every source/target pair is supported symbolically
     */
    record Cast(DataType targetDataType) implements Operation {
        /**
         * Validates the target without converting a value or eliminating same-type casts.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opCast"}
         *
         * @param targetDataType non-null logical result type
         * @throws NullPointerException if the target type is null
         */
        public Cast {
            Objects.requireNonNull(targetDataType, "targetDataType");
        }
    }

    /**
     * A constant tensor filled with one exact typed scalar and no value dependencies.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opFull"}
     *
     * @param shape non-null logical result shape, including scalar and empty shapes
     * @param value non-null exact value that also determines the result's data type
     */
    record Full(Shape shape, ScalarValue value) implements Operation {
        /**
         * Retains immutable parameters without allocating or evaluating tensor elements.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opFull"}
         *
         * @param shape non-null logical result shape
         * @param value non-null exact typed scalar
         * @throws NullPointerException if either parameter is null
         */
        public Full {
            Objects.requireNonNull(shape, "shape");
            Objects.requireNonNull(value, "value");
        }
    }
}
