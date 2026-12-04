package io.github.pho001.synaptik.tensor.operation;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.Objects;

/** Logical movement and indexed composition, without storage or layout promises.
 * <p>Inputs are logical tensor values, not mutable destinations. Gather and scatter index tensors must use INT32 or INT64; descriptor inference cannot inspect runtime index bounds or detect duplicate target coordinates. Slice metadata uses explicit lengths, unlike the exclusive-end convenience normalizer {@link IndexInference#slice}.</p>
 * <p>Semantic example (construction does not execute the described values):</p>
 * <pre>{@code
 * var reverse = new SliceSpec(java.util.List.of(4L), java.util.List.of(3L),
 *         java.util.List.of(0), java.util.List.of(-2L));
 * var read = new IndexOperation.Slice(reverse);
 * // FLOAT32 [10,20,30,40,50], shape [5], selects [50,30,10], shape [3].
 * }</pre>
 */
public sealed interface IndexOperation extends Operation {
    /** Rounding direction for exponent-only FLOAT8E8M0 conversion. */
    enum CastRounding { UP, DOWN, NEAREST }

    /** Explicit conversion between ordinary numeric values and encoded logical formats. */
    record EncodedCast(EncodedDataType source, EncodedDataType target, DataType ordinaryTarget,
                       boolean saturate, CastRounding rounding) implements IndexOperation {
        public EncodedCast {
            if (source == null && target == null || (target == null) != (ordinaryTarget != null))
                throw new IllegalArgumentException("EncodedCast requires an encoded endpoint and exactly one target");
            Objects.requireNonNull(rounding, "rounding");
        }
    }

    /**
     * Reinterprets equal-width logical element codes without numeric conversion.
     * @param source input element type, with a scalar placeholder shape
     * @param target result element type, with a scalar placeholder shape
     */
    record LogicalBitCast(TensorDescriptor source, TensorDescriptor target) implements IndexOperation {
        public LogicalBitCast {
            Objects.requireNonNull(source, "source");
            Objects.requireNonNull(target, "target");
            if (!source.shape().equals(Shape.scalar()) || !target.shape().equals(Shape.scalar())
                    || source.logicalBitWidth() != target.logicalBitWidth()
                    || !source.hasLogicalFormat() && !target.hasLogicalFormat())
                throw new IllegalArgumentException("LogicalBitCast requires equal-width scalar element descriptors and a logical format");
        }
    }

    /** Operations with unsigned integer arithmetic, comparison and shift semantics. */
    enum UnsignedKind {
        ADD, SUB, MUL, DIV, MOD, MIN, MAX, AND, OR, XOR, SHIFT_LEFT, SHIFT_RIGHT,
        EQUAL, LESS, LESS_EQUAL, GREATER, GREATER_EQUAL;

        boolean comparison() {
            return switch (this) {
                case EQUAL, LESS, LESS_EQUAL, GREATER, GREATER_EQUAL -> true;
                default -> false;
            };
        }
    }

    /** Broadcasts and operates on two values of the specified unsigned logical format. */
    record UnsignedBinary(EncodedDataType format, UnsignedKind kind) implements IndexOperation {
        public UnsignedBinary {
            if (!Objects.requireNonNull(format, "format").unsigned())
                throw new IllegalArgumentException("UnsignedBinary requires an unsigned integer format");
            Objects.requireNonNull(kind, "kind");
        }
    }

    /**
     * Converts to a narrow format by truncating fractional values, retaining the low bits and
     * extending according to the format's signedness. Floating values outside the format's
     * range after truncation have unspecified results.
     * @param format logical result format stored in canonical INT32 lanes
     */
    record NarrowIntegerCast(NarrowInteger format) implements IndexOperation {
        /** @param format non-null logical result format */
        public NarrowIntegerCast { Objects.requireNonNull(format, "format"); }
    }

    /**
     * Returns the selected input extents as a rank-one INT64 tensor, using only its descriptor.
     * For unranked input only, signed bounds are relative to the runtime rank when negative,
     * clamped to that rank's axis boundaries, and yield an empty vector when end precedes start.
     * <pre>{@code
     * var input = Tensor.input(DataType.FLOAT32, Shape.of(4, 96, 57));
     * var shape = new TensorProducer(new IndexOperation.ShapeOf(0, 2), List.of(input)).output(0);
     * // The value has shape [2] and contains [4, 96].
     * }</pre>
     * @param start first axis, inclusive
     * @param end last axis, exclusive
     */
    record ShapeOf(int start, int end) implements IndexOperation {}

    /**
     * A rank-one integral progression from two scalar bounds, whose output length is proven by their descriptors.
     * The scalar start and limit operands must agree with the bound expressions used to derive the length.
     * @param shape rank-one result shape
     * @param step nonzero increment
     */
    record DescriptorRange(Shape shape, long step) implements IndexOperation {
        /**
         * Validates the descriptor metadata. Bound dtype and rank are checked during inference.
         * @param shape rank-one result shape
         * @param step nonzero increment
         */
        public DescriptorRange {
            if (Objects.requireNonNull(shape, "shape").rank() != 1 || step == 0)
                throw new IllegalArgumentException("Range requires rank one and a nonzero step");
        }
    }

    /**
     * Broadcasts data against declared extents, checking the INT64 shape vector at execution.
     * @param requested shape expected in the second operand
     */
    record ExpandChecked(Shape requested) implements IndexOperation {
        /**
         * Creates an expansion with a shape to verify at execution.
         * @param requested expected logical shape of the broadcast request
         */
        public ExpandChecked { Objects.requireNonNull(requested, "requested"); }
    }

    /**
     * Reshapes to an inferred target, whose non-inferred extents must have a nonzero product.
     * @param targetShape fully described output shape after symbolic inference
     * @param inferredAxis axis originally specified by inference rather than by a requested extent
     */
    record ReshapeChecked(Shape targetShape, int inferredAxis) implements IndexOperation {
        /**
         * Creates a reshape with an inferred axis and a nonzero divisor requirement.
         * @param targetShape non-null output shape
         * @param inferredAxis axis inside the target rank
         */
        public ReshapeChecked {
            Objects.requireNonNull(targetShape, "targetShape");
            Objects.checkIndex(inferredAxis, targetShape.rank());
        }
    }

    /** Lazy axis coordinates, repeated over every other dimension.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opIota"}
     *
     * @param shape non-null logical result shape, independent of storage allocation
     * @param axis logical axis selected by the operation; rank-dependent validity is checked during inference
     * @param dataType non-null result element dtype, subject to the operation-specific category restriction
     */
    record Iota(Shape shape, int axis, DataType dataType) implements IndexOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opIota"}
         *
         * @param shape non-null logical result shape, independent of storage allocation
         * @param axis logical axis selected by the operation; rank-dependent validity is checked during inference
         * @param dataType non-null result element dtype, subject to the operation-specific category restriction
         * @throws NullPointerException if required metadata or a copied list element is null
         * @throws IllegalArgumentException if stored numeric metadata or its cardinalities violate the descriptor constraints
         */
        public Iota {
            Objects.requireNonNull(shape, "shape");
            Objects.requireNonNull(dataType, "dataType");
            if (dataType != DataType.INT32 && dataType != DataType.INT64)
                throw new IllegalArgumentException("iota data type must be INT32 or INT64: " + dataType);
            axis = shape.normalizeAxis(axis);
        }
    }
    /**
     * Reorders logical axes without a physical-layout promise; axes [1,0] change shape [2,3] into [3,2].
     * On unranked input only, the single value {@link Integer#MIN_VALUE} denotes reversal of all axes.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opPermute"}
     *
     * @param axes ordered axes selecting the logical domain; inference validates rank bounds and uniqueness
     */
    record Permute(List<Integer> axes) implements IndexOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opPermute"}
         *
         * @param axes ordered axes selecting the logical domain; inference validates rank bounds and uniqueness
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public Permute { axes = List.copyOf(axes); }
    }
    /**
     * Logical contiguous-materialization request with unchanged descriptor; physical realization belongs to execution planning.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opContiguous"}
     *
     */
    record Contiguous() implements IndexOperation {}
    /**
     * Reads a normalized strided region; unspecified axes retain their complete extent.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSlice"}
     *
     * @param slice non-null normalized coordinates, lengths and signed steps for the affected region
     */
    record Slice(SliceSpec slice) implements IndexOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSlice"}
         *
         * @param slice non-null normalized coordinates, lengths and signed steps for the affected region
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public Slice { Objects.requireNonNull(slice, "slice"); }
    }
    /**
     * Functional update with inputs [base, update], replacing the normalized strided region without mutating the base.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSliceUpdate"}
     *
     * @param slice non-null normalized coordinates, lengths and signed steps for the affected region
     */
    record SliceUpdate(SliceSpec slice) implements IndexOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSliceUpdate"}
         *
         * @param slice non-null normalized coordinates, lengths and signed steps for the affected region
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public SliceUpdate { Objects.requireNonNull(slice, "slice"); }
    }
    /**
     * Extracts targetShape from the input starting at the per-axis prefixShape offsets.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opCropToShape"}
     *
     * @param targetShape non-null logical shape of the extracted result
     * @param prefixShape non-null per-axis offsets preceding the extracted or updated region
     */
    record Crop(Shape targetShape, Shape prefixShape) implements IndexOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opCropToShape"}
         *
         * @param targetShape non-null logical shape of the extracted result
         * @param prefixShape non-null per-axis offsets preceding the extracted or updated region
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public Crop {
            Objects.requireNonNull(targetShape, "targetShape");
            Objects.requireNonNull(prefixShape, "prefixShape");
        }
    }
    /**
     * Functional [base, update] insertion beginning at the per-axis prefixShape offsets.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSliceUpdate"}
     *
     * @param prefixShape non-null per-axis offsets preceding the extracted or updated region
     */
    record PrefixUpdate(Shape prefixShape) implements IndexOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSliceUpdate"}
         *
         * @param prefixShape non-null per-axis offsets preceding the extracted or updated region
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public PrefixUpdate { Objects.requireNonNull(prefixShape, "prefixShape"); }
    }
    /**
     * Selects one index on an axis and removes that axis; negative indices require a statically known extent.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSelect"}
     *
     * @param axis logical axis selected by the operation; rank-dependent validity is checked during inference
     * @param index logical coordinate to select; a negative coordinate counts backward from a known extent
     */
    record Select(int axis, long index) implements IndexOperation {}
    /**
     * Gathers input slices with an INT32 or INT64 index tensor; its index shape replaces the selected axis.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opGather"}
     *
     * @param axis logical axis selected by the operation; rank-dependent validity is checked during inference
     */
    record Gather(int axis) implements IndexOperation {}
    /**
     * Gathers individual elements with an index tensor of matching rank whose nonselected extents
     * do not exceed the corresponding data extents. The output shape is the index shape.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opGatherElements"}
     *
     * @param axis logical axis selected by the operation; rank-dependent validity is checked during inference
     */
    record GatherElements(int axis) implements IndexOperation {}
    /**
     * Gathers coordinate tuples from the final index dimension, preserving the declared common batch prefix.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opGatherNd"}
     *
     * @param batchDimensions number of leading index and data axes treated as a shared batch prefix
     */
    record GatherNd(int batchDimensions) implements IndexOperation {}
    /**
     * Functional indexed addition with inputs [base, indices, updates]; repeated targets contribute repeatedly.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScatterAdd"}
     *
     * @param axis logical axis selected by the operation; rank-dependent validity is checked during inference
     */
    record ScatterAdd(int axis) implements IndexOperation {}
    /**
     * Functional elementwise indexed update with explicit collision reduction and the base descriptor as output.
     * Indices and updates have the same shape, with base rank and nonselected extents no larger than the base.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScatterElements"}
     *
     * @param axis logical axis selected by the operation; rank-dependent validity is checked during inference
     * @param reduction non-null collision policy; NONE replaces unique targets, while other policies combine the base once with every addressed update
     */
    record ScatterElements(int axis, ScatterReduction reduction) implements IndexOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScatterElements"}
         *
         * @param axis logical axis selected by the operation; rank-dependent validity is checked during inference
         * @param reduction non-null collision policy; NONE replaces unique targets, while other policies combine the base once with every addressed update
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public ScatterElements { Objects.requireNonNull(reduction, "reduction"); }
    }
    /**
     * Functional coordinate-tuple update preserving a common batch prefix and applying explicit collision reduction.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScatterNd"}
     *
     * @param batchDimensions number of leading index and data axes treated as a shared batch prefix
     * @param reduction non-null collision policy; NONE replaces unique targets, while other policies combine the base once with every addressed update
     */
    record ScatterNd(int batchDimensions, ScatterReduction reduction) implements IndexOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScatterNd"}
         *
         * @param batchDimensions number of leading index and data axes treated as a shared batch prefix
         * @param reduction non-null collision policy; NONE replaces unique targets, while other policies combine the base once with every addressed update
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public ScatterNd { Objects.requireNonNull(reduction, "reduction"); }
    }
    /**
     * Appends a depth-sized class dimension to INT32 or INT64 indices and produces BOOL one-hot values; for example, index [1] with depth 3 gives [[false,true,false]].
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opOneHot"}
     *
     * @param depth positive extent of the appended class dimension
     */
    record OneHot(long depth) implements IndexOperation {}
    /**
     * Joins equally ranked inputs along an existing axis; other extents and dtypes must agree.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opConcat"}
     *
     * @param axis logical axis selected by the operation; rank-dependent validity is checked during inference
     */
    record Concat(int axis) implements IndexOperation {}
    /**
     * Joins equal-shaped inputs along a newly inserted axis; two [3] inputs stacked at zero produce [2,3].
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opStack"}
     *
     * @param axis logical axis selected by the operation; rank-dependent validity is checked during inference
     */
    record Stack(int axis) implements IndexOperation {}
    /**
     * Adds constant-valued margins on every axis, retaining the input dtype.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opPad"}
     *
     * @param before non-null per-axis non-negative lower-side padding amounts, copied on construction
     * @param after non-null per-axis non-negative upper-side padding amounts, copied on construction
     * @param constantValue non-null exact scalar used at padded positions, matching the input dtype
     */
    record Pad(List<Long> before, List<Long> after, ScalarValue constantValue) implements IndexOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opPad"}
         *
         * @param before non-null per-axis non-negative lower-side padding amounts, copied on construction
         * @param after non-null per-axis non-negative upper-side padding amounts, copied on construction
         * @param constantValue non-null exact scalar used at padded positions, matching the input dtype
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public Pad {
            before = List.copyOf(before);
            after = List.copyOf(after);
            Objects.requireNonNull(constantValue, "constantValue");
        }
    }

    /** Boundary extension after cropping negative widths. CONSTANT takes a scalar second operand. */
    record BoundaryPad(List<Long> before, List<Long> after, PadMode mode) implements IndexOperation {
        public BoundaryPad {
            before = List.copyOf(before);
            after = List.copyOf(after);
            Objects.requireNonNull(mode, "mode");
        }
    }

    /** How to choose values outside the cropped tensor. */
    enum PadMode { CONSTANT, EDGE, REFLECT, WRAP }

    /** Reverses each batch row's time prefix; lengths are the second operand. */
    record ReverseSequence(int batchAxis, int timeAxis) implements IndexOperation {}

    /** Checks the last extent of an integer tuple tensor before specialization. */
    record TupleWidth(long width) implements IndexOperation {}

    /**
     * Repeats input blocks independently per axis; repeats [2,3] map shape [4,5] to [8,15].
     * Inference requires one nonnegative count per input axis. A zero count gives an empty axis.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opTile"}
     *
     * @param repeats non-null per-axis nonnegative block repetition counts, copied on construction
     */
    record Tile(List<Long> repeats) implements IndexOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opTile"}
         *
         * @param repeats non-null per-axis nonnegative block repetition counts, copied on construction
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public Tile { repeats = List.copyOf(repeats); }
    }
}
