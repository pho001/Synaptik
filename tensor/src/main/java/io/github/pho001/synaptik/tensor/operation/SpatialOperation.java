package io.github.pho001.synaptik.tensor.operation;

import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.Objects;

/** Typed spatial operations; all tensor-aware checks belong to SpatialInference.
 * <p>Spatial tensors use channel-first order: [batch,channels,height,width] or [batch,channels,depth,height,width]. Window extraction and overlap-add folding are linear companions, not inverse rearrangements when windows overlap. Explicit gradient descriptors retain forward shapes because strides can make inverse shape inference ambiguous. {@link SpatialInference} checks tensor-aware constraints.</p>
 * <p>Semantic example (construction does not execute the described values):</p>
 * <pre>{@code
 * var geometry = new Conv2dAttrs(1, 1, 0, 0, 1, 1, 1);
 * var convolution = new SpatialOperation.Conv2d(geometry, false);
 * // FLOAT32 input [1,2,5,5], kernel [4,2,3,3] yields FLOAT32 [1,4,3,3].
 * }</pre>
 */
public sealed interface SpatialOperation extends Operation {
    /** Padding policy for descriptor-derived pooling. */
    enum PoolPadding {
        /** Use the explicit leading and trailing padding of each axis. */
        EXPLICIT,
        /** No padding; only complete windows. */
        VALID,
        /** Pad to the ceiling of extent divided by stride, placing any odd element at the end. */
        SAME_UPPER,
        /** Pad to the ceiling of extent divided by stride, placing any odd element at the beginning. */
        SAME_LOWER
    }

    /** Window reduction and divisor policy for descriptor-derived pooling. */
    enum PoolReduction {
        /** Window maximum, with negative infinity as the padding value. */
        MAX,
        /** Average of real input elements only. */
        AVERAGE_EXCLUDE_PADDING,
        /** Average including declared padding, but not the implicit extension for a partial ceiling window. */
        AVERAGE_INCLUDE_PADDING,
        /** Sum of absolute values, with zero as the padding identity. */
        L1
    }

    /**
     * One channel-first pooling axis.
     * @param kernel positive sample count
     * @param stride positive distance between consecutive windows
     * @param dilation positive distance between samples in each window
     * @param before nonnegative leading pad
     * @param after nonnegative trailing pad
     */
    record PoolAxis(long kernel, long stride, long dilation, long before, long after) {
        /**
         * Validates axis geometry and the signed-long range of its dilated span.
         * @param kernel positive sample count
         * @param stride positive window stride
         * @param dilation positive sample dilation
         * @param before nonnegative leading pad
         * @param after nonnegative trailing pad
         */
        public PoolAxis {
            if (kernel <= 0 || stride <= 0 || dilation <= 0 || before < 0 || after < 0)
                throw new IllegalArgumentException("Invalid pooling axis geometry");
            Math.incrementExact(Math.multiplyExact(kernel - 1, dilation));
        }

        /** @return distance from first to last sample, including both endpoints */
        public long effectiveKernel() {
            return (kernel - 1) * dilation + 1;
        }
    }

    /**
     * Descriptor-derived pooling of a channel-first tensor with one or more spatial axes.
     * Explicit ceiling mode admits partial trailing windows,
     * but excludes windows that start in right padding. Padding is resolved per concrete input.
     * @param axes ordered spatial window geometry
     * @param padding non-null padding policy
     * @param ceilMode whether explicit padding admits partial trailing windows
     * @param reduction non-null window reduction and divisor policy
     */
    record DescriptorPool(List<PoolAxis> axes, PoolPadding padding, boolean ceilMode,
                          PoolReduction reduction) implements SpatialOperation {
        /**
         * Copies and validates the geometry.
         * @param axes ordered spatial axes
         * @param padding padding policy
         * @param ceilMode whether explicit padding admits partial windows
         * @param reduction reduction and divisor policy
         */
        public DescriptorPool {
            axes = List.copyOf(axes);
            Objects.requireNonNull(padding, "padding");
            Objects.requireNonNull(reduction, "reduction");
            if (axes.isEmpty() || padding != PoolPadding.EXPLICIT
                    && (ceilMode || axes.stream().anyMatch(axis -> axis.before() != 0 || axis.after() != 0)))
                throw new IllegalArgumentException("Invalid descriptor pooling geometry");
        }
    }

    /**
     * Window maximum and flattened index of the first winning input position.
     * @param window descriptor pooling geometry, with maximum reduction
     * @param columnMajor whether to flatten the spatial suffix in column-major order
     */
    record IndexedMaxPool(DescriptorPool window, boolean columnMajor) implements SpatialOperation {
        /** Validates the window reduction and retains its geometry. */
        public IndexedMaxPool {
            if (window.reduction() != PoolReduction.MAX) throw new IllegalArgumentException("Expected maximum pooling geometry");
        }
    }

    /**
     * Indexed unpooling. When explicit, the third operand supplies the output descriptor,
     * and values are cropped or zero-extended from the origin of the inferred index space.
     * @param axes spatial window geometry (without dilation)
     * @param explicitShape whether the caller supplies a target descriptor
     */
    record MaxUnpool(List<PoolAxis> axes, boolean explicitShape) implements SpatialOperation {
        /** Validates and copies the unpool geometry. */
        public MaxUnpool {
            axes = List.copyOf(axes);
            if (axes.isEmpty() || axes.stream().anyMatch(axis -> axis.dilation() != 1))
                throw new IllegalArgumentException("Invalid unpool window geometry");
        }
    }

    /**
     * Channel-first two- or three-dimensional convolution with descriptor-derived SAME padding.
     * Each output extent is the corresponding input extent divided by the stride, rounded up.
     * Padding is recalculated for each concrete input shape.
     * @param strides positive stride for each spatial axis
     * @param dilations positive kernel dilation for each spatial axis
     * @param groups positive channel group count
     * @param lower whether to place the extra padding element at the start rather than the end
     * @param bias whether the inputs include an output-channel bias vector
     */
    record SameConvolution(List<Long> strides, List<Long> dilations, long groups,
                           boolean lower, boolean bias) implements SpatialOperation {
        /**
         * Copies and validates the axis geometry.
         * @param strides positive strides
         * @param dilations positive dilations
         * @param groups positive group count
         * @param lower whether odd padding goes to the start
         * @param bias whether a bias input is present
         */
        public SameConvolution {
            strides = List.copyOf(strides);
            dilations = List.copyOf(dilations);
            if (strides.size() < 2 || strides.size() > 3 || strides.size() != dilations.size()
                    || groups <= 0 || strides.stream().anyMatch(v -> v <= 0) || dilations.stream().anyMatch(v -> v <= 0))
                throw new IllegalArgumentException("Invalid SAME convolution geometry");
        }
    }

    /**
     * Geometry of an axis of a channel-first convolution.
     * @param stride positive window stride
     * @param dilation positive kernel dilation
     * @param before nonnegative leading padding
     * @param after nonnegative trailing padding
     * @param kernel zero to infer the kernel extent, or a positive explicitly declared extent
     */
    record ConvolutionAxis(long stride, long dilation, long before, long after, long kernel) {
        /** Validates the axis parameters independently of a weight tensor. */
        public ConvolutionAxis {
            if (stride <= 0 || dilation <= 0 || before < 0 || after < 0 || kernel < 0)
                throw new IllegalArgumentException("Invalid convolution axis geometry");
        }
    }

    /**
     * N-dimensional grouped convolution whose kernel and padding are resolved from descriptors.
     * @param axes ordered spatial geometry
     * @param padding automatic padding policy, or explicit per-axis padding
     * @param groups positive number of channel groups
     * @param bias whether a bias vector is present
     */
    record Convolution(List<ConvolutionAxis> axes, PoolPadding padding, long groups,
                       boolean bias) implements SpatialOperation {
        /** Validates and copies the geometry. */
        public Convolution {
            axes = List.copyOf(axes);
            Objects.requireNonNull(padding, "padding");
            if (axes.isEmpty() || groups <= 0 || padding != PoolPadding.EXPLICIT
                    && axes.stream().anyMatch(axis -> axis.before() != 0 || axis.after() != 0))
                throw new IllegalArgumentException("Invalid convolution geometry");
        }
    }

    /**
     * N-dimensional grouped transposed convolution with weights in input-channel-first order.
     * @param axes ordered spatial geometry
     * @param padding automatic padding policy, or explicit per-axis padding
     * @param groups positive number of channel groups
     * @param bias whether a bias vector is present
     */
    record TransposedConvolution(List<Axis> axes, PoolPadding padding, long groups,
                                 boolean bias) implements SpatialOperation {
        /** Validates and copies the geometry. */
        public TransposedConvolution {
            axes = List.copyOf(axes);
            Objects.requireNonNull(padding, "padding");
            if (axes.isEmpty() || groups <= 0) throw new IllegalArgumentException("Invalid transposed convolution geometry");
            if (axes.stream().anyMatch(a -> a.outputSize() < 0) && axes.stream().anyMatch(a -> a.outputSize() >= 0)
                    || axes.stream().anyMatch(a -> a.kernel() == 0) && axes.stream().anyMatch(a -> a.kernel() != 0))
                throw new IllegalArgumentException("Transposed convolution requires complete or omitted shapes");
        }

        /**
         * Parameters of one transposed convolution axis.
         * @param stride positive input stride
         * @param dilation positive kernel dilation
         * @param before nonnegative leading padding
         * @param after nonnegative trailing padding
         * @param outputPadding additional trailing output extent
         * @param outputSize explicitly requested extent, or -1 to infer it
         * @param kernel zero to infer the kernel extent, or a positive explicitly declared extent
         */
        public record Axis(long stride, long dilation, long before, long after, long outputPadding, long outputSize,
                           long kernel) {
            /** Validates output padding against stride and dilation. */
            public Axis {
                if (stride <= 0 || dilation <= 0 || before < 0 || after < 0 || outputPadding < 0 || outputSize < -1 || kernel < 0
                        || (outputPadding >= stride && outputPadding >= dilation))
                    throw new IllegalArgumentException("Invalid transposed convolution axis geometry");
            }
        }
    }

    /**
     * 2-dimensional channel-first grouped convolution with inputs [input, kernel, optional bias]; geometry defines spatial stride, symmetric padding and dilation.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opConv2d"}
     *
     * @param geometry non-null stride, padding, dilation and grouping or pooling-window geometry
     * @param bias whether an additional channel-vector bias operand is present
     */
    record Conv2d(Conv2dAttrs geometry, boolean bias) implements SpatialOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opConv2d"}
         *
         * @param geometry non-null stride, padding, dilation and grouping or pooling-window geometry
         * @param bias whether an additional channel-vector bias operand is present
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public Conv2d {
            Objects.requireNonNull(geometry, "geometry");
        }
    }
    /**
     * 3-dimensional channel-first grouped convolution with inputs [input, kernel, optional bias]; geometry defines spatial stride, symmetric padding and dilation.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opConv3d"}
     *
     * @param geometry non-null stride, padding, dilation and grouping or pooling-window geometry
     * @param bias whether an additional channel-vector bias operand is present
     */
    record Conv3d(Conv3dAttrs geometry, boolean bias) implements SpatialOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opConv3d"}
         *
         * @param geometry non-null stride, padding, dilation and grouping or pooling-window geometry
         * @param bias whether an additional channel-vector bias operand is present
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public Conv3d {
            Objects.requireNonNull(geometry, "geometry");
        }
    }
    /**
     * Transpose of the forward 2-dimensional convolution with respect to its input; the saved forward shape determines the result, including ambiguous strided extents.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="spatialAdjoints2d"}
     *
     * @param inputShape non-null shape of the forward input whose cotangent is returned
     * @param geometry non-null stride, padding, dilation and grouping or pooling-window geometry
     */
    record Conv2dInputGrad(Shape inputShape, Conv2dAttrs geometry) implements SpatialOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="spatialAdjoints2d"}
         *
         * @param inputShape non-null shape of the forward input whose cotangent is returned
         * @param geometry non-null stride, padding, dilation and grouping or pooling-window geometry
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public Conv2dInputGrad {
            Objects.requireNonNull(inputShape, "inputShape");
            Objects.requireNonNull(geometry, "geometry");
        }
    }
    /**
     * Transpose of the forward 2-dimensional convolution with respect to its weight; the saved forward shape determines the result, including ambiguous strided extents.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="spatialAdjoints2d"}
     *
     * @param weightShape non-null shape of the forward kernel whose cotangent is returned
     * @param geometry non-null stride, padding, dilation and grouping or pooling-window geometry
     */
    record Conv2dWeightGrad(Shape weightShape, Conv2dAttrs geometry) implements SpatialOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="spatialAdjoints2d"}
         *
         * @param weightShape non-null shape of the forward kernel whose cotangent is returned
         * @param geometry non-null stride, padding, dilation and grouping or pooling-window geometry
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public Conv2dWeightGrad {
            Objects.requireNonNull(weightShape, "weightShape");
            Objects.requireNonNull(geometry, "geometry");
        }
    }
    /**
     * Transpose of the forward 3-dimensional convolution with respect to its input; the saved forward shape determines the result, including ambiguous strided extents.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="spatialAdjoints3d"}
     *
     * @param inputShape non-null shape of the forward input whose cotangent is returned
     * @param geometry non-null stride, padding, dilation and grouping or pooling-window geometry
     */
    record Conv3dInputGrad(Shape inputShape, Conv3dAttrs geometry) implements SpatialOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="spatialAdjoints3d"}
         *
         * @param inputShape non-null shape of the forward input whose cotangent is returned
         * @param geometry non-null stride, padding, dilation and grouping or pooling-window geometry
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public Conv3dInputGrad {
            Objects.requireNonNull(inputShape, "inputShape");
            Objects.requireNonNull(geometry, "geometry");
        }
    }
    /**
     * Transpose of the forward 3-dimensional convolution with respect to its weight; the saved forward shape determines the result, including ambiguous strided extents.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="spatialAdjoints3d"}
     *
     * @param weightShape non-null shape of the forward kernel whose cotangent is returned
     * @param geometry non-null stride, padding, dilation and grouping or pooling-window geometry
     */
    record Conv3dWeightGrad(Shape weightShape, Conv3dAttrs geometry) implements SpatialOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="spatialAdjoints3d"}
         *
         * @param weightShape non-null shape of the forward kernel whose cotangent is returned
         * @param geometry non-null stride, padding, dilation and grouping or pooling-window geometry
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public Conv3dWeightGrad {
            Objects.requireNonNull(weightShape, "weightShape");
            Objects.requireNonNull(geometry, "geometry");
        }
    }
    /**
     * 2-dimensional channel-first max pooling over the specified spatial sampling window; batch and channel axes are preserved.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMaxPool2d"}
     *
     * @param geometry non-null stride, padding, dilation and grouping or pooling-window geometry
     */
    record MaxPool2d(MaxPool2dAttrs geometry) implements SpatialOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMaxPool2d"}
         *
         * @param geometry non-null stride, padding, dilation and grouping or pooling-window geometry
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public MaxPool2d {
            Objects.requireNonNull(geometry, "geometry");
        }
    }
    /**
     * 3-dimensional channel-first max pooling over the specified spatial sampling window; batch and channel axes are preserved.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMaxPool3d"}
     *
     * @param geometry non-null stride, padding, dilation and grouping or pooling-window geometry
     */
    record MaxPool3d(MaxPool3dAttrs geometry) implements SpatialOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMaxPool3d"}
         *
         * @param geometry non-null stride, padding, dilation and grouping or pooling-window geometry
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public MaxPool3d {
            Objects.requireNonNull(geometry, "geometry");
        }
    }
    /**
     * Scatters pooled cotangents to recomputed 2D maximum winners, accumulating overlaps.
     * Operands are [originalPrimal, pooledCotangent], both floating: primal is
     * [N,C,H,W], cotangent is the shape inferred by {@link MaxPool2d}, and the sole
     * result has primal shape and the promoted floating dtype of both operands.
     * Winners are recomputed from primal values, not supplied as saved integer indices.
     * Equal finite maxima (including signed zeros) choose the lowest flat primal index;
     * NaN winner order is unspecified. Windows without valid input contribute nothing.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="spatialAdjoints2d"}
     *
     * @see MaxPool2dGather
     *
     * @param geometry non-null stride, padding, dilation and grouping or pooling-window geometry
     */
    record MaxPool2dGrad(MaxPool2dAttrs geometry) implements SpatialOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="spatialAdjoints2d"}
         *
         * @param geometry non-null stride, padding, dilation and grouping or pooling-window geometry
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public MaxPool2dGrad { Objects.requireNonNull(geometry, "geometry"); }
    }
    /**
     * Gathers tangents at recomputed 2D maximum winners: operands are
     * [originalPrimal, primalTangent], both floating with identical [N,C,H,W] shapes.
     * The sole result has the {@link MaxPool2d} output shape and promoted floating
     * operand dtype. Winners are recomputed from the first operand, not integer indices;
     * the second operand supplies gathered values. Equal finite maxima (including signed
     * zeros) choose the lowest flat primal index; NaN winner order is unspecified.
     * Windows without valid input yield zero.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="spatialAdjoints2d"}
     *
     * @see MaxPool2dGrad
     *
     * @param geometry non-null stride, padding, dilation and grouping or pooling-window geometry
     */
    record MaxPool2dGather(MaxPool2dAttrs geometry) implements SpatialOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="spatialAdjoints2d"}
         *
         * @param geometry non-null stride, padding, dilation and grouping or pooling-window geometry
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public MaxPool2dGather { Objects.requireNonNull(geometry, "geometry"); }
    }
    /**
     * Scatters pooled cotangents to recomputed 3D maximum winners, accumulating overlaps.
     * Operands are [originalPrimal, pooledCotangent], both floating: primal is
     * [N,C,D,H,W], cotangent has the {@link MaxPool3d} output shape, and the sole result
     * has primal shape and promoted floating operand dtype. Winners are recomputed from
     * primal values, not saved integer indices. Equal finite maxima (including signed
     * zeros) choose the lowest flat primal index; NaN winner order is unspecified.
     * Windows without valid input contribute nothing.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="spatialAdjoints3d"}
     *
     * @see MaxPool3dGather
     *
     * @param geometry non-null stride, padding, dilation and grouping or pooling-window geometry
     */
    record MaxPool3dGrad(MaxPool3dAttrs geometry) implements SpatialOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="spatialAdjoints3d"}
         *
         * @param geometry non-null stride, padding, dilation and grouping or pooling-window geometry
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public MaxPool3dGrad { Objects.requireNonNull(geometry, "geometry"); }
    }
    /**
     * Gathers tangents at recomputed 3D maximum winners: operands are
     * [originalPrimal, primalTangent], both floating with identical [N,C,D,H,W] shapes.
     * The sole result has the {@link MaxPool3d} output shape and promoted floating
     * operand dtype. Winners are recomputed from the first operand, not integer indices;
     * the second supplies gathered values. Equal finite maxima (including signed zeros)
     * choose the lowest flat primal index; NaN winner order is unspecified.
     * Windows without valid input yield zero.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="spatialAdjoints3d"}
     *
     * @see MaxPool3dGrad
     *
     * @param geometry non-null stride, padding, dilation and grouping or pooling-window geometry
     */
    record MaxPool3dGather(MaxPool3dAttrs geometry) implements SpatialOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="spatialAdjoints3d"}
         *
         * @param geometry non-null stride, padding, dilation and grouping or pooling-window geometry
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public MaxPool3dGather { Objects.requireNonNull(geometry, "geometry"); }
    }
    /**
     * 2-dimensional channel-first average pooling over the specified spatial sampling window; batch and channel axes are preserved.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAveragePool2d"}
     *
     * @param geometry non-null stride, padding, dilation and grouping or pooling-window geometry
     */
    record AveragePool2d(AveragePool2dAttrs geometry) implements SpatialOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAveragePool2d"}
         *
         * @param geometry non-null stride, padding, dilation and grouping or pooling-window geometry
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public AveragePool2d {
            Objects.requireNonNull(geometry, "geometry");
        }
    }
    /**
     * 3-dimensional channel-first average pooling over the specified spatial sampling window; batch and channel axes are preserved.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAveragePool3d"}
     *
     * @param geometry non-null stride, padding, dilation and grouping or pooling-window geometry
     */
    record AveragePool3d(AveragePool3dAttrs geometry) implements SpatialOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opAveragePool3d"}
         *
         * @param geometry non-null stride, padding, dilation and grouping or pooling-window geometry
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public AveragePool3d {
            Objects.requireNonNull(geometry, "geometry");
        }
    }
    /** Linear zero-padded window sums and their overlap-add transposes.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="spatialAdjoints2d"}
     *
     * @param window non-null sampling window, including kernel, stride, padding, dilation and ceiling mode
     */
    record WindowSum2d(Window2dAttrs window) implements SpatialOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="spatialAdjoints2d"}
         *
         * @param window non-null sampling window, including kernel, stride, padding, dilation and ceiling mode
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public WindowSum2d { Objects.requireNonNull(window, "window"); }
    }
    /**
     * 3-dimensional linear window sum with zero padding; overlapping windows contribute independently.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="spatialAdjoints3d"}
     *
     * @param window non-null sampling window, including kernel, stride, padding, dilation and ceiling mode
     */
    record WindowSum3d(Window3dAttrs window) implements SpatialOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="spatialAdjoints3d"}
         *
         * @param window non-null sampling window, including kernel, stride, padding, dilation and ceiling mode
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public WindowSum3d { Objects.requireNonNull(window, "window"); }
    }
    /**
     * Overlap-add transpose of the 2-dimensional zero-padded window sum into an explicitly supplied output shape.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="spatialAdjoints2d"}
     *
     * @param outputShape non-null logical shape of the reconstructed or transposed output
     * @param window non-null sampling window, including kernel, stride, padding, dilation and ceiling mode
     */
    record WindowSum2dTranspose(Shape outputShape, Window2dAttrs window) implements SpatialOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="spatialAdjoints2d"}
         *
         * @param outputShape non-null logical shape of the reconstructed or transposed output
         * @param window non-null sampling window, including kernel, stride, padding, dilation and ceiling mode
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public WindowSum2dTranspose {
            Objects.requireNonNull(outputShape, "outputShape");
            Objects.requireNonNull(window, "window");
        }
    }
    /**
     * Overlap-add transpose of the 3-dimensional zero-padded window sum into an explicitly supplied output shape.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="spatialAdjoints3d"}
     *
     * @param outputShape non-null logical shape of the reconstructed or transposed output
     * @param window non-null sampling window, including kernel, stride, padding, dilation and ceiling mode
     */
    record WindowSum3dTranspose(Shape outputShape, Window3dAttrs window) implements SpatialOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="spatialAdjoints3d"}
         *
         * @param outputShape non-null logical shape of the reconstructed or transposed output
         * @param window non-null sampling window, including kernel, stride, padding, dilation and ceiling mode
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public WindowSum3dTranspose {
            Objects.requireNonNull(outputShape, "outputShape");
            Objects.requireNonNull(window, "window");
        }
    }
    /**
     * Extracts length-size windows along one axis at step-spaced starts, appending the within-window dimension.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opUnfold"}
     *
     * @param axis logical axis selected by the operation; rank-dependent validity is checked during inference
     * @param size positive number of sampled elements in each unfolded window
     * @param step positive displacement between successive window starts
     */
    record UnfoldAxis(int axis, long size, long step) implements SpatialOperation {
    }
    /**
     * Overlap-add transpose of axis unfolding; outputSize resolves the reconstructed axis extent.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opFoldAxis"}
     *
     * @param axis logical axis selected by the operation; rank-dependent validity is checked during inference
     * @param outputSize non-negative reconstructed extent of the folded axis
     * @param step positive displacement between successive window starts
     */
    record FoldAxis(int axis, long outputSize, long step) implements SpatialOperation {
    }
    /**
     * Extracts 2-dimensional spatial patches into a logical patch tensor, using zero outside the source domain.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opUnfold2d"}
     *
     * @param window non-null sampling window, including kernel, stride, padding, dilation and ceiling mode
     */
    record Unfold2d(Window2dAttrs window) implements SpatialOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opUnfold2d"}
         *
         * @param window non-null sampling window, including kernel, stride, padding, dilation and ceiling mode
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public Unfold2d {
            Objects.requireNonNull(window, "window");
        }
    }
    /**
     * Extracts 2-dimensional spatial patches with an explicit exact typed value for out-of-domain positions.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opUnfold2d"}
     *
     * @param window non-null sampling window, including kernel, stride, padding, dilation and ceiling mode
     * @param paddingValue non-null exact scalar used for positions outside the source domain
     */
    record PaddedUnfold2d(Window2dAttrs window, ScalarValue paddingValue) implements SpatialOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opUnfold2d"}
         *
         * @param window non-null sampling window, including kernel, stride, padding, dilation and ceiling mode
         * @param paddingValue non-null exact scalar used for positions outside the source domain
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public PaddedUnfold2d {
            Objects.requireNonNull(window, "window");
            Objects.requireNonNull(paddingValue, "paddingValue");
        }
    }
    /**
     * Overlap-add reconstruction of extracted 2-dimensional patches into outputShape; overlapping contributions are summed, not averaged.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opFold2d"}
     *
     * @param outputShape non-null logical shape of the reconstructed or transposed output
     * @param window non-null sampling window, including kernel, stride, padding, dilation and ceiling mode
     */
    record Fold2d(Shape outputShape, Window2dAttrs window) implements SpatialOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opFold2d"}
         *
         * @param outputShape non-null logical shape of the reconstructed or transposed output
         * @param window non-null sampling window, including kernel, stride, padding, dilation and ceiling mode
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public Fold2d {
            Objects.requireNonNull(outputShape, "outputShape");
            Objects.requireNonNull(window, "window");
        }
    }
    /**
     * Extracts 3-dimensional spatial patches into a logical patch tensor, using zero outside the source domain.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opUnfold3d"}
     *
     * @param window non-null sampling window, including kernel, stride, padding, dilation and ceiling mode
     */
    record Unfold3d(Window3dAttrs window) implements SpatialOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opUnfold3d"}
         *
         * @param window non-null sampling window, including kernel, stride, padding, dilation and ceiling mode
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public Unfold3d {
            Objects.requireNonNull(window, "window");
        }
    }
    /**
     * Extracts 3-dimensional spatial patches with an explicit exact typed value for out-of-domain positions.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opUnfold3d"}
     *
     * @param window non-null sampling window, including kernel, stride, padding, dilation and ceiling mode
     * @param paddingValue non-null exact scalar used for positions outside the source domain
     */
    record PaddedUnfold3d(Window3dAttrs window, ScalarValue paddingValue) implements SpatialOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opUnfold3d"}
         *
         * @param window non-null sampling window, including kernel, stride, padding, dilation and ceiling mode
         * @param paddingValue non-null exact scalar used for positions outside the source domain
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public PaddedUnfold3d {
            Objects.requireNonNull(window, "window");
            Objects.requireNonNull(paddingValue, "paddingValue");
        }
    }
    /**
     * Overlap-add reconstruction of extracted 3-dimensional patches into outputShape; overlapping contributions are summed, not averaged.
     *
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opFold3d"}
     *
     * @param outputShape non-null logical shape of the reconstructed or transposed output
     * @param window non-null sampling window, including kernel, stride, padding, dilation and ceiling mode
     */
    record Fold3d(Shape outputShape, Window3dAttrs window) implements SpatialOperation {
        /**
         * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
         *
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opFold3d"}
         *
         * @param outputShape non-null logical shape of the reconstructed or transposed output
         * @param window non-null sampling window, including kernel, stride, padding, dilation and ceiling mode
         * @throws NullPointerException if required metadata or a copied list element is null
         */
        public Fold3d {
            Objects.requireNonNull(outputShape, "outputShape");
            Objects.requireNonNull(window, "window");
        }
    }
}
