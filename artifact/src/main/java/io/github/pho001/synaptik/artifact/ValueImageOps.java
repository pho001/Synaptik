package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueKind;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.image.Image;
import io.github.pho001.synaptik.image.Image.ChannelPacking;
import io.github.pho001.synaptik.image.ResizeGeometry;
import io.github.pho001.synaptik.image.ResizeOptions;
import io.github.pho001.synaptik.image.ResizeOptions.Aspect;
import io.github.pho001.synaptik.image.ResizeOptions.Coordinates;
import io.github.pho001.synaptik.image.ResizeOptions.Interpolation;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.ops.GridSampleOps;
import io.github.pho001.synaptik.tensor.ops.GridSampleOps.Mode;
import io.github.pho001.synaptik.tensor.ops.GridSampleOps.Padding;
import io.github.pho001.synaptik.tensor.ops.ResizeOps.Nearest;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.Optional;
import java.util.function.Supplier;

/** Native host image decoding and image geometry for text labels and complex tensors. */
public final class ValueImageOps {
    private static final int ROI = 1, SCALES = 2, SIZES = 4;

    private ValueImageOps() {}

    /** Recomputes the output descriptor for a new host pixel tensor and size vector. */
    public static ValueOperation rebindCenterCropPad(ValueOperation step, Port data, Port sizes, String output) {
        require(step.kind() == ValueKind.VALUE_CENTER_CROP_PAD, "Not a center crop/pad operation");
        var geometry = step.integers();
        return StructuredOps.centerCropPad(data, sizes, geometry.isEmpty() ? Optional.empty()
                : Optional.of(geometry.subList(1, geometry.size())), output);
    }

    /** Decodes a new encoded byte stream using the original channel layout. */
    public static ValueOperation rebindDecode(ValueOperation step, Port bytes, String output) {
        require(step.kind() == ValueKind.IMAGE_DECODE, "Not an image decode operation");
        String format = step.text().getFirst();
        return StructuredOps.decodeImage(output, bytes, format.equals("Grayscale")
                ? StructuredOps.PixelFormat.GRAYSCALE : StructuredOps.PixelFormat.valueOf(format));
    }

    /** Samples labels with nearest-neighbour, or samples both complex lanes using a shared real grid. */
    public static ValueOperation gridSample(Port data, Port grid, Mode mode, Padding padding, boolean alignCorners, String output) {
        if (!(grid.type() instanceof ValueType.Tensor field) || field.descriptor().hasLogicalFormat()
                || !field.descriptor().dataType().isFloating()) throw new IllegalArgumentException("GridSample requires a real floating grid");
        if (data.type() instanceof ValueType.Text && mode != Mode.NEAREST)
            throw new IllegalArgumentException("GridSample interpolation is not defined for STRING; use nearest");
        var shape = GridSampleOps.outputShape(ValueLayoutOps.shape(data), field.descriptor().shape(), padding);
        return new ValueOperation(ValueKind.VALUE_GRID_SAMPLE, List.of(data.name(), grid.name()),
                List.of(new Port(output, ValueTypes.withShape(data.type(), shape))), List.of(alignCorners ? 1L : 0L),
                List.of(mode.name(), padding.name()));
    }

    /** Infers a sampled shape at the replacement image and grid. */
    public static ValueOperation rebindGridSample(ValueOperation operation, Port data, Port grid, String output) {
        if (operation.kind() != ValueKind.VALUE_GRID_SAMPLE) throw new IllegalArgumentException("Not a grid sampling operation");
        return gridSample(data, grid, Mode.valueOf(operation.text().getFirst()), Padding.valueOf(operation.text().get(1)),
                operation.integers().getFirst() != 0, output);
    }

    /**
     * Resizes text by nearest sampling, or complex lanes by a separable filter. Omitted axes select
     * every axis. Exactly one target is active; an empty control on nonempty axes counts as omitted.
     * Cubic and extrapolation coefficients must be representable in binary32 in a structured model.
     */
    public static ValueOperation resize(Port data, Optional<Port> roi, Optional<Port> scales, Optional<Port> sizes,
                                        Optional<List<Integer>> axes, ResizeOptions options, String output) {
        var source = ValueLayoutOps.shape(data);
        require(!(data.type() instanceof ValueType.Text) || options.interpolation() == Interpolation.NEAREST,
                "Resize arithmetic interpolation is not defined for STRING");
        require(options.coordinates() != Coordinates.TF_HALF_PIXEL || axes.isEmpty() && options.aspect() == Aspect.STRETCH,
                "Legacy unshifted half pixel requires all axes and a stretched aspect ratio");
        int count = axes.isPresent() ? axes.get().size() : source.isRanked() ? source.rank() : -1;
        require(count <= 32, "Structured Resize supports at most 32 axes");
        long scaleCount = scales.map(p -> vector(p, count, "scales", DataType.FLOAT32)).orElse(0L);
        long sizeCount = sizes.map(p -> vector(p, count, "sizes", DataType.INT64)).orElse(0L);
        roi.ifPresent(p -> vector(p, count < 0 ? -1 : 2L * count, "roi", DataType.FLOAT16, DataType.FLOAT32, DataType.FLOAT64));
        require((scales.isPresent() || sizes.isPresent()) && !(scaleCount > 0 && sizeCount > 0)
                && (count <= 0 || scaleCount != 0 || sizeCount != 0)
                && (count != 0 || scales.isEmpty() || sizes.isEmpty()), "Resize requires exactly one of scales and sizes");
        require(options.aspect() == Aspect.STRETCH || sizes.isPresent() && scaleCount <= 0,
                "Resize aspect policy requires sizes, not scales");
        var target = source;
        if (source.isRanked() && axes.isEmpty()) target = ValueLayoutOps.unknownShape(source.rank());
        else if (source.isRanked()) {
            int[] selected = ResizeGeometry.selectedAxes(source, axes.get().stream().mapToInt(Integer::intValue).toArray());
            if (selected.length != 0) {
                var dims = source.dimensions().toArray(Dimension[]::new);
                for (int axis : selected) dims[axis] = ValueLayoutOps.unknown();
                target = Shape.ofDimensions(dims);
            }
        } else if (axes.isEmpty()) {
            long rank = Math.max(scaleCount, sizeCount);
            if (rank > 0 && rank <= 32) target = ValueLayoutOps.unknownShape((int) rank);
        }
        int mask = (roi.isPresent() ? ROI : 0) | (scales.isPresent() ? SCALES : 0) | (sizes.isPresent() ? SIZES : 0);
        var names = new ArrayList<String>(1 + Integer.bitCount(mask));
        names.add(data.name());
        roi.ifPresent(p -> names.add(p.name()));
        scales.ifPresent(p -> names.add(p.name()));
        sizes.ifPresent(p -> names.add(p.name()));
        var ints = new ArrayList<Long>(6 + (axes.isPresent() ? axes.get().size() : 0));
        ints.addAll(List.of((long) mask, options.antialias() ? 1L : 0L, options.excludeOutside() ? 1L : 0L,
                floatBits(options.cubicCoefficient()), floatBits(options.extrapolation()), axes.isPresent() ? 1L : 0L));
        axes.ifPresent(a -> a.forEach(i -> ints.add(i.longValue())));
        String coords = switch (options.coordinates()) {
            case TF_HALF_PIXEL -> "tf_half_pixel_for_nn";
            case TF_CROP -> "tf_crop_and_resize";
            default -> token(options.coordinates());
        };
        return new ValueOperation(ValueKind.VALUE_RESIZE, names,
                List.of(new Port(output, ValueTypes.withShape(data.type(), target))), ints,
                List.of(token(options.interpolation()), coords, token(options.nearest()), token(options.aspect())));
    }

    /** Returns the typed sampling policies associated with an authored resize. */
    public static ResizeOptions resizeOptions(ValueOperation step) {
        requireResize(step);
        var text = step.text();
        var p = step.integers();
        var interpolation = switch (text.getFirst()) {
            case "nearest" -> Interpolation.NEAREST;
            case "linear" -> Interpolation.LINEAR;
            case "cubic" -> Interpolation.CUBIC;
            default -> throw new IllegalArgumentException("Unknown Resize interpolation: " + text.getFirst());
        };
        var coordinates = switch (text.get(1)) {
            case "asymmetric" -> Coordinates.ASYMMETRIC;
            case "half_pixel" -> Coordinates.HALF_PIXEL;
            case "half_pixel_symmetric" -> Coordinates.HALF_PIXEL_SYMMETRIC;
            case "pytorch_half_pixel" -> Coordinates.PYTORCH_HALF_PIXEL;
            case "align_corners" -> Coordinates.ALIGN_CORNERS;
            case "tf_half_pixel_for_nn" -> Coordinates.TF_HALF_PIXEL;
            case "tf_crop_and_resize" -> Coordinates.TF_CROP;
            default -> throw new IllegalArgumentException("Unknown Resize coordinates: " + text.get(1));
        };
        var nearest = switch (text.get(2)) {
            case "floor" -> Nearest.FLOOR;
            case "ceil" -> Nearest.CEIL;
            case "round_prefer_floor" -> Nearest.ROUND_PREFER_FLOOR;
            case "round_prefer_ceil" -> Nearest.ROUND_PREFER_CEIL;
            default -> throw new IllegalArgumentException("Unknown Resize nearest mode: " + text.get(2));
        };
        var aspect = switch (text.get(3)) {
            case "stretch" -> Aspect.STRETCH;
            case "not_larger" -> Aspect.NOT_LARGER;
            case "not_smaller" -> Aspect.NOT_SMALLER;
            default -> throw new IllegalArgumentException("Unknown Resize aspect policy: " + text.get(3));
        };
        return new ResizeOptions(interpolation, coordinates, nearest, aspect, p.get(1) != 0, p.get(2) != 0,
                Float.intBitsToFloat(p.get(3).intValue()), Float.intBitsToFloat(p.get(4).intValue()));
    }

    /** Rebuilds the resize at replacement operands, preserving geometry policies and omitted controls. */
    public static ValueOperation rebindResize(ValueOperation step, List<Port> inputs, String output) {
        var options = resizeOptions(step);
        require(step.inputs().size() == inputs.size(), "Resize replacement arity differs");
        var p = step.integers();
        long mask = p.getFirst();
        int compact = 1;
        var roi = (mask & ROI) != 0 ? Optional.of(inputs.get(compact++)) : Optional.<Port>empty();
        var scales = (mask & SCALES) != 0 ? Optional.of(inputs.get(compact++)) : Optional.<Port>empty();
        var sizes = (mask & SIZES) != 0 ? Optional.of(inputs.get(compact)) : Optional.<Port>empty();
        var axes = p.get(5) != 0 ? Optional.of(p.subList(6, p.size()).stream().map(Math::toIntExact).toList()) : Optional.<List<Integer>>empty();
        return resize(inputs.getFirst(), roi, scales, sizes, axes, options, output);
    }

    /** Decomposes unshifted half-pixel nearest resampling into typed native indexed selection. */
    public static Block legacyNearestResizeRegion(ValueOperation operation, List<Port> inputs, Supplier<String> names) {
        var options = resizeOptions(operation);
        require(options.coordinates() == Coordinates.TF_HALF_PIXEL && options.interpolation() == Interpolation.NEAREST,
                "Legacy half-pixel export requires nearest interpolation");
        require(inputs.size() == operation.inputs().size(), "Resize argument count differs");
        var shape = ValueTypes.shape(operation.outputs().getFirst().type());
        long mask = operation.integers().getFirst();
        return LegacyNearestResize.lower(inputs, shape.isRanked() ? shape.rank() : -1, (mask & ROI) != 0, (mask & SCALES) != 0,
                (mask & SIZES) != 0, options.nearest(), names);
    }

    /** Distributes packed channels across a square spatial block of text or complex values. */
    public static ValueOperation depthToSpace(Port data, long block, ChannelPacking packing, String output) {
        return pack(data, block, packing, output, true);
    }

    /** Packs square spatial blocks of text or complex values into channels. */
    public static ValueOperation spaceToDepth(Port data, long block, ChannelPacking packing, String output) {
        return pack(data, block, packing, output, false);
    }

    /** Applies the existing channel order and block size to a replacement image. */
    public static ValueOperation rebindPacking(ValueOperation step, Port data, String output) {
        boolean unpack = step.kind() == ValueKind.VALUE_DEPTH_TO_SPACE;
        require(unpack || step.kind() == ValueKind.VALUE_SPACE_TO_DEPTH, "Not a channel packing operation");
        var p = step.integers();
        return pack(data, p.getFirst(), p.get(1) == 0 ? ChannelPacking.BLOCK_FIRST : ChannelPacking.CHANNEL_FIRST, output, unpack);
    }

    private static ValueOperation pack(Port data, long block, ChannelPacking packing, String output, boolean unpack) {
        Objects.requireNonNull(packing, "packing");
        var shape = Image.channelPackingShape(ValueLayoutOps.shape(data), block, unpack);
        return new ValueOperation(unpack ? ValueKind.VALUE_DEPTH_TO_SPACE : ValueKind.VALUE_SPACE_TO_DEPTH, List.of(data.name()),
                List.of(new Port(output, ValueTypes.withShape(data.type(), shape))),
                List.of(block, packing == ChannelPacking.BLOCK_FIRST ? 0L : 1L), List.of());
    }

    /** Folds complex columns into a channels-first image, adding overlapping real and imaginary contributions. */
    public static ValueOperation foldColumns(Port columns, Port imageSize, Port blockSize, List<Long> padding,
                                              List<Long> strides, List<Long> dilations, String output) {
        require(columns.type() instanceof ValueType.Complex, "Column fold requires complex values");
        var source = ValueLayoutOps.shape(columns);
        require(!source.isRanked() || source.rank() == 3, "Column fold requires [N, C*blockElements, windows]");
        int axes = strides.size();
        require(axes >= 2 && axes <= 30 && padding.size() == 2 * axes && dilations.size() == axes,
                "Column fold requires matching geometry with 2 to 30 spatial axes");
        checkGeometryVector(imageSize, axes);
        checkGeometryVector(blockSize, axes);
        require(padding.stream().allMatch(v -> v >= 0) && strides.stream().allMatch(v -> v > 0) && dilations.stream().allMatch(v -> v > 0),
                "Column fold requires nonnegative padding and positive strides and dilations");
        var geometry = new ArrayList<Long>(4 * axes);
        geometry.addAll(padding);
        geometry.addAll(strides);
        geometry.addAll(dilations);
        var dimensions = new Dimension[axes + 2];
        dimensions[0] = source.isRanked() ? source.dimension(0) : ValueLayoutOps.unknown();
        for (int i = 1; i < dimensions.length; i++) dimensions[i] = ValueLayoutOps.unknown();
        return new ValueOperation(ValueKind.COMPLEX_COL2IM, List.of(columns.name(), imageSize.name(), blockSize.name()),
                List.of(new Port(output, ValueTypes.withShape(columns.type(), Shape.ofDimensions(dimensions)))), geometry, List.of());
    }

    /** Rebinds a column fold at new run-time sizes while retaining its padded window geometry. */
    public static ValueOperation rebindFoldColumns(ValueOperation step, Port columns, Port imageSize, Port blockSize, String output) {
        require(step.kind() == ValueKind.COMPLEX_COL2IM, "Not a column fold operation");
        var geometry = step.integers();
        int axes = geometry.size() / 4;
        return foldColumns(columns, imageSize, blockSize, geometry.subList(0, 2 * axes), geometry.subList(2 * axes, 3 * axes),
                geometry.subList(3 * axes, 4 * axes), output);
    }

    private static void checkGeometryVector(Port size, int axes) {
        var shape = ValueLayoutOps.controlShape(size, DataType.INT64, false);
        require(!shape.isRanked() || shape.rank() == 1 && shape.dimension(0).staticSize().orElse(axes) == axes,
                "Column fold sizes require one INT64 value per spatial axis");
    }

    private static long vector(Port port, long expected, String control, DataType... allowed) {
        require(port.type() instanceof ValueType.Tensor t && !t.descriptor().hasLogicalFormat(), "Resize " + control + " requires a numeric tensor");
        var descriptor = ((ValueType.Tensor) port.type()).descriptor();
        boolean valid = false;
        for (var type : allowed) valid |= type == descriptor.dataType();
        require(valid, "Invalid Resize " + control + " dtype");
        var shape = descriptor.shape();
        if (!shape.isRanked()) return -1;
        require(shape.rank() == 1, "Resize " + control + " must be rank one");
        long length = shape.dimension(0).staticSize().orElse(-1);
        require(length <= 0 || expected < 0 || length == expected, "Invalid Resize " + control + " length");
        return length;
    }

    private static long floatBits(double value) {
        float narrowed = (float) value;
        require(Double.isNaN(value) || (double) narrowed == value, "Structured Resize coefficients must fit exactly in binary32");
        return Float.floatToRawIntBits(narrowed);
    }

    private static String token(Enum<?> value) { return value.name().toLowerCase(Locale.ROOT); }

    private static void requireResize(ValueOperation step) {
        require(step.kind() == ValueKind.VALUE_RESIZE, "Not a resize operation");
    }

    private static void require(boolean checked, String error) {
        if (!checked) throw new IllegalArgumentException(error);
    }
}
