package io.github.pho001.synaptik.image;

import io.github.pho001.synaptik.tensor.ops.ResizeOps;

import java.util.Objects;

/** Sampling and geometry policies for separable image resizing. */
public record ResizeOptions(Interpolation interpolation, Coordinates coordinates, ResizeOps.Nearest nearest,
                            Aspect aspect, boolean antialias, boolean excludeOutside,
                            double cubicCoefficient, double extrapolation) {
    /** Selects a source sample, a linear filter or a cubic filter. */
    public enum Interpolation { NEAREST, LINEAR, CUBIC }

    /** Maps an output sample index to its position on a source axis. */
    public enum Coordinates {
        ASYMMETRIC, HALF_PIXEL, HALF_PIXEL_SYMMETRIC, PYTORCH_HALF_PIXEL, ALIGN_CORNERS, TF_HALF_PIXEL, TF_CROP
    }

    /**
     * Interprets target sizes independently or as bounds on a uniform nominal scale.
     * An empty source axis must request zero and does not contribute an aspect ratio.
     */
    public enum Aspect { STRETCH, NOT_LARGER, NOT_SMALLER }

    /** Constructs a checked combination of resize policies. */
    public ResizeOptions {
        Objects.requireNonNull(interpolation, "interpolation");
        Objects.requireNonNull(coordinates, "coordinates");
        Objects.requireNonNull(nearest, "nearest");
        Objects.requireNonNull(aspect, "aspect");
        if (interpolation == Interpolation.NEAREST && antialias)
            throw new IllegalArgumentException("Resize antialias requires linear or cubic interpolation");
        if (interpolation != Interpolation.NEAREST && coordinates == Coordinates.TF_HALF_PIXEL)
            throw new IllegalArgumentException("TF half pixel coordinates without an offset require nearest interpolation");
        if (interpolation == Interpolation.CUBIC && !Double.isFinite(cubicCoefficient))
            throw new IllegalArgumentException("Resize cubic coefficient must be finite");
    }

    /** Returns half-pixel nearest sampling with ties toward the smaller index. */
    public static ResizeOptions defaults() {
        return new ResizeOptions(Interpolation.NEAREST, Coordinates.HALF_PIXEL, ResizeOps.Nearest.ROUND_PREFER_FLOOR,
                Aspect.STRETCH, false, false, -0.75, 0);
    }

    ResizeOps.Filter filter() {
        return switch (interpolation) {
            case NEAREST -> null;
            case LINEAR -> ResizeOps.Filter.LINEAR;
            case CUBIC -> ResizeOps.Filter.CUBIC;
        };
    }
}
