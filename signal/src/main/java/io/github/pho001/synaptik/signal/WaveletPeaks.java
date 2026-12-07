package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.function.DoubleFunction;

/** Multi-scale peak detection by continuous wavelet transform and ridge tracking. */
public final class WaveletPeaks {
    private WaveletPeaks() {}

    /** Real wavelet samples used by the default continuous wavelet transform. */
    public static Tensor ricker(double support, double width) {
        if (!(support > 0) || !Double.isFinite(support) || !(width > 0) || !Double.isFinite(width))
            throw new IllegalArgumentException("Expected finite positive wavelet support and width");
        long length = (long) Math.ceil(support);
        var index = Tensor.iota(Shape.of(length), 0, DataType.INT64).cast(DataType.FLOAT64);
        var x = index.sub((support - 1) / 2).div(width);
        var squared = x.mul(x);
        return squared.neg().add(1).mul(squared.mul(-.5).exp()).mul(2 / (Math.sqrt(3 * width) * Math.pow(Math.PI, .25)));
    }

    /** One row of real, same-length Ricker coefficients per width. */
    public static Tensor transform(Tensor signal, double... widths) {
        long[] shape = Convolution.dimensions(signal);
        if (shape.length != 1) throw new IllegalArgumentException("Expected a vector");
        return transform(signal, width -> ricker(Math.min(shape[0], 10 * width), width), widths);
    }

    /** One row per width, using a real wavelet generator that returns one coefficient vector. */
    public static Tensor transform(Tensor signal, DoubleFunction<Tensor> wavelet, double... widths) {
        if (Convolution.dimensions(signal).length != 1 || widths.length == 0)
            throw new IllegalArgumentException("Expected a vector and at least one width");
        var type = signal.descriptor().dataType();
        var rows = new Tensor[widths.length];
        for (int i = 0; i < widths.length; i++) {
            double width = widths[i];
            if (!(width > 0) || !Double.isFinite(width)) throw new IllegalArgumentException("Widths must be finite and positive");
            rows[i] = Convolution.convolve(signal, wavelet.apply(width).cast(type).flip(0), Convolution.Mode.SAME);
        }
        return Tensor.stack(0, rows);
    }

    /** Finds the positions of persistent ridges in evaluated row-major wavelet coefficients. */
    public static int[] find(double[] coefficients, int samples, double... widths) {
        if (widths.length == 0 || !Double.isFinite(widths[0]) || widths[0] <= 0)
            throw new IllegalArgumentException("Expected positive finite widths");
        var distances = Arrays.stream(widths).map(width -> {
            if (!(width > 0) || !Double.isFinite(width)) throw new IllegalArgumentException("Expected positive finite widths");
            return width / 4;
        }).toArray();
        return find(coefficients, samples, distances, (int) Math.ceil(widths[0]), 1 + (widths.length - 1) / 4,
                1, 10, samples > 0 ? 1 + (samples - 1) / 20 : 0);
    }

    /** Finds ridges with a maximum per-level displacement and a local percentile noise estimate. */
    public static int[] find(double[] coefficients, int samples, double[] distances, int gap, int minLength,
                             double minSnr, double noisePercentile, int noiseWindow) {
        if (samples < 1 || distances.length < 1 || coefficients.length != (long) samples * distances.length
                || gap < 0 || minLength < 1 || !(minSnr >= 0) || !Double.isFinite(minSnr) || noiseWindow < 1
                || !(noisePercentile >= 0 && noisePercentile <= 100))
            throw new IllegalArgumentException("Invalid ridge dimensions or detection thresholds");
        var active = new ArrayList<Ridge>();
        var peaks = new ArrayList<Integer>();
        for (int row = distances.length - 1; row >= 0; row--) {
            if (!(distances[row] >= 0) || !Double.isFinite(distances[row])) throw new IllegalArgumentException("Invalid ridge displacement");
            var previous = active.stream().mapToInt(line -> line.column).toArray();
            int offset = row * samples;
            for (int x = 1; x < samples - 1; x++) {
                double value = coefficients[offset + x];
                if (!(value > coefficients[offset + x - 1] && value > coefficients[offset + x + 1])) continue;
                int closest = -1;
                double distance = Math.floor(distances[row]) + 1;
                for (int j = 0; j < previous.length; j++) {
                    int delta = Math.abs(x - previous[j]);
                    if (delta < distance) {
                        closest = j;
                        distance = delta;
                    }
                }
                if (closest < 0) active.add(new Ridge(row, x));
                else active.get(closest).extend(row, x);
            }
            for (int i = active.size() - 1; i >= 0; i--) {
                var line = active.get(i);
                if (row != 0 && line.row - row <= gap) continue;
                active.remove(i);
                if (line.length >= minLength && passesNoise(coefficients, samples, line, noiseWindow, minSnr, noisePercentile))
                    peaks.add(line.column);
            }
        }
        return peaks.stream().mapToInt(Integer::intValue).sorted().toArray();
    }

    private static boolean passesNoise(double[] coefficients, int samples, Ridge line, int window, double minSnr, double percentile) {
        int x = line.column;
        int from = Math.max(0, x - window / 2);
        int to = (int) Math.min(samples, x + (window + 1L) / 2);
        var neighboring = Arrays.copyOfRange(coefficients, from, to);
        Arrays.sort(neighboring);
        double position = percentile / 100 * (neighboring.length - 1);
        int index = (int) position;
        double noise = neighboring[index];
        if (position != index) noise += (position - index) * (neighboring[index + 1] - noise);
        double snr = Math.abs(coefficients[line.row * samples + x] / noise);
        return !(snr < minSnr);
    }

    private static final class Ridge {
        int row;
        int column;
        int length;

        Ridge(int row, int column) { extend(row, column); }

        void extend(int row, int column) {
            this.row = row;
            this.column = column;
            length++;
        }
    }
}
