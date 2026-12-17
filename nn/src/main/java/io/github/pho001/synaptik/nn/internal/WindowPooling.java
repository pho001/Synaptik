package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.operation.AveragePool1dAttrs;
import io.github.pho001.synaptik.tensor.operation.AveragePool2dAttrs;
import io.github.pho001.synaptik.tensor.operation.AveragePool3dAttrs;
import io.github.pho001.synaptik.tensor.operation.MaxPool1dAttrs;
import io.github.pho001.synaptik.tensor.operation.MaxPool2dAttrs;
import io.github.pho001.synaptik.tensor.operation.MaxPool3dAttrs;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.function.UnaryOperator;

/** Typed tensor window recipes shared by fluent construction and authored revision. */
public record WindowPooling(String kind, UnaryOperator<Tensor> operation, Map<String, String> attributes) {
    public static WindowPooling of(MaxPool1dAttrs attrs) {
        return new WindowPooling("MaxPool1d", input -> input.maxPool1d(attrs), window(attrs.ceilMode(),
                new WindowAxis(attrs.kernelWidth(), attrs.strideWidth(), attrs.paddingWidth(), attrs.dilationWidth())));
    }

    public static WindowPooling of(MaxPool2dAttrs attrs) {
        return new WindowPooling("MaxPool2d", input -> input.maxPool2d(attrs), window(attrs.ceilMode(),
                new WindowAxis(attrs.kernelHeight(), attrs.strideHeight(), attrs.paddingHeight(), attrs.dilationHeight()),
                new WindowAxis(attrs.kernelWidth(), attrs.strideWidth(), attrs.paddingWidth(), attrs.dilationWidth())));
    }

    public static WindowPooling of(MaxPool3dAttrs attrs) {
        return new WindowPooling("MaxPool3d", input -> input.maxPool3d(attrs), window(attrs.ceilMode(),
                new WindowAxis(attrs.kernelDepth(), attrs.strideDepth(), attrs.paddingDepth(), attrs.dilationDepth()),
                new WindowAxis(attrs.kernelHeight(), attrs.strideHeight(), attrs.paddingHeight(), attrs.dilationHeight()),
                new WindowAxis(attrs.kernelWidth(), attrs.strideWidth(), attrs.paddingWidth(), attrs.dilationWidth())));
    }

    public static WindowPooling of(AveragePool1dAttrs attrs) {
        return new WindowPooling("AveragePool1d", input -> input.averagePool1d(attrs), window(attrs.ceilMode(),
                new WindowAxis(attrs.kernelWidth(), attrs.strideWidth(), attrs.paddingWidth(), attrs.dilationWidth())));
    }

    public static WindowPooling of(AveragePool2dAttrs attrs) {
        return new WindowPooling("AveragePool2d", input -> input.averagePool2d(attrs), window(attrs.ceilMode(),
                new WindowAxis(attrs.kernelHeight(), attrs.strideHeight(), attrs.paddingHeight(), attrs.dilationHeight()),
                new WindowAxis(attrs.kernelWidth(), attrs.strideWidth(), attrs.paddingWidth(), attrs.dilationWidth())));
    }

    public static WindowPooling of(AveragePool3dAttrs attrs) {
        return new WindowPooling("AveragePool3d", input -> input.averagePool3d(attrs), window(attrs.ceilMode(),
                new WindowAxis(attrs.kernelDepth(), attrs.strideDepth(), attrs.paddingDepth(), attrs.dilationDepth()),
                new WindowAxis(attrs.kernelHeight(), attrs.strideHeight(), attrs.paddingHeight(), attrs.dilationHeight()),
                new WindowAxis(attrs.kernelWidth(), attrs.strideWidth(), attrs.paddingWidth(), attrs.dilationWidth())));
    }

    private static final List<String> DIMENSIONS = List.of("Depth", "Height", "Width");

    public static boolean isWindow(String kind) {
        return switch (kind.toLowerCase(Locale.ROOT)) {
            case "maxpool1d", "maxpool2d", "maxpool3d", "averagepool1d", "averagepool2d", "averagepool3d" -> true;
            default -> false;
        };
    }

    public static WindowPooling withStride(String kind, Map<String, String> attributes, long[] strides) {
        if (!isWindow(kind)) throw new IllegalArgumentException("Expected a window pooling use");
        int rank = kind.charAt(kind.length() - 2) - '0';
        if (strides.length != rank) throw new IllegalArgumentException("Expected " + rank + " spatial strides");
        var revised = new LinkedHashMap<>(attributes);
        for (int i = 0; i < rank; i++) revised.put("stride" + DIMENSIONS.get(3 - rank + i), Long.toString(strides[i]));
        return read(kind, revised);
    }

    public static WindowPooling read(String kind, Map<String, String> attributes) {
        if (!isWindow(kind)) throw new IllegalArgumentException("Not a window pooling layer: " + kind);
        var normalized = kind.toLowerCase(Locale.ROOT);
        int rank = normalized.charAt(normalized.length() - 2) - '0';
        boolean average = normalized.startsWith("average");
        boolean ceil = switch (attributes.getOrDefault("ceilMode", "false")) {
            case "true" -> true;
            case "false" -> false;
            default -> throw new IllegalArgumentException("ceilMode must be true or false");
        };
        var w = axis(attributes, "Width");
        if (rank == 1) return average
                ? of(new AveragePool1dAttrs(w.kernel(), w.stride(), w.padding(), w.dilation(), ceil))
                : of(new MaxPool1dAttrs(w.kernel(), w.stride(), w.padding(), w.dilation(), ceil));
        var h = axis(attributes, "Height");
        if (rank == 2) return average
                ? of(new AveragePool2dAttrs(h.kernel(), w.kernel(), h.stride(), w.stride(),
                        h.padding(), w.padding(), h.dilation(), w.dilation(), ceil))
                : of(new MaxPool2dAttrs(h.kernel(), w.kernel(), h.stride(), w.stride(),
                        h.padding(), w.padding(), h.dilation(), w.dilation(), ceil));
        var d = axis(attributes, "Depth");
        return average
                ? of(new AveragePool3dAttrs(d.kernel(), h.kernel(), w.kernel(), d.stride(), h.stride(), w.stride(),
                        d.padding(), h.padding(), w.padding(), d.dilation(), h.dilation(), w.dilation(), ceil))
                : of(new MaxPool3dAttrs(d.kernel(), h.kernel(), w.kernel(), d.stride(), h.stride(), w.stride(),
                        d.padding(), h.padding(), w.padding(), d.dilation(), h.dilation(), w.dilation(), ceil));
    }

    private static WindowAxis axis(Map<String, String> attributes, String name) {
        return new WindowAxis(Long.parseLong(attributes.get("kernel" + name)),
                Long.parseLong(attributes.getOrDefault("stride" + name, "1")),
                Long.parseLong(attributes.getOrDefault("padding" + name, "0")),
                Long.parseLong(attributes.getOrDefault("dilation" + name, "1")));
    }

    private record WindowAxis(long kernel, long stride, long padding, long dilation) {}

    private static Map<String, String> window(boolean ceilMode, WindowAxis... axes) {
        var attributes = new LinkedHashMap<String, String>();
        attributes.put("ceilMode", Boolean.toString(ceilMode));
        for (int i = 0; i < axes.length; i++) {
            String suffix = DIMENSIONS.get(DIMENSIONS.size() - axes.length + i);
            var axis = axes[i];
            attributes.put("kernel" + suffix, Long.toString(axis.kernel()));
            attributes.put("stride" + suffix, Long.toString(axis.stride()));
            attributes.put("padding" + suffix, Long.toString(axis.padding()));
            attributes.put("dilation" + suffix, Long.toString(axis.dilation()));
        }
        return Map.copyOf(attributes);
    }
}
