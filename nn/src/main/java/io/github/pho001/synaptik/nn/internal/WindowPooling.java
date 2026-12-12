package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.tensor.operation.AveragePool1dAttrs;
import io.github.pho001.synaptik.tensor.operation.AveragePool2dAttrs;
import io.github.pho001.synaptik.tensor.operation.AveragePool3dAttrs;
import io.github.pho001.synaptik.tensor.operation.MaxPool1dAttrs;
import io.github.pho001.synaptik.tensor.operation.MaxPool2dAttrs;
import io.github.pho001.synaptik.tensor.operation.MaxPool3dAttrs;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Window operations and their named geometry attributes for standalone and sequential pooling. */
public final class WindowPooling {
    private WindowPooling() {}

    public static UnaryStep of(MaxPool1dAttrs attrs) {
        return new UnaryStep("MaxPool1d", input -> input.maxPool1d(attrs), window(attrs.ceilMode(),
                new WindowAxis(attrs.kernelWidth(), attrs.strideWidth(), attrs.paddingWidth(), attrs.dilationWidth())));
    }

    public static UnaryStep of(MaxPool2dAttrs attrs) {
        return new UnaryStep("MaxPool2d", input -> input.maxPool2d(attrs), window(attrs.ceilMode(),
                new WindowAxis(attrs.kernelHeight(), attrs.strideHeight(), attrs.paddingHeight(), attrs.dilationHeight()),
                new WindowAxis(attrs.kernelWidth(), attrs.strideWidth(), attrs.paddingWidth(), attrs.dilationWidth())));
    }

    public static UnaryStep of(MaxPool3dAttrs attrs) {
        return new UnaryStep("MaxPool3d", input -> input.maxPool3d(attrs), window(attrs.ceilMode(),
                new WindowAxis(attrs.kernelDepth(), attrs.strideDepth(), attrs.paddingDepth(), attrs.dilationDepth()),
                new WindowAxis(attrs.kernelHeight(), attrs.strideHeight(), attrs.paddingHeight(), attrs.dilationHeight()),
                new WindowAxis(attrs.kernelWidth(), attrs.strideWidth(), attrs.paddingWidth(), attrs.dilationWidth())));
    }

    public static UnaryStep of(AveragePool1dAttrs attrs) {
        return new UnaryStep("AveragePool1d", input -> input.averagePool1d(attrs), window(attrs.ceilMode(),
                new WindowAxis(attrs.kernelWidth(), attrs.strideWidth(), attrs.paddingWidth(), attrs.dilationWidth())));
    }

    public static UnaryStep of(AveragePool2dAttrs attrs) {
        return new UnaryStep("AveragePool2d", input -> input.averagePool2d(attrs), window(attrs.ceilMode(),
                new WindowAxis(attrs.kernelHeight(), attrs.strideHeight(), attrs.paddingHeight(), attrs.dilationHeight()),
                new WindowAxis(attrs.kernelWidth(), attrs.strideWidth(), attrs.paddingWidth(), attrs.dilationWidth())));
    }

    public static UnaryStep of(AveragePool3dAttrs attrs) {
        return new UnaryStep("AveragePool3d", input -> input.averagePool3d(attrs), window(attrs.ceilMode(),
                new WindowAxis(attrs.kernelDepth(), attrs.strideDepth(), attrs.paddingDepth(), attrs.dilationDepth()),
                new WindowAxis(attrs.kernelHeight(), attrs.strideHeight(), attrs.paddingHeight(), attrs.dilationHeight()),
                new WindowAxis(attrs.kernelWidth(), attrs.strideWidth(), attrs.paddingWidth(), attrs.dilationWidth())));
    }

    private record WindowAxis(long kernel, long stride, long padding, long dilation) {}

    private static Map<String, String> window(boolean ceilMode, WindowAxis... axes) {
        var attributes = new LinkedHashMap<String, String>();
        attributes.put("ceilMode", Boolean.toString(ceilMode));
        var names = List.of("Depth", "Height", "Width");
        for (int i = 0; i < axes.length; i++) {
            String suffix = names.get(names.size() - axes.length + i);
            var axis = axes[i];
            attributes.put("kernel" + suffix, Long.toString(axis.kernel()));
            attributes.put("stride" + suffix, Long.toString(axis.stride()));
            attributes.put("padding" + suffix, Long.toString(axis.padding()));
            attributes.put("dilation" + suffix, Long.toString(axis.dilation()));
        }
        return Map.copyOf(attributes);
    }
}
