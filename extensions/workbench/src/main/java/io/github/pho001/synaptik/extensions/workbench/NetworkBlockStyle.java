package io.github.pho001.synaptik.extensions.workbench;

import io.github.pho001.synaptik.nn.model.ModelStructure;
import java.awt.Color;
import java.util.Arrays;
import java.util.Locale;
import java.util.Set;

enum NetworkBlockStyle {
    LAYER("Layer", 0x245B9A, 0x94C8FF),
    OP("Op", 0x855312, 0xF5C47C),
    FLOW("Flow", 0x67429A, 0xD4BAFF),
    INITIALIZER("Initializer", 0x4C5F70, 0xB9CCDD),
    GROUP("Group", 0x34716B, 0x8ED6C8);

    private static final Set<String> CONTROL = Set.of("Conditional", "If", "While", "Loop", "Scan", "Repeat");
    private static final Set<String> ONNX_LAYER_KINDS = Set.of("Conv", "ConvTranspose", "Gemm", "MaxPool", "AveragePool",
            "GlobalAveragePool", "GlobalMaxPool", "InstanceNormalization", "GroupNormalization", "HardSigmoid", "HardSwish");
    private static final Set<String> NATIVE_OP_KINDS = Set.of("sliceaxis", "scaleshift", "matmul", "residualadd");

    final String label;
    private final Color light;
    private final Color dark;

    NetworkBlockStyle(String label, int light, int dark) {
        this.label = label;
        this.light = new Color(light);
        this.dark = new Color(dark);
    }

    static NetworkBlockStyle of(ModelStructure structure) {
        if (structure == null) return null;
        if (structure.attributes().containsKey("onnxInitializer")) return INITIALIZER;
        String kind = structure.layer().kind();
        if (kind.equals("Group")) return GROUP;
        if (CONTROL.contains(kind)) return FLOW;
        if (structure.attributes().containsKey("onnxNode")) {
            return ONNX_LAYER_KINDS.contains(kind) || Arrays.stream(ModelLayerCatalog.values())
                    .anyMatch(entry -> entry.section() == ModelLayerCatalog.Section.LAYERS && entry.onnxOperator().equals(kind)) ? LAYER : OP;
        }
        String normalized = kind.toLowerCase(Locale.ROOT);
        return NATIVE_OP_KINDS.contains(normalized) || Arrays.stream(ModelLayerCatalog.values())
                .anyMatch(entry -> entry.section() == ModelLayerCatalog.Section.TENSOR_OPS
                        && entry.name().replace("_", "").equalsIgnoreCase(kind)) ? OP : LAYER;
    }

    static NetworkBlockStyle section(ModelLayerCatalog.Section section) {
        return switch (section) {
            case LAYERS -> LAYER;
            case TENSOR_OPS -> OP;
            case CONTROL_FLOW -> FLOW;
        };
    }

    Color accent(WorkbenchTheme theme) { return theme == WorkbenchTheme.TECHNICAL ? dark : light; }

    Color tint(WorkbenchTheme theme, double amount) {
        var accent = accent(theme);
        var base = theme.surface;
        return new Color(channel(base.getRed(), accent.getRed(), amount),
                channel(base.getGreen(), accent.getGreen(), amount),
                channel(base.getBlue(), accent.getBlue(), amount));
    }

    private static int channel(int base, int accent, double amount) {
        return (int) Math.round(base + (accent - base) * amount);
    }
}
