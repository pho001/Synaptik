package io.github.pho001.synaptik.extensions.workbench.ui.graph;

import io.github.pho001.synaptik.extensions.workbench.ui.WorkbenchTheme;
import java.awt.Color;

public enum NetworkBlockStyle {
    LAYER("Layer", 0x245B9A, 0x94C8FF),
    OP("Op", 0x855312, 0xF5C47C),
    FLOW("Flow", 0x67429A, 0xD4BAFF),
    INITIALIZER("Initializer", 0x4C5F70, 0xB9CCDD),
    GROUP("Group", 0x34716B, 0x8ED6C8);

    public final String label;
    private final Color light;
    private final Color dark;

    NetworkBlockStyle(String label, int light, int dark) {
        this.label = label;
        this.light = new Color(light);
        this.dark = new Color(dark);
    }

    public Color accent(WorkbenchTheme theme) { return theme == WorkbenchTheme.TECHNICAL ? dark : light; }

    public Color tint(WorkbenchTheme theme, double amount) {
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
