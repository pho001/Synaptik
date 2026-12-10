package io.github.pho001.synaptik.extensions.workbench.ui;

import com.formdev.flatlaf.FlatDarkLaf;
import com.formdev.flatlaf.FlatLaf;
import com.formdev.flatlaf.FlatLightLaf;
import java.awt.Color;
import java.awt.Component;
import java.awt.Container;
import java.awt.Font;
import java.util.HexFormat;
import java.util.Map;
import javax.swing.JComponent;
import javax.swing.SwingUtilities;
import javax.swing.UIManager;

import static java.util.Map.entry;

public enum WorkbenchTheme {
    // Workspace, surface, chart, code, console, text, muted, rule, accent, selection.
    // Java keywords, strings, numbers, comments, types, calls, constants.
    CLEAN("Clean", 16, 0xEBF1F4, 0xFFFFFF, 0xF5F8FA, 0xF2F6F9, 0xEEF6F5,
            0x192F40, 0x4C6475, 0xCBD9E1, 0x006E65, 0xDCEFEA,
            0x00246F, 0x783100, 0x303D50, 0x3E4955, 0x00473A, 0x47217F, 0x6C164C),
    TECHNICAL("Technical", 6, 0x0D151D, 0x161F29, 0x111B25, 0x0E1822, 0x101D26,
            0xE2EDF5, 0xA1B5C4, 0x354858, 0x72D7E1, 0x224650,
            0x9DD2FF, 0xFFD27F, 0xFACDEA, 0xB6C5D2, 0x9EE4DF, 0xDED0FF, 0xFFC4D5),
    PAPER("Paper", 18, 0xEEE6DB, 0xFFF9F1, 0xFCF3E7, 0xFAF2E6, 0xF5EBDE,
            0x392D2B, 0x69574E, 0xDECFC0, 0x924531, 0xF2DED1,
            0x173064, 0x733000, 0x402951, 0x4C403A, 0x164738, 0x482565, 0x69233D);

    private static WorkbenchTheme current = CLEAN;

    final String label;
    public final int radius;
    public final Color workspace;
    public final Color surface;
    public final Color chart;
    public final Color code;
    public final Color console;
    public final Color text;
    public final Color muted;
    public final Color rule;
    public final Color accent;
    public final Color selection;
    public final Color error;
    public final Color javaKeyword;
    public final Color javaString;
    public final Color javaNumber;
    public final Color javaComment;
    public final Color javaType;
    public final Color javaCall;
    public final Color javaConstant;

    WorkbenchTheme(String label, int radius, int workspace, int surface, int chart, int code,
                   int console, int text, int muted, int rule, int accent, int selection,
                   int javaKeyword, int javaString, int javaNumber, int javaComment,
                   int javaType, int javaCall, int javaConstant) {
        this.label = label;
        this.radius = radius;
        this.workspace = new Color(workspace);
        this.surface = new Color(surface);
        this.chart = new Color(chart);
        this.code = new Color(code);
        this.console = new Color(console);
        this.text = new Color(text);
        this.muted = new Color(muted);
        this.rule = new Color(rule);
        this.accent = new Color(accent);
        this.selection = new Color(selection);
        this.error = new Color(label.equals("Technical") ? 0xFFA3AC : 0x9F2233);
        this.javaKeyword = new Color(javaKeyword);
        this.javaString = new Color(javaString);
        this.javaNumber = new Color(javaNumber);
        this.javaComment = new Color(javaComment);
        this.javaType = new Color(javaType);
        this.javaCall = new Color(javaCall);
        this.javaConstant = new Color(javaConstant);
    }

    public static WorkbenchTheme current() { return current; }

    public void install() {
        FlatLaf look = this == TECHNICAL ? new FlatDarkLaf() : new FlatLightLaf();
        look.setExtraDefaults(Map.ofEntries(
                entry("@background", hex(surface)),
                entry("@foreground", hex(text)),
                entry("@accentColor", hex(accent)),
                entry("Panel.background", hex(surface)),
                entry("Label.foreground", hex(text)),
                entry("Component.borderColor", hex(rule)),
                entry("Component.arc", Integer.toString(radius)),
                entry("Button.arc", Integer.toString(radius)),
                entry("Button.borderColor", hex(rule)),
                entry("ToggleButton.selectedBackground", hex(selection)),
                entry("ToggleButton.selectedForeground", hex(text)),
                entry("TextComponent.arc", "8"),
                entry("List.selectionBackground", hex(selection)),
                entry("List.selectionForeground", hex(text)),
                entry("List.selectionInactiveBackground", hex(selection)),
                entry("List.selectionInactiveForeground", hex(text)),
                entry("SplitPane.background", hex(workspace)),
                entry("ScrollBar.width", "10"),
                entry("ScrollBar.thumbArc", "999")));
        if (!FlatLaf.setup(look)) throw new IllegalStateException("Could not load Workbench style " + label);
        current = this;
    }

    public void applyTo(JComponent root) {
        if (this == current) return;
        install();
        SwingUtilities.updateComponentTreeUI(root);
        refresh(root);
        root.revalidate();
        root.repaint();
    }

    public static void style(JComponent component, Styling styling) {
        component.putClientProperty(Styling.class, styling);
        styling.apply(current);
    }

    public static void heading(JComponent component, float size) {
        style(component, theme -> component.setFont(theme == PAPER
                ? new Font(Font.SERIF, Font.BOLD, Math.round(size))
                : UIManager.getFont("Label.font").deriveFont(Font.BOLD, size)));
    }

    private static void refresh(Component component) {
        if (component instanceof JComponent swing && swing.getClientProperty(Styling.class) instanceof Styling styling)
            styling.apply(current);
        if (component instanceof Container container)
            for (var child : container.getComponents()) refresh(child);
    }

    private static String hex(Color color) {
        return "#" + HexFormat.of().toHexDigits(color.getRGB() & 0xFFFFFF, 6);
    }

    @Override public String toString() { return label; }

    @FunctionalInterface
    public interface Styling { void apply(WorkbenchTheme theme); }
}
