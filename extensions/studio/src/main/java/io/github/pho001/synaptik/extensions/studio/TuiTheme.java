package io.github.pho001.synaptik.extensions.studio;

import java.util.Map;
import java.util.Locale;
import java.util.concurrent.ConcurrentHashMap;
import org.jline.terminal.Terminal;
import org.jline.utils.AttributedString;
import org.jline.utils.AttributedStyle;
import org.jline.utils.InfoCmp.Capability;
import org.jline.utils.WCWidth;
import org.jline.utils.AttributedCharSequence.ForceMode;

/** Semantic theme roles with Midnight defaults and terminal-capability-aware ANSI encoding. */
final class TuiTheme {
    enum Role { BACKGROUND, SURFACE, TEXT, MUTED, BORDER, ACCENT, SELECTED, HEADER, STATUS, SUCCESS, WARNING, ERROR,
        NETWORK, CONDITIONAL, LOOP, SCAN, MODEL_FILE, TRAINING_SNAPSHOT, TRAINING_DATA }
    enum Preset {
        MIDNIGHT(0x11111c, 0x191927, 0xe7e8f2, 0xa0a1b6, 0x45435d, 0xb6a4ff, 0x393054),
        GRAPHITE(0x15191e, 0x20262d, 0xe6edf3, 0x9eabb8, 0x455361, 0x72d6e8, 0x244653),
        PAPER(0xf5f3ef, 0xfffefa, 0x292735, 0x676271, 0xb2aaba, 0x6341a2, 0xe5daf5),
        CONTRAST(0x000000, 0x000000, 0xffffff, 0xdddddd, 0xffffff, 0x00ffff, 0x003f62);

        private final int background, surface, text, muted, border, accent, selected;
        Preset(int background, int surface, int text, int muted, int border, int accent, int selected) {
            this.background = background; this.surface = surface; this.text = text; this.muted = muted;
            this.border = border; this.accent = accent; this.selected = selected;
        }
        AttributedStyle style(Role role) {
            var normal = AttributedStyle.DEFAULT.foregroundRgb(text).backgroundRgb(surface);
            return switch (role) {
                case BACKGROUND -> normal.backgroundRgb(background);
                case SURFACE, TEXT -> normal;
                case MUTED -> normal.foregroundRgb(muted);
                case BORDER -> normal.foregroundRgb(border);
                case ACCENT -> normal.foregroundRgb(accent).bold();
                case SELECTED -> normal.backgroundRgb(selected).bold();
                case HEADER -> normal.foregroundRgb(accent).backgroundRgb(background).bold();
                case STATUS -> normal.foregroundRgb(muted).backgroundRgb(background);
                case SUCCESS -> normal.foregroundRgb(this == PAPER ? 0x176941 : 0x80d5a4);
                case WARNING -> normal.foregroundRgb(this == PAPER ? 0x875600 : 0xe6c17a);
                case ERROR -> normal.foregroundRgb(this == PAPER ? 0xa32138 : 0xff929f).bold();
                case NETWORK -> normal.foregroundRgb(this == PAPER ? 0x1e4d8a : 0x87baff);
                case CONDITIONAL -> normal.foregroundRgb(this == PAPER ? 0x815200 : 0xedc97d);
                case LOOP -> normal.foregroundRgb(this == PAPER ? 0x176941 : 0x88d2b0);
                case SCAN -> normal.foregroundRgb(this == PAPER ? 0x6341a2 : 0xbaadff);
                case MODEL_FILE -> normal.foregroundRgb(this == PAPER ? 0x205183 : 0x9dccff).bold();
                case TRAINING_SNAPSHOT -> normal.foregroundRgb(this == PAPER ? 0x785100 : 0xffd481).bold();
                case TRAINING_DATA -> normal.foregroundRgb(this == PAPER ? 0x176941 : 0x80d5a4).bold();
            };
        }
        String label() { return name().charAt(0) + name().substring(1).toLowerCase(Locale.ROOT); }
        String description() {
            return switch (this) {
                case MIDNIGHT -> "Dark violet"; case GRAPHITE -> "Dark slate / cyan";
                case PAPER -> "Light background"; case CONTRAST -> "High contrast";
            };
        }
    }

    private static Preset active = configured(System.getenv());
    static final AttributedString EMPTY = new AttributedString("");
    private static final Map<AnsiKey, AnsiStyle> ANSI_STYLES = new ConcurrentHashMap<>();
    private record AnsiKey(AttributedStyle style, int colors) {}
    private record AnsiStyle(String prefix, String suffix) {}

    static Preset current() { return active; }
    /** UI-thread appearance state; symbolic/model state and run owners never depend on it. */
    static void select(Preset preset) {
        if (active != java.util.Objects.requireNonNull(preset, "preset")) {
            active = preset;
            ANSI_STYLES.clear();
        }
    }
    static AttributedStyle style(Role role) { return active.style(role); }
    static AttributedStyle selected(Role role) { return style(role).backgroundRgb(active.selected).bold(); }
    static String name() { return active.label(); }
    static AttributedStyle graphHeader(MermaidCard.Kind kind) {
        if (active == Preset.CONTRAST) return style(Role.HEADER).inverse();
        boolean light = active == Preset.PAPER;
        int foreground = switch (kind) {
            case LAYER -> light ? 0x1e4d8a : 0x9dccff;
            case ACTIVATION -> light ? 0x8f3024 : 0xffb2a8;
            case POOL -> light ? 0x23643a : 0xabdfac;
            case NORMALIZATION -> light ? 0x146a57 : 0x9ee2d0;
            case SHAPE -> light ? 0x795237 : 0xdcc0ad;
            case TENSOR -> light ? 0x653d8b : 0xdbc1ff;
            case CONTROL -> light ? 0x7a570d : 0xefd399;
            case IO -> light ? 0x495568 : 0xc8d5e5;
        };
        int background = switch (kind) {
            case LAYER -> light ? 0xe4edfa : 0x203750;
            case ACTIVATION -> light ? 0xfae4df : 0x452725;
            case POOL -> light ? 0xe4f2e5 : 0x24432d;
            case NORMALIZATION -> light ? 0xe1f2ed : 0x1e403b;
            case SHAPE -> light ? 0xf3e9df : 0x403126;
            case TENSOR -> light ? 0xede2f9 : 0x3a2b4a;
            case CONTROL -> light ? 0xfbf0d4 : 0x443716;
            case IO -> light ? 0xe9edf3 : 0x2b3440;
        };
        return AttributedStyle.DEFAULT.foregroundRgb(foreground).backgroundRgb(background).bold();
    }
    static AttributedStyle scopeSurface(Role role) {
        if (active == Preset.CONTRAST) return style(Role.TEXT);
        boolean light = active == Preset.PAPER;
        int tint = switch (role) {
            case NETWORK -> light ? 0xe8f0fc : 0x182235;
            case CONDITIONAL -> light ? 0xfff1d7 : 0x302719;
            case LOOP -> light ? 0xe4f4e9 : 0x183027;
            case SCAN -> light ? 0xeee7fc : 0x292139;
            default -> throw new IllegalArgumentException("Not a structure scope: " + role);
        };
        return style(Role.TEXT).backgroundRgb(tint);
    }
    static Preset configured(Map<String, String> environment) {
        String value = environment.getOrDefault("SYNAPTIK_THEME", "midnight");
        try { return Preset.valueOf(value.trim().toUpperCase(Locale.ROOT)); }
        catch (IllegalArgumentException invalid) { return Preset.MIDNIGHT; }
    }

    private TuiTheme() {}

    static boolean colorEnabled(Terminal terminal, Map<String, String> environment) {
        return colorDepth(terminal, environment) > 0;
    }

    static int colorDepth(Terminal terminal, Map<String, String> environment) {
        if (environment.containsKey("NO_COLOR")) return 0;
        Integer colors = terminal.getNumericCapability(Capability.max_colors);
        if (colors == null || colors < 8) return 0;
        String colorTerm = environment.getOrDefault("COLORTERM", "");
        if (colorTerm.equalsIgnoreCase("truecolor") || colorTerm.equalsIgnoreCase("24bit"))
            return org.jline.utils.AttributedCharSequence.TRUE_COLORS;
        return colors;
    }

    /** JLine 4.5 substitutes box characters even without ACS; encode styles, never the text payload. */
    static String ansi(AttributedString text) {
        return ansi(text, org.jline.utils.AttributedCharSequence.TRUE_COLORS);
    }

    static String ansi(AttributedString text, int colors) {
        if (colors <= 0) return text.toString();
        if (text.isEmpty()) return "";
        if (text.runLimit(0) == text.length() && text.styleAt(0).equals(AttributedStyle.DEFAULT))
            return text.toString();
        var result = new StringBuilder(text.length() + 32);
        for (int start = 0; start < text.length();) {
            int end = text.runLimit(start);
            AnsiStyle style = ANSI_STYLES.computeIfAbsent(new AnsiKey(text.styleAt(start), colors), TuiTheme::ansiStyle);
            result.append(style.prefix()).append(text, start, end).append(style.suffix());
            start = end;
        }
        return result.toString();
    }

    private static AnsiStyle ansiStyle(AnsiKey key) {
        AttributedStyle style = key.style();
        if (key.colors() <= 16) {
            boolean graphHeader = false;
            for (var kind : MermaidCard.Kind.values()) {
                if (style.equals(graphHeader(kind))) { style = basicGraphHeader(kind); graphHeader = true; break; }
            }
            if (!graphHeader) for (Role role : Role.values()) {
                if (style.equals(active.style(role))) { style = basicStyle(role); break; }
                if ((role == Role.MODEL_FILE || role == Role.TRAINING_SNAPSHOT || role == Role.TRAINING_DATA)
                        && style.equals(selected(role))) {
                    style = basicStyle(role).underline();
                    break;
                }
            }
        }
        String marker = new AttributedString(" ", style).toAnsi(key.colors(), ForceMode.None);
        int space = marker.indexOf(' ');
        return new AnsiStyle(marker.substring(0, space), marker.substring(space + 1));
    }

    private static AttributedStyle basicGraphHeader(MermaidCard.Kind kind) {
        if (active == Preset.CONTRAST) return AttributedStyle.DEFAULT
                .foreground(AttributedStyle.BLACK).background(AttributedStyle.CYAN).bold();
        int foreground = switch (kind) {
            case LAYER -> active == Preset.PAPER ? AttributedStyle.BLUE : AttributedStyle.CYAN;
            case ACTIVATION -> AttributedStyle.RED;
            case POOL -> AttributedStyle.GREEN;
            case NORMALIZATION -> AttributedStyle.CYAN;
            case SHAPE, CONTROL -> AttributedStyle.YELLOW;
            case TENSOR -> AttributedStyle.MAGENTA;
            case IO -> active == Preset.PAPER ? AttributedStyle.BLACK : AttributedStyle.WHITE;
        };
        return AttributedStyle.DEFAULT.foreground(foreground)
                .background(active == Preset.PAPER ? AttributedStyle.WHITE : AttributedStyle.BLACK).bold();
    }

    private static AttributedStyle basicStyle(Role role) {
        boolean light = active == Preset.PAPER;
        var normal = AttributedStyle.DEFAULT.foreground(light ? AttributedStyle.BLACK : AttributedStyle.WHITE)
                .background(light ? AttributedStyle.WHITE : AttributedStyle.BLACK);
        return switch (role) {
            case BACKGROUND, SURFACE, TEXT, MUTED, BORDER, STATUS -> normal;
            case HEADER -> normal.foreground(AttributedStyle.WHITE).background(AttributedStyle.BLUE).bold();
            case SELECTED -> normal.foreground(AttributedStyle.BLACK).background(AttributedStyle.CYAN).bold();
            case ACCENT -> normal.foreground(light ? AttributedStyle.BLUE : AttributedStyle.CYAN).bold();
            case SUCCESS -> normal.foreground(AttributedStyle.GREEN);
            case WARNING -> normal.foreground(light ? AttributedStyle.MAGENTA : AttributedStyle.YELLOW);
            case ERROR -> normal.foreground(AttributedStyle.RED).bold();
            case NETWORK -> normal.foreground(light ? AttributedStyle.BLUE : AttributedStyle.CYAN);
            case CONDITIONAL -> normal.foreground(light ? AttributedStyle.MAGENTA : AttributedStyle.YELLOW);
            case LOOP -> normal.foreground(AttributedStyle.GREEN);
            case SCAN -> normal.foreground(AttributedStyle.MAGENTA);
            case MODEL_FILE -> normal.foreground(light ? AttributedStyle.BLUE : AttributedStyle.CYAN).bold();
            case TRAINING_SNAPSHOT -> normal.foreground(light ? AttributedStyle.MAGENTA : AttributedStyle.YELLOW).bold();
            case TRAINING_DATA -> normal.foreground(AttributedStyle.GREEN).bold();
        };
    }

    static AttributedString content(String text, int columns, boolean heading, boolean selected) {
        if (selected) return new AttributedString(pad(text, columns), style(Role.SELECTED));
        if (heading) return new AttributedString(pad(text, columns), style(Role.HEADER));
        if (failure(text)) return new AttributedString(pad(text, columns), style(Role.ERROR));
        return new AttributedString(pad(text, columns), style(Role.TEXT));
    }

    static AttributedString status(String text, int columns) {
        AttributedStyle style = failure(text) ? style(Role.ERROR)
                : text.startsWith("Saved ") ? style(Role.SUCCESS) : style(Role.STATUS);
        return new AttributedString(pad(text, columns), style);
    }

    static AttributedStyle keyStyle(String key, String label) {
        if (key.equals("F1") || label.startsWith("pause")) return style(Role.WARNING).bold();
        if (label.startsWith("stop") || label.contains("quit")) return style(Role.ERROR);
        if (key.equals("Enter") || label.startsWith("start") || label.startsWith("continue") || label.startsWith("resume"))
            return style(Role.SUCCESS).bold();
        return style(Role.ACCENT);
    }

    private static boolean failure(String text) {
        return text.startsWith("Failure:") || text.startsWith("Error:") || text.startsWith("Save failed")
                || text.startsWith("Inspection failed") || text.startsWith("Failed ");
    }

    static int cells(String text) {
        int result = 0;
        for (int i = 0; i < text.length();) {
            int code = text.codePointAt(i);
            result += Math.max(0, WCWidth.wcwidth(code));
            i += Character.charCount(code);
        }
        return result;
    }

    private static String pad(String text, int columns) {
        int missing = columns - cells(text);
        if (missing <= 0) return text;
        var result = new StringBuilder(text.length() + missing).append(text);
        for (int i = 0; i < missing; i++) result.append(' ');
        return result.toString();
    }
}
