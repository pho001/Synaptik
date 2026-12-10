package io.github.pho001.synaptik.extensions.workbench.notebook;

import io.github.pho001.synaptik.extensions.workbench.ui.WorkbenchTheme;
import java.awt.Font;
import java.util.regex.Pattern;
import javax.swing.JTextPane;
import javax.swing.text.BadLocationException;
import javax.swing.text.SimpleAttributeSet;
import javax.swing.text.Style;
import javax.swing.text.StyleConstants;

@SuppressWarnings("serial")
final class NotebookOutput extends JTextPane {
    private static final String JAVA_NAME = "\\p{javaJavaIdentifierStart}\\p{javaJavaIdentifierPart}*";
    private static final Pattern VARIABLE = Pattern.compile("(?m)^" + JAVA_NAME + "(?= = )");
    private static final Pattern LABEL = Pattern.compile("(?m)^\\p{L}[\\p{L}\\p{M}\\p{N} ()/_-]{0,47}:(?=\\h)");
    private static final Pattern SUMMARY = Pattern.compile(
            "(?m)^(?:" + JAVA_NAME + " = )?(?:Model|Tensor|TensorDescriptor) · (.*)$");
    private static final String SHAPE = "Shape\\[[^\\]\\r\\n]*(?:\\]|$)";
    private static final Pattern DESCRIPTOR = Pattern.compile("(\\S+) (" + SHAPE + ")");
    private static final Pattern SHAPE_VALUE = Pattern.compile("(?m)^(?:" + JAVA_NAME + " = )?(" + SHAPE + ")$");

    private final Style plain = addStyle("output", null);
    private final Style variable = boldStyle("variable");
    private final Style dtype = boldStyle("dtype");
    private final Style shape = boldStyle("shape");

    NotebookOutput(boolean console) {
        setEditable(false);
        setFont(new Font(Font.MONOSPACED, Font.PLAIN, 13));
        StyleConstants.setFontFamily(plain, getFont().getFamily());
        StyleConstants.setFontSize(plain, getFont().getSize());
        WorkbenchTheme.style(this, theme -> {
            setBackground(console ? theme.console : theme.surface);
            setForeground(theme.text);
            setSelectionColor(theme.selection);
            setSelectedTextColor(theme.text);
            StyleConstants.setForeground(plain, theme.text);
            StyleConstants.setForeground(variable, theme.javaKeyword);
            StyleConstants.setForeground(dtype, theme.javaType);
            StyleConstants.setForeground(shape, theme.javaNumber);
        });
    }

    void append(String text) {
        var doc = getStyledDocument();
        int offset = doc.getLength();
        try {
            doc.insertString(offset, text, attributes(plain));
        } catch (BadLocationException error) {
            throw new IllegalStateException(error);
        }

        var names = VARIABLE.matcher(text);
        while (names.find()) mark(offset + names.start(), names.end() - names.start(), variable);

        var labels = LABEL.matcher(text);
        while (labels.find()) mark(offset + labels.start(), labels.end() - labels.start(), variable);

        var shapes = SHAPE_VALUE.matcher(text);
        while (shapes.find()) mark(offset + shapes.start(1), shapes.end(1) - shapes.start(1), shape);

        var summaries = SUMMARY.matcher(text);
        while (summaries.find()) {
            var descriptors = DESCRIPTOR.matcher(text).region(summaries.start(1), summaries.end(1));
            while (descriptors.find()) {
                mark(offset + descriptors.start(1), descriptors.end(1) - descriptors.start(1), dtype);
                mark(offset + descriptors.start(2), descriptors.end(2) - descriptors.start(2), shape);
            }
        }
    }

    @Override public boolean getScrollableTracksViewportWidth() {
        return true;
    }

    private Style boldStyle(String name) {
        var style = addStyle(name, plain);
        StyleConstants.setBold(style, true);
        return style;
    }

    private void mark(int offset, int length, Style style) {
        getStyledDocument().setCharacterAttributes(offset, length, attributes(style), true);
    }

    private static SimpleAttributeSet attributes(Style style) {
        var attributes = new SimpleAttributeSet();
        attributes.setResolveParent(style);
        return attributes;
    }
}
