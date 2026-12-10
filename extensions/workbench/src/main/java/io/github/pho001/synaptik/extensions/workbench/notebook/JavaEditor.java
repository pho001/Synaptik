package io.github.pho001.synaptik.extensions.workbench.notebook;

import io.github.pho001.synaptik.extensions.workbench.ui.WorkbenchTheme;
import java.awt.Font;
import org.fife.ui.rsyntaxtextarea.RSyntaxDocument;
import org.fife.ui.rsyntaxtextarea.RSyntaxTextArea;
import org.fife.ui.rsyntaxtextarea.Style;
import org.fife.ui.rsyntaxtextarea.SyntaxScheme;
import org.fife.ui.rsyntaxtextarea.Token;

@SuppressWarnings("serial")
final class JavaEditor extends RSyntaxTextArea {
    JavaEditor(String source, int rows, int columns) {
        super(source, rows, columns);
        applySyntaxColors(WorkbenchTheme.current());
        ((RSyntaxDocument) getDocument()).setSyntaxStyle(new NotebookJavaTokenMaker());
        setAutoIndentEnabled(false);
        setCloseCurlyBraces(false);
        setInsertPairedCharacters(false);
        setHighlightCurrentLine(false);
        setBracketMatchingEnabled(false);
        setHyperlinksEnabled(false);
        setUseSelectedTextColor(true);
        getCaret().setVisible(false);
    }

    @Override public void removeNotify() {
        // Stop the caret timer even if this editor is removed without a focus-lost event.
        getCaret().setVisible(false);
        super.removeNotify();
    }

    void applySyntaxColors(WorkbenchTheme theme) {
        var scheme = new SyntaxScheme(false);
        scheme.setStyles(new Style[NotebookJavaTokenMaker.CONSTANT_NAME + 1]);
        var plain = getFont();
        var bold = plain.deriveFont(Font.BOLD);
        var italic = plain.deriveFont(Font.ITALIC);
        for (int type = 0; type < scheme.getStyleCount(); type++) {
            var style = switch (type) {
                case Token.RESERVED_WORD, Token.RESERVED_WORD_2, Token.DATA_TYPE, Token.ANNOTATION ->
                        new Style(theme.javaKeyword, null, bold);
                case Token.LITERAL_STRING_DOUBLE_QUOTE, Token.LITERAL_CHAR, Token.LITERAL_BACKQUOTE,
                     Token.ERROR_STRING_DOUBLE, Token.ERROR_CHAR -> new Style(theme.javaString, null, plain);
                case Token.LITERAL_NUMBER_DECIMAL_INT, Token.LITERAL_NUMBER_FLOAT, Token.LITERAL_NUMBER_HEXADECIMAL,
                     Token.LITERAL_BOOLEAN, Token.ERROR_NUMBER_FORMAT -> new Style(theme.javaNumber, null, plain);
                case Token.COMMENT_EOL, Token.COMMENT_MULTILINE, Token.COMMENT_DOCUMENTATION,
                     Token.COMMENT_KEYWORD, Token.COMMENT_MARKUP -> new Style(theme.javaComment, null, italic);
                case NotebookJavaTokenMaker.TYPE_NAME -> new Style(theme.javaType, null, bold);
                case NotebookJavaTokenMaker.METHOD_NAME -> new Style(theme.javaCall, null, plain, true);
                case NotebookJavaTokenMaker.FUNCTION_NAME -> new Style(theme.javaCall, null, bold, true);
                case NotebookJavaTokenMaker.CONSTANT_NAME -> new Style(theme.javaConstant, null, italic);
                default -> new Style(theme.text, null, plain);
            };
            scheme.setStyle(type, style);
        }
        setSyntaxScheme(scheme);
    }
}
