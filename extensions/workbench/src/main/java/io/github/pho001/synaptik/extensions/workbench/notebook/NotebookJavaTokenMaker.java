package io.github.pho001.synaptik.extensions.workbench.notebook;

import java.util.Set;
import javax.swing.text.Segment;
import org.fife.ui.rsyntaxtextarea.Token;
import org.fife.ui.rsyntaxtextarea.modes.JavaTokenMaker;

final class NotebookJavaTokenMaker extends JavaTokenMaker {
    static final int TYPE_NAME = Token.DEFAULT_NUM_TOKEN_TYPES;
    static final int METHOD_NAME = TYPE_NAME + 1;
    static final int FUNCTION_NAME = METHOD_NAME + 1;
    static final int CONSTANT_NAME = FUNCTION_NAME + 1;
    private static final Set<String> BEFORE_TYPE = Set.of(
            "class", "interface", "enum", "record", "extends", "implements", "permits", "instanceof");

    @Override public Token getTokenList(Segment text, int startType, int startOffset) {
        var first = super.getTokenList(text, startType, startOffset);
        Token beforePrevious = null;
        Token previous = null;
        boolean afterNew = false;
        for (Token token = first; token != null && token.isPaintable(); token = token.getNextToken()) {
            if (token.isCommentOrWhitespace()) continue;
            if (token.getType() == Token.FUNCTION) {
                // The Java lexer uses this token type for built-in class names.
                token.setType(TYPE_NAME);
            } else if (isName(token)) {
                var next = token.getNextToken();
                while (next != null && next.isCommentOrWhitespace()) next = next.getNextToken();
                token.setType(nameType(token, previous, beforePrevious, next, afterNew));
            } else if (!is(token, '.')) {
                afterNew = token.is(Token.RESERVED_WORD, "new");
            }
            beforePrevious = previous;
            previous = token;
        }
        return first;
    }

    // shortcut: infer names on the current line, use compiler symbols if semantic highlighting is needed.
    private static int nameType(Token token, Token previous, Token beforePrevious, Token next, boolean afterNew) {
        if (afterNew && !is(next, '.') || previous != null && previous.getType() == Token.RESERVED_WORD
                && BEFORE_TYPE.contains(previous.getLexeme())) return TYPE_NAME;

        boolean capitalized = Character.isUpperCase(token.charAt(0));
        if (is(previous, ':') && is(beforePrevious, ':')) return METHOD_NAME;
        if (is(next, '(')) {
            if (is(previous, '.')) return METHOD_NAME;
            return capitalized ? TYPE_NAME : FUNCTION_NAME;
        }
        if (!capitalized) return Token.IDENTIFIER;
        String name = token.getLexeme();
        if (name.length() > 1 && name.codePoints().noneMatch(Character::isLowerCase)
                && (name.indexOf('_') >= 0 || !isName(next) && !is(next, '.') && !is(next, '[')))
            return CONSTANT_NAME;
        return TYPE_NAME;
    }

    private static boolean isName(Token token) {
        return token != null && token.isIdentifier() && Character.isJavaIdentifierStart(token.charAt(0));
    }

    private static boolean is(Token token, char value) {
        return token != null && token.isPaintable() && token.isSingleChar(value);
    }
}
