package io.github.pho001.synaptik.extensions.workbench.notebook;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.text.BreakIterator;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.function.Supplier;
import java.util.stream.Collectors;
import javax.lang.model.element.ElementKind;
import javax.lang.model.element.ExecutableElement;
import javax.lang.model.element.TypeElement;
import jdk.jshell.SourceCodeAnalysis;

record MethodDocumentation(String signature, String summary) {
    private static final Map<String, String> SYNAPTIK_JAVADOC = loadIndex();

    static List<MethodDocumentation> forCompletion(SourceCodeAnalysis analysis, String input, int cursor,
                                                    String continuation) {
        int paren = continuation.indexOf('(');
        if (paren < 0) return List.of();
        String methodName = continuation.substring(0, paren);
        List<Candidate> candidates = analysis.completionSuggestions(input, cursor, (state, suggestions) -> {
            var matches = new ArrayList<Candidate>();
            for (var suggestion : suggestions) {
                if (!(suggestion.element() instanceof ExecutableElement method)
                        || !(method.getEnclosingElement() instanceof TypeElement owner)) continue;
                boolean constructor = method.getKind() == ElementKind.CONSTRUCTOR;
                var name = constructor ? owner.getSimpleName() : method.getSimpleName();
                if (name.contentEquals(methodName)) {
                    String signature = constructor ? method.toString() : owner.getSimpleName() + "." + method;
                    matches.add(new Candidate(owner.getQualifiedName() + "#" + method, signature, suggestion.documentation()));
                }
            }
            return matches.stream().distinct().limit(4).toList();
        });
        return candidates.stream().map(candidate -> {
            String doc = SYNAPTIK_JAVADOC.get(candidate.key());
            if (doc == null && !candidate.key().startsWith("io.github.pho001.synaptik."))
                doc = candidate.jdkJavadoc().get();
            return new MethodDocumentation(candidate.signature(), summary(doc));
        }).distinct().toList();
    }

    private static String summary(String javadoc) {
        if (javadoc == null) return "";
        String text = javadoc.lines().takeWhile(line -> !line.stripLeading().startsWith("@"))
                .collect(Collectors.joining(" "))
                .replaceAll("\\{@(?:code|literal)\\s+([^}]+)}", "$1")
                .replaceAll("\\{@link(?:plain)?\\s+(\\S+?)\\s+([^}]+)}", "$2")
                .replaceAll("\\{@link(?:plain)?\\s+([^}]+)}", "$1")
                .replaceAll("\\{@return\\s+([^}]+)}", "Returns $1.")
                .replaceAll("\\{@summary\\s+([^}]+)}", "$1")
                .replaceAll("\\{@[^}]*}", "")
                .replaceAll("</?(?:p|a|em|i|b|strong|code|tt|pre|span|ul|ol|li|br|div)\\b[^>]*>", " ")
                .replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&").replace("&nbsp;", " ")
                .replaceAll("\\s+", " ").strip();
        var sentences = BreakIterator.getSentenceInstance(Locale.ENGLISH);
        sentences.setText(text);
        int end = sentences.next();
        return end < 0 ? text : text.substring(0, end).stripTrailing();
    }

    private static Map<String, String> loadIndex() {
        var input = MethodDocumentation.class.getResourceAsStream("/notebook-javadoc.tsv");
        if (input == null) return Map.of();
        try (var reader = new BufferedReader(new InputStreamReader(input, StandardCharsets.UTF_8))) {
            var summaries = new HashMap<String, String>();
            for (String line; (line = reader.readLine()) != null; ) {
                int tab = line.indexOf('\t');
                if (tab > 0) summaries.put(line.substring(0, tab), line.substring(tab + 1));
            }
            return Map.copyOf(summaries);
        } catch (IOException error) {
            return Map.of();
        }
    }

    private record Candidate(String key, String signature, Supplier<String> jdkJavadoc) {}
}
