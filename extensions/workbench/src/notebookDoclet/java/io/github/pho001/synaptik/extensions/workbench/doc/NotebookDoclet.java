package io.github.pho001.synaptik.extensions.workbench.doc;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import java.util.TreeMap;
import java.util.stream.Collectors;
import javax.lang.model.element.ExecutableElement;
import javax.lang.model.util.ElementFilter;
import jdk.javadoc.doclet.DocletEnvironment;
import jdk.javadoc.doclet.StandardDoclet;

/** Builds the Workbench's offline index of method summaries. */
public final class NotebookDoclet extends StandardDoclet {
    private Path output;

    @Override public Set<? extends Option> getSupportedOptions() {
        var options = new LinkedHashSet<Option>(super.getSupportedOptions());
        options.add(new Option() {
            @Override public int getArgumentCount() { return 1; }
            @Override public String getDescription() { return "Write the Workbench's Javadoc summary index"; }
            @Override public Kind getKind() { return Kind.STANDARD; }
            @Override public List<String> getNames() { return List.of("--index-output"); }
            @Override public String getParameters() { return "<file>"; }
            @Override public boolean process(String option, List<String> arguments) {
                output = Path.of(arguments.getFirst());
                return true;
            }
        });
        return options;
    }

    @Override public boolean run(DocletEnvironment environment) {
        var summaries = new TreeMap<String, String>();
        for (var type : ElementFilter.typesIn(environment.getIncludedElements())) {
            for (var member : type.getEnclosedElements()) {
                if (!(member instanceof ExecutableElement method) || !environment.isIncluded(method)) continue;
                var doc = environment.getDocTrees().getDocCommentTree(method);
                if (doc == null) continue;
                String summary = doc.getFirstSentence().stream().map(Object::toString)
                        .collect(Collectors.joining()).replaceAll("\\s+", " ").strip();
                if (!summary.isEmpty()) summaries.put(type.getQualifiedName() + "#" + method, summary);
            }
        }
        if (output == null) throw new IllegalStateException("--index-output is required");
        try {
            Files.createDirectories(output.getParent());
            try (var writer = Files.newBufferedWriter(output)) {
                for (var entry : summaries.entrySet()) {
                    writer.write(entry.getKey() + "\t" + entry.getValue());
                    writer.newLine();
                }
            }
        } catch (IOException error) {
            throw new UncheckedIOException(error);
        }
        return true;
    }
}
