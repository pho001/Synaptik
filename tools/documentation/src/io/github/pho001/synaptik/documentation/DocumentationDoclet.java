package io.github.pho001.synaptik.documentation;

import com.sun.source.doctree.DocCommentTree;
import com.sun.source.doctree.DocTree;
import com.sun.source.doctree.ParamTree;
import com.sun.source.doctree.ReturnTree;
import com.sun.source.doctree.SnippetTree;
import com.sun.source.util.DocTreeScanner;
import com.sun.source.tree.MethodTree;
import jdk.javadoc.doclet.Doclet;
import jdk.javadoc.doclet.DocletEnvironment;
import jdk.javadoc.doclet.StandardDoclet;
import javax.lang.model.element.Element;
import javax.lang.model.element.ElementKind;
import javax.lang.model.element.ExecutableElement;
import javax.lang.model.element.Modifier;
import javax.lang.model.element.Parameterizable;
import javax.lang.model.element.TypeElement;
import javax.lang.model.type.TypeKind;
import javax.lang.model.util.Elements;
import javax.lang.model.type.TypeMirror;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;

/** Standard Javadoc output plus a semantic inventory of authored supported public API documentation. */
public final class DocumentationDoclet extends StandardDoclet {
    private Path report;
    private final List<String> issues = new ArrayList<>();
    private final List<String> inventory = new ArrayList<>();
    private DocletEnvironment environment;

    @Override public Set<? extends Doclet.Option> getSupportedOptions() {
        var options = new LinkedHashSet<Doclet.Option>(super.getSupportedOptions());
        options.add(new Doclet.Option() {
            @Override public int getArgumentCount() { return 1; }
            @Override public String getDescription() { return "Write the public API documentation inventory"; }
            @Override public Kind getKind() { return Kind.STANDARD; }
            @Override public List<String> getNames() { return List.of("--coverage-report"); }
            @Override public String getParameters() { return "<file>"; }
            @Override public boolean process(String option, List<String> arguments) {
                report = Path.of(arguments.getFirst());
                return true;
            }
        });
        return options;
    }

    @Override public boolean run(DocletEnvironment environment) {
        this.environment = environment;
        Set<String> visited = new HashSet<>();
        for (Element element : environment.getIncludedElements()) {
            if (element instanceof TypeElement type) inspectType(type, visited);
        }
        boolean generated = super.run(environment);
        if (report == null) throw new IllegalStateException("--coverage-report must be specified");
        String content = "{\n  \"schema\":1,\n  \"authored_api\":" + inventory.size()
                + ",\n  \"issues\":[" + String.join(",", issues) + "],\n  \"inventory\":["
                + String.join(",", inventory) + "]\n}\n";
        try {
            Files.createDirectories(report.getParent());
            Files.writeString(report, content, StandardCharsets.UTF_8);
        } catch (IOException failure) { throw new UncheckedIOException(failure); }
        return generated;
    }

    private void inspectType(TypeElement type, Set<String> visited) {
        String name = type.getQualifiedName().toString();
        if (!visited.add(name) || name.contains(".internal.") || !visible(type)) return;
        DocCommentTree ownerDoc = documentation(type);
        inspect(type, ownerDoc, null);
        for (Element element : type.getEnclosedElements()) {
            if (element instanceof TypeElement nested) inspectType(nested, visited);
            else if (visible(element) && environment.getElementUtils().getOrigin(element) == Elements.Origin.EXPLICIT
                    && authored(element)
                    && (element.getKind() == ElementKind.METHOD || element.getKind() == ElementKind.CONSTRUCTOR
                    || element.getKind() == ElementKind.FIELD || element.getKind() == ElementKind.ENUM_CONSTANT)) {
                DocCommentTree memberDoc = documentation(element);
                inspect(element, memberDoc == null && canonicalRecordConstructor(element) ? ownerDoc : memberDoc, ownerDoc);
            }
        }
    }

    private void inspect(Element element, DocCommentTree doc, DocCommentTree ownerDoc) {
        String id = element instanceof TypeElement type ? type.getQualifiedName().toString()
                : ((TypeElement) element.getEnclosingElement()).getQualifiedName() + "#" + element;
        List<DocumentationSource> sources = documentationSources(element, doc);
        List<String> missing = new ArrayList<>();
        if (sources.stream().noneMatch(source -> !source.comment().getFullBody().isEmpty())) missing.add("description");
        Set<String> documented = documentedParameters(element, sources);
        if (element instanceof Parameterizable generic) {
            generic.getTypeParameters().forEach(parameter -> {
                String name = "<" + parameter.getSimpleName() + ">";
                if (!documented.contains(name)) missing.add("@param " + name);
            });
        }
        if (element instanceof TypeElement type && type.getKind() == ElementKind.RECORD) {
            type.getRecordComponents().forEach(component -> {
                if (!documented.contains(component.getSimpleName().toString())) missing.add("@param " + component.getSimpleName());
            });
        }
        if (element instanceof ExecutableElement executable) {
            executable.getParameters().forEach(parameter -> {
                if (!documented.contains(parameter.getSimpleName().toString())) missing.add("@param " + parameter.getSimpleName());
            });
            if (element.getKind() == ElementKind.METHOD && executable.getReturnType().getKind() != TypeKind.VOID
                    && sources.stream().noneMatch(source -> hasReturn(source.comment()))) missing.add("@return");
        }
        boolean examples = hasExample(ownerDoc);
        for (DocumentationSource source : sources) {
            examples |= hasExample(source.comment());
            if (source.element() instanceof ExecutableElement && source.element() != element)
                examples |= hasExample(documentation(source.element().getEnclosingElement()));
        }
        if (!examples) missing.add("example");
        String record = "{\"api\":" + quote(id) + ",\"kind\":" + quote(element.getKind().name())
                + ",\"missing\":[" + String.join(",", missing.stream().map(DocumentationDoclet::quote).toList()) + "]}";
        inventory.add(record);
        if (!missing.isEmpty()) issues.add(record);
    }

    private record DocumentationSource(Element element, DocCommentTree comment) {}

    private boolean authored(Element element) {
        var path = environment.getDocTrees().getPath(element);
        if (path == null || (element instanceof ExecutableElement && !(path.getLeaf() instanceof MethodTree))) return false;
        return environment.getDocTrees().getSourcePositions().getEndPosition(path.getLeaf()) >= 0;
    }

    private List<DocumentationSource> documentationSources(Element element, DocCommentTree ownDoc) {
        List<DocumentationSource> sources = new ArrayList<>();
        if (ownDoc != null) sources.add(new DocumentationSource(element, ownDoc));
        if (canonicalRecordConstructor(element)) {
            DocCommentTree recordDoc = documentation(element.getEnclosingElement());
            if (recordDoc != null && recordDoc != ownDoc) sources.add(new DocumentationSource(element, recordDoc));
        }
        if (element.getKind() != ElementKind.METHOD || element.getModifiers().contains(Modifier.STATIC)) return sources;
        var method = (ExecutableElement) element;
        var owner = (TypeElement) element.getEnclosingElement();
        var types = environment.getTypeUtils();
        var pendingTypes = new ArrayDeque<TypeMirror>(types.directSupertypes(owner.asType()));
        Set<Element> visited = new HashSet<>();
        while (!pendingTypes.isEmpty()) {
            TypeMirror supertype = pendingTypes.removeFirst();
            var parent = (TypeElement) types.asElement(supertype);
            if (!visited.add(parent)) continue;
            for (Element candidate : parent.getEnclosedElements()) {
                if (candidate instanceof ExecutableElement inherited
                        && inherited.getKind() == ElementKind.METHOD
                        && environment.getElementUtils().overrides(method, inherited, owner)) {
                    DocCommentTree inheritedDoc = documentation(inherited);
                    if (inheritedDoc != null) sources.add(new DocumentationSource(inherited, inheritedDoc));
                }
            }
            pendingTypes.addAll(types.directSupertypes(supertype));
        }
        return sources;
    }

    private static Set<String> documentedParameters(Element target, List<DocumentationSource> sources) {
        Set<String> result = new HashSet<>();
        for (DocumentationSource source : sources) {
            Set<String> names = parameterNames(source.comment());
            if (source.element() == target) result.addAll(names);
            else {
                var current = (ExecutableElement) target;
                var inherited = (ExecutableElement) source.element();
                for (int i = 0; i < current.getParameters().size(); i++) {
                    if (names.contains(inherited.getParameters().get(i).getSimpleName().toString()))
                        result.add(current.getParameters().get(i).getSimpleName().toString());
                }
                for (int i = 0; i < Math.min(current.getTypeParameters().size(), inherited.getTypeParameters().size()); i++) {
                    if (names.contains("<" + inherited.getTypeParameters().get(i).getSimpleName() + ">"))
                        result.add("<" + current.getTypeParameters().get(i).getSimpleName() + ">");
                }
            }
        }
        return result;
    }

    private static boolean hasReturn(DocCommentTree doc) {
        for (DocTree tree : doc.getBlockTags())
            if (tree instanceof ReturnTree value && !value.getDescription().isEmpty()) return true;
        for (DocTree tree : doc.getFullBody())
            if (tree instanceof ReturnTree value && !value.getDescription().isEmpty()) return true;
        return false;
    }

    private boolean canonicalRecordConstructor(Element element) {
        if (element.getKind() != ElementKind.CONSTRUCTOR
                || !(element.getEnclosingElement() instanceof TypeElement type)
                || type.getKind() != ElementKind.RECORD) return false;
        var parameters = ((ExecutableElement) element).getParameters();
        var components = type.getRecordComponents();
        if (parameters.size() != components.size()) return false;
        for (int i = 0; i < parameters.size(); i++) {
            if (!parameters.get(i).getSimpleName().contentEquals(components.get(i).getSimpleName())
                    || !environment.getTypeUtils().isSameType(parameters.get(i).asType(), components.get(i).asType())) return false;
        }
        return true;
    }

    private DocCommentTree documentation(Element element) {
        return environment.getDocTrees().getDocCommentTree(element);
    }

    private static Set<String> parameterNames(DocCommentTree doc) {
        Set<String> result = new HashSet<>();
        if (doc == null) return result;
        for (DocTree tag : doc.getBlockTags()) {
            if (tag instanceof ParamTree parameter && !parameter.getDescription().isEmpty()) {
                String name = parameter.getName().getName().toString();
                result.add(parameter.isTypeParameter() ? "<" + name + ">" : name);
            }
        }
        return result;
    }

    private static boolean hasExample(DocCommentTree doc) {
        if (doc == null) return false;
        Boolean found = new DocTreeScanner<Boolean, Void>() {
            @Override public Boolean visitSnippet(SnippetTree node, Void ignored) { return true; }
            @Override public Boolean reduce(Boolean left, Boolean right) {
                return Boolean.TRUE.equals(left) || Boolean.TRUE.equals(right);
            }
        }.scan(doc, null);
        return Boolean.TRUE.equals(found) || doc.toString().contains("<pre>");
    }

    private static boolean visible(Element element) {
        return element.getModifiers().contains(Modifier.PUBLIC) || element.getModifiers().contains(Modifier.PROTECTED);
    }

    private static String quote(String value) {
        StringBuilder result = new StringBuilder("\"");
        for (int i = 0; i < value.length(); i++) {
            char character = value.charAt(i);
            switch (character) {
                case '\\' -> result.append("\\\\");
                case '"' -> result.append("\\\"");
                case '\n' -> result.append("\\n");
                case '\r' -> result.append("\\r");
                case '\t' -> result.append("\\t");
                default -> {
                    if (character < 32) result.append("\\u00").append(Character.forDigit(character >>> 4, 16))
                            .append(Character.forDigit(character & 15, 16));
                    else result.append(character);
                }
            }
        }
        return result.append('"').toString();
    }
}
