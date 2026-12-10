package io.github.pho001.synaptik.extensions.workbench.notebook;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure;
import io.github.pho001.synaptik.extensions.workbench.ui.FigureOutput;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.lang.reflect.Method;
import java.nio.ByteBuffer;
import java.nio.CharBuffer;
import java.nio.charset.CharsetDecoder;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.function.Consumer;
import jdk.jshell.JShell;
import jdk.jshell.Snippet;
import jdk.jshell.SnippetEvent;
import jdk.jshell.SourceCodeAnalysis.Completeness;
import jdk.jshell.VarSnippet;
import jdk.jshell.execution.DirectExecutionControl;
import jdk.jshell.execution.LocalExecutionControlProvider;
import jdk.jshell.spi.ExecutionControl;
import jdk.jshell.spi.ExecutionEnv;

/** All access and snippet execution take place on one worker thread. */
final class NotebookSession implements AutoCloseable {
    private final JShell shell = JShell.builder().executionEngine(new LocalExecutionControlProvider() {
        @Override public ExecutionControl generate(ExecutionEnv env, Map<String, String> parameters) {
            return new DirectExecutionControl() {
                @Override protected String invoke(Method method) throws Exception {
                    Object value = method.invoke(null);
                    return switch (value) {
                        case Model model -> describe(model);
                        case ModelArtifact artifact -> describe(artifact);
                        case Tensor tensor -> "Tensor · " + describe(tensor.descriptor());
                        case TensorDescriptor descriptor -> "TensorDescriptor · " + describe(descriptor);
                        case null, default -> valueString(value);
                    };
                }
            };
        }
    }, Map.of()).build();

    NotebookSession() {
        shell.addToClasspath(System.getProperty("java.class.path"));
        var imports = evaluate("""
                import io.github.pho001.synaptik.nn.model.Model;
                import io.github.pho001.synaptik.signal.WindowFunction;
                import io.github.pho001.synaptik.tensor.Tensor;
                import io.github.pho001.synaptik.tensor.dtype.*;
                import io.github.pho001.synaptik.tensor.shape.Shape;
                import java.util.*;
                import java.util.stream.*;
                import static io.github.pho001.synaptik.extensions.workbench.NotebookDisplay.*;
                """);
        if (!imports.ok()) {
            close();
            throw new IllegalStateException(imports.text());
        }
    }

    private static String describe(Model model) {
        int layers = model.layers().size();
        return "Model · " + layers + (layers == 1 ? " layer · " : " layers · ")
                + describePorts(model.inputDescriptors(), "inputs") + " → "
                + describePorts(model.outputDescriptors(), "outputs");
    }

    private static String describe(ModelArtifact artifact) {
        var program = artifact.program();
        boolean trainable = program.training().isPresent() || program.statefulTraining().isPresent();
        return "ModelArtifact · inference" + (trainable ? " · training" : "")
                + (program.evaluation().isPresent() ? " · validation" : "");
    }

    private static String describePorts(List<TensorDescriptor> ports, String plural) {
        return ports.size() == 1 ? describe(ports.getFirst()) : ports.size() + " " + plural;
    }

    private static String describe(TensorDescriptor descriptor) {
        Object type = descriptor.encodedDataType().isPresent() ? descriptor.encodedDataType().orElseThrow()
                : descriptor.narrowInteger().isPresent() ? descriptor.narrowInteger().orElseThrow()
                : descriptor.dataType();
        return type + " " + descriptor.shape();
    }

    Evaluation evaluate(String source) {
        return evaluate(source, chunk -> {});
    }

    Evaluation evaluate(String source, Consumer<String> output, Path document) {
        if (document == null) return evaluate(source, output);
        return ScopedValue.where(NotebookContext.DIRECTORY, document.toAbsolutePath().getParent())
                .call(() -> evaluate(source, output));
    }

    private Evaluation evaluate(String source, Consumer<String> output) {
        var figures = new ArrayList<Figure>();
        var text = new StringBuilder();
        boolean ok = true;
        FigureOutput.begin(figures::add);
        try {
            String remaining = source;
            while (ok && !remaining.isBlank()) {
                var part = shell.sourceCodeAnalysis().analyzeCompletion(remaining);
                var completeness = part.completeness();
                if (completeness == Completeness.EMPTY) break;
                if (completeness == Completeness.UNKNOWN) {
                    ok = evaluateSnippet(remaining, text, output);
                    break;
                }
                if (!completeness.isComplete()) {
                    String message = "Incomplete Java snippet.\n";
                    text.append(message);
                    output.accept(message);
                    ok = false;
                    break;
                }
                ok = evaluateSnippet(part.source(), text, output);
                remaining = part.remaining();
            }
        } catch (RuntimeException | LinkageError error) {
            ok = false;
            String message = error + "\n";
            text.append(message);
            output.accept(message);
        } finally {
            FigureOutput.end();
        }
        return new Evaluation(ok, text.toString().strip(), List.copyOf(figures));
    }

    private boolean evaluateSnippet(String source, StringBuilder text, Consumer<String> output) {
        var printed = new ConsoleCapture(output);
        PrintStream stdout = System.out;
        PrintStream stderr = System.err;
        List<SnippetEvent> events;
        // shortcut: console capture is process-wide during evaluation, use a separate JVM for concurrent notebooks
        try (var capture = new PrintStream(printed, true, StandardCharsets.UTF_8)) {
            System.setOut(capture);
            System.setErr(capture);
            events = shell.eval(source);
        } finally {
            System.setOut(stdout);
            System.setErr(stderr);
            text.append(printed.toString(StandardCharsets.UTF_8));
        }
        int resultStart = text.length();
        boolean ok = true;
        for (var event : events) {
            if (event.causeSnippet() != null) continue;
            if (event.exception() != null) {
                text.append(event.exception()).append('\n');
                ok = false;
            } else if (event.status() != Snippet.Status.VALID) {
                var diagnostics = shell.diagnostics(event.snippet()).toList();
                if (diagnostics.isEmpty()) text.append(event.status()).append('\n');
                for (var diagnostic : diagnostics)
                    text.append(diagnostic.getMessage(Locale.getDefault())).append('\n');
                ok = false;
            } else if (event.value() != null && !event.value().isEmpty()) {
                if (event.snippet() instanceof VarSnippet variable) text.append(variable.name()).append(" = ");
                String value = event.value();
                text.append(value.length() > 160 ? value.substring(0, 159) + "…" : value).append('\n');
            }
        }
        if (resultStart < text.length()) output.accept(text.substring(resultStart));
        return ok;
    }

    private static final class ConsoleCapture extends ByteArrayOutputStream {
        private final Consumer<String> consumer;
        private final CharsetDecoder decoder = StandardCharsets.UTF_8.newDecoder()
                .onMalformedInput(CodingErrorAction.REPLACE);
        private int published;

        ConsoleCapture(Consumer<String> consumer) { this.consumer = consumer; }

        @Override public synchronized void flush() { publish(false); }

        @Override public synchronized void close() { publish(true); }

        private void publish(boolean finished) {
            if (published == count) return;
            var input = ByteBuffer.wrap(buf, published, count - published);
            var output = CharBuffer.allocate(input.remaining());
            decoder.decode(input, output, finished);
            published = input.position();
            output.flip();
            if (output.hasRemaining()) consumer.accept(output.toString());
        }
    }

    Completion complete(String input, int cursor) {
        var analysis = shell.sourceCodeAnalysis();
        int[] anchor = new int[1];
        var suggestions = analysis.completionSuggestions(input, cursor, anchor).stream()
                .map(suggestion -> suggestion.continuation()).distinct().toList();
        return new Completion(anchor[0], suggestions);
    }

    List<MethodDocumentation> methodDocumentation(String input, int cursor, String continuation) {
        return MethodDocumentation.forCompletion(shell.sourceCodeAnalysis(), input, cursor, continuation);
    }

    List<ParameterHint> parameterHints(String input, int cursor) {
        var analysis = shell.sourceCodeAnalysis();
        var documentation = analysis.documentation(input, cursor, false);
        if (documentation.isEmpty()) {
            // JShell can lose the invocation while the current identifier is only partially typed.
            int start = cursor;
            while (start > 0 && Character.isJavaIdentifierPart(input.charAt(start - 1))) start--;
            if (start < cursor) documentation = analysis.documentation(input, start, false);
        }
        return documentation.stream()
                .filter(item -> item.activeParameterIndex() >= 0)
                .map(item -> new ParameterHint(item.signature(), item.activeParameterIndex()))
                .distinct().toList();
    }

    @Override public void close() {
        shell.close();
    }

    record Evaluation(boolean ok, String text, List<Figure> figures) {}
    record Completion(int anchor, List<String> suggestions) {}
    record ParameterHint(String signature, int activeParameter) {}
}
