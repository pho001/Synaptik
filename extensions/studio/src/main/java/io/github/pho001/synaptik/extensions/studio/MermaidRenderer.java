package io.github.pho001.synaptik.extensions.studio;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.List;
import java.util.Objects;
import java.util.Properties;
import org.graalvm.polyglot.Context;
import org.graalvm.polyglot.EnvironmentAccess;
import org.graalvm.polyglot.HostAccess;
import org.graalvm.polyglot.PolyglotAccess;
import org.graalvm.polyglot.PolyglotException;
import org.graalvm.polyglot.ResourceLimits;
import org.graalvm.polyglot.Source;
import org.graalvm.polyglot.Value;
import org.graalvm.polyglot.io.IOAccess;

/** Application-owned Mermaid parser/layout engine; never evaluates diagram text as JavaScript. */
final class MermaidRenderer {
    private static final String RESOURCE = "/io/github/pho001/synaptik/extensions/studio/mermaid/";
    private static final int MAX_SOURCE_CHARS = 128 * 1024;
    private static final int MAX_SOURCE_LINES = 2048;
    private static final int MAX_OUTPUT_CHARS = 2_000_000;
    private static final int MAX_OUTPUT_COLUMNS = 8192;
    private static final long MAX_STATEMENTS = 200_000_000;
    private static Source source;
    private static Runtime runtime;

    private MermaidRenderer() {}

    /** Studio-generated diagrams retain stable semantic IDs and exact box geometry. */
    static MermaidCanvas render(MermaidDiagram diagram, boolean horizontal) {
        return MermaidCanvas.layout(Objects.requireNonNull(diagram, "diagram"), horizontal);
    }

    /** Serialized guest access permits worker migration, not concurrent use of a JS context. */
    static synchronized List<String> render(String diagram) {
        Objects.requireNonNull(diagram, "diagram");
        if (diagram.isBlank()) throw new IllegalArgumentException("Mermaid diagram is empty");
        if (diagram.length() > MAX_SOURCE_CHARS) {
            throw new IllegalArgumentException("Mermaid source exceeds 128K characters; choose a smaller block or IR page");
        }
        int sourceLines = 1;
        for (int i = 0; i < diagram.length(); i++) {
            if (diagram.charAt(i) == '\n' && ++sourceLines > MAX_SOURCE_LINES) {
                throw new IllegalArgumentException("Mermaid source exceeds 2048 lines; choose a smaller scope");
            }
        }
        try {
            if (runtime == null) runtime = create();
            runtime.context().resetLimits();
            // Passing data as an argument is deliberate: names/labels cannot become guest code.
            String rendered = runtime.render().execute(diagram, runtime.options()).asString();
            if (rendered.length() > MAX_OUTPUT_CHARS) {
                throw new IllegalArgumentException("Mermaid canvas exceeds two million characters; choose a smaller block or IR page");
            }
            var lines = new ArrayList<String>();
            int start = 0;
            for (int end = 0; end <= rendered.length(); end++) {
                if (end != rendered.length() && rendered.charAt(end) != '\n') continue;
                if (end - start > MAX_OUTPUT_COLUMNS) {
                    throw new IllegalArgumentException("Mermaid canvas exceeds 8192 columns; use TD direction or a smaller scope");
                }
                if (end != rendered.length() || end != start) lines.add(rendered.substring(start, end));
                start = end + 1;
            }
            return List.copyOf(lines);
        } catch (PolyglotException failure) {
            discard(failure);
            if (failure.isResourceExhausted() || failure.isCancelled()) {
                throw new IllegalArgumentException("Mermaid layout exceeded its computation budget; choose a smaller block or IR page", failure);
            }
            throw new IllegalArgumentException("Cannot render Mermaid: " + failure.getMessage(), failure);
        }
    }

    /** Called after terminal workflows/worker cleanup; a later launch may create a new engine. */
    static synchronized void close() {
        Runtime owned = runtime;
        runtime = null;
        if (owned != null) owned.context().close();
    }

    private static Runtime create() {
        Context context = Context.newBuilder("js")
                .allowHostAccess(HostAccess.NONE)
                .allowHostClassLookup(name -> false)
                .allowHostClassLoading(false)
                .allowIO(IOAccess.NONE)
                .allowEnvironmentAccess(EnvironmentAccess.NONE)
                .allowCreateThread(false)
                .allowCreateProcess(false)
                .allowNativeAccess(false)
                .allowPolyglotAccess(PolyglotAccess.NONE)
                .option("engine.WarnInterpreterOnly", "false")
                .resourceLimits(ResourceLimits.newBuilder().statementLimit(MAX_STATEMENTS, null).build())
                .build();
        try {
            context.eval(source());
            Value render = context.getBindings("js").getMember("SynaptikMermaid").getMember("renderMermaidASCII");
            Value options = context.eval("js", "({colorMode:'none',paddingX:3,paddingY:3,boxBorderPadding:1})");
            return new Runtime(context, render, options);
        } catch (RuntimeException | Error failure) {
            try { context.close(true); }
            catch (RuntimeException | Error cleanup) { if (cleanup != failure) failure.addSuppressed(cleanup); }
            throw failure;
        }
    }

    private static Source source() {
        if (source != null) return source;
        try (var manifest = MermaidRenderer.class.getResourceAsStream(RESOURCE + "bundle.properties");
             var script = MermaidRenderer.class.getResourceAsStream(RESOURCE + "beautiful-mermaid-ascii.js")) {
            if (manifest == null || script == null) throw new IOException("Bundled Mermaid renderer is missing");
            var properties = new Properties();
            properties.load(manifest);
            byte[] bytes = script.readNBytes(256 * 1024 + 1);
            if (bytes.length > 256 * 1024) throw new IOException("Bundled Mermaid renderer exceeds its resource limit");
            String actual = HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(bytes));
            if (!actual.equals(properties.getProperty("bundle.sha256"))) {
                throw new IOException("Bundled Mermaid renderer checksum differs from its pinned manifest");
            }
            source = Source.newBuilder("js", new String(bytes, StandardCharsets.UTF_8),
                    "beautiful-mermaid-" + properties.getProperty("version") + "-ascii.js").buildLiteral();
            return source;
        } catch (IOException failure) {
            throw new UncheckedIOException("Cannot load the bundled Mermaid renderer", failure);
        } catch (NoSuchAlgorithmException impossible) {
            throw new AssertionError(impossible);
        }
    }

    private static void discard(PolyglotException failure) {
        Runtime owned = runtime;
        runtime = null;
        if (owned != null) {
            try { owned.context().close(true); }
            catch (RuntimeException | Error cleanup) { if (cleanup != failure) failure.addSuppressed(cleanup); }
        }
    }

    private record Runtime(Context context, Value render, Value options) {}
}
