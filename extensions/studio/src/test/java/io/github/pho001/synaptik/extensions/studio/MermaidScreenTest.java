package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.StateSlice;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.capture.StateBinding;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.NodeId;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.io.PipedInputStream;
import java.io.PipedOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.OptionalLong;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.TimeUnit;
import java.util.function.Predicate;
import org.jline.terminal.Size;
import org.jline.terminal.impl.ExternalTerminal;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import static org.junit.jupiter.api.Assertions.*;

/** Real isolated terminals and real Mermaid rendering; no native execution or scripted fake views. */
@Timeout(60)
class MermaidScreenTest {
    private static final TensorDescriptor F32 = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
    private static final String DOWN = "\033[B";
    private static final String RIGHT = "\033[C";
    private static final String BACK_TAB = "\033[Z";
    private record Read(String name, long offset, int count) {}
    @FunctionalInterface private interface Screen {
        void show(TuiConsole console, TuiScreens.StateReader reader) throws IOException;
    }

    @Test void lstmInternalOperationsOfferEquationsAndRestoreParentSelectionWithoutReadingWeights() throws Exception {
        var model = Model.builder().input(DataType.FLOAT32, 12, 4, 16).named("encoder").lstm(8).build();
        var inputs = model.inputDescriptors().stream().map(Tensor::input).toList();
        var declarations = new ArrayList<>(inputs);
        declarations.addAll(model.stateInputs().values());
        var graph = StateCapture.capture(CaptureRequest.forward(model.forward(inputs)).withInputs(declarations),
                model.schema(), model.stateInputs(), Map.of());
        var artifact = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of(), Optional.empty(),
                Optional.of(model.structure())), model.initialState());
        var document = ArtifactInspection.from(artifact, null, "lstm");
        var layer = model.structure().children().getFirst();
        var diagram = LayerDiagrams.of(layer);
        int cell = node(diagram, target -> target instanceof MermaidDiagram.Computation value && value.name().equals("cell update"));
        try (var terminal = new Session(document, false, (console, reader) -> {
            console.setWorkspace(new StudioWorkspace(new TuiNavigation()));
            MermaidScreen.nn(console, document, reader, "saved state", model.structure());
        })) {
            terminal.await("Selected N0");
            terminal.select(2);
            terminal.send("\033[1;2C", "col 8");
            terminal.send("g", "Internal: LSTM / encoder");
            terminal.select(cell);
            String details = terminal.await("Logical operation");
            assertTrue(details.contains("Equation"));
            terminal.send("\r", "INTERNAL / cell update");
            terminal.send("q", "Selected N" + cell + " |");
            terminal.send("g", "Primitive logical operation");
            terminal.send("d", "/ LR");
            String parent = terminal.send("q", "Selected N2 |");
            assertTrue(parent.contains("col 8"));
            assertTrue(terminal.reads.isEmpty(), "internal diagrams and equation details must not read parameter values");
        }
    }

    @Test void transformerCanDiveThroughAttentionAndProjectionAndReturnThroughEverySelection() throws Exception {
        var model = Model.builder().input(DataType.FLOAT32, 2, 3, 8).named("encoder").transformerEncoder(2, 12).build();
        var inputs = model.inputDescriptors().stream().map(Tensor::input).toList();
        var declarations = new ArrayList<>(inputs); declarations.addAll(model.stateInputs().values());
        var graph = StateCapture.capture(CaptureRequest.forward(model.forward(inputs)).withInputs(declarations), model.schema(), model.stateInputs(), Map.of());
        var artifact = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of(), Optional.empty(),
                Optional.of(model.structure())), model.initialState());
        var document = ArtifactInspection.from(artifact, null, "transformer");
        var encoder = LayerDiagrams.of(model.structure().children().getFirst());
        int attentionIndex = node(encoder, target -> target instanceof MermaidDiagram.Computation value && value.kind().equals("SelfAttention"));
        var attention = ((MermaidDiagram.Computation) encoder.nodes().get(attentionIndex).target()).detail().orElseThrow();
        var attentionDiagram = LayerDiagrams.of(attention);
        int query = node(attentionDiagram, target -> target instanceof MermaidDiagram.Computation value && value.name().equals("query projection"));
        try (var terminal = new Session(document, false, (console, reader) -> {
            console.setWorkspace(new StudioWorkspace(new TuiNavigation()));
            MermaidScreen.nn(console, document, reader, "saved state", model.structure());
        })) {
            terminal.await("Selected N0");
            terminal.select(2);
            terminal.send("g", "Internal: TransformerEncoder / encoder");
            terminal.select(attentionIndex);
            terminal.send("g", "Internal: SelfAttention / encoder/attention");
            terminal.select(query);
            terminal.send("g", "Internal: LINEAR / encoder/attention/query");
            terminal.send("q", "Selected N" + query + " |");
            terminal.send("q", "Selected N" + attentionIndex + " |");
            terminal.send("q", "Selected N2 |");
            assertTrue(terminal.reads.isEmpty(), "nested logical views must not request tensor values");
        }
    }

    @Test void selectedNnScopeReturnsToItsCachedPanAndOnlyExplicitStateTargetsReadTheSuppliedReader() throws Exception {
        var document = document(aliasGraph(), 1, true);
        var root = document.model().program().structure().orElseThrow();
        var diagram = NnDiagrams.of(root, false);
        int child = node(diagram, target -> target instanceof MermaidDiagram.Block value && value.structure() == root.children().getFirst());
        for (boolean live : List.of(false, true)) {
            try (var terminal = new Session(document, live,
                    (console, reader) -> {
                        var navigation = new TuiNavigation();
                        console.setWorkspace(new StudioWorkspace(navigation));
                        try (var location = navigation.enter(TuiNavigation.Task.INSPECT, TuiNavigation.Stage.CONTENT)) {
                            new ModelScreen(console, new ModelInspector(document, ViewOptions.defaults()), reader,
                                    live ? "live committed state" : "saved state", null, null).show();
                            assertSame(location.location(), navigation.current());
                        }
                    })) {
                terminal.await("inference-only");
                terminal.send("g", "Selected N0");
                terminal.select(child);
                terminal.send("\t", "Selected N" + ((child + 1) % diagram.nodes().size()) + " |");
                terminal.send(BACK_TAB, "Selected N" + child + " |");
                terminal.send("\033[1;2C", "col 8");
                int mark = terminal.output.mark();
                terminal.terminal.setSize(Size.of(103, 23));
                terminal.output.await(mark, frame -> frame.contains("Selected N" + child + " |") && frame.contains("col 8"));
                terminal.send("\r", "Node properties");
                assertTrue(terminal.reads.isEmpty(), "scope/selection/details must remain metadata-only");
                terminal.send("q", "Selected N" + child + " |");
                terminal.send("g", "MERMAID / " + NnDiagrams.of(root.children().getFirst(), false).title());
                int self = node(NnDiagrams.of(root.children().getFirst(), false),
                        target -> target instanceof MermaidDiagram.Block value && value.structure() == root.children().getFirst());
                terminal.select(self);
                terminal.send("g", "Already displaying this NN scope");
                String returned = terminal.send("q", "Selected N" + child + " |");
                assertTrue(returned.contains("col 8"), "return restores the existing parent layout and pan");
                terminal.send("d", "/ LR");
                terminal.send("w", "state links on");
                assertTrue(terminal.reads.isEmpty(), "direction and reference layout must not materialize state");
                int state = node(NnDiagrams.of(root, true), target -> target instanceof MermaidDiagram.State);
                terminal.select(state);
                terminal.send("\r", live ? "42.5" : "0.0");
                assertEquals(List.of(new Read("shared/weight", 0, 2)), terminal.reads);
                if (live) terminal.send(RIGHT.repeat(4), "Version");
            }
        }
    }

    @Test void irPagesKeepActualOperationIdentityAndTransientPortsNeverRequestState() throws Exception {
        var document = document(chainGraph(25), 1, false);
        var region = document.roots().getFirst();
        var pages = new IrDiagrams(document, region);
        try (var terminal = new Session(document, true,
                (console, reader) -> MermaidScreen.ir(console, document, reader, "live committed state", region))) {
            terminal.await("ops 1-24/25");
            terminal.send("n", "ops 25-25/25");
            int imported = node(pages.page(24, 24), target -> target instanceof MermaidDiagram.Port value
                    && value.stateName().isEmpty() && value.value().value() == 25);
            terminal.select(imported);
            terminal.send("\r", "Transient IR value");
            assertTrue(terminal.reads.isEmpty());
            terminal.send("q", "Selected N" + imported + " |");
            terminal.send("s", "transient activations are not stored");
            int last = node(pages.page(24, 24), target -> target instanceof MermaidDiagram.Operation value && value.nodeIndex() == 24);
            terminal.select(last);
            terminal.send("\r", "inference / node 24");
            terminal.send("q", "ops 25-25/25");
            terminal.send("p", "ops 1-24/25");
            int first = node(pages.page(0, 24), target -> target instanceof MermaidDiagram.Operation value && value.nodeIndex() == 0);
            terminal.select(first);
            terminal.send("\r", "inference / node 0");
            assertTrue(terminal.reads.isEmpty(), "page imports and operation details are not activation history");
        }
    }

    @Test void provenIrStatePortsReadSavedOrLiveStateAndStructuredDiveUsesActualChildRegions() throws Exception {
        var document = document(conditionalGraph(), 2, false);
        var root = document.roots().getFirst();
        var diagram = new IrDiagrams(document, root).page(0, 24);
        int state = node(diagram, target -> target instanceof MermaidDiagram.Port value && value.stateName().isPresent());
        int operation = node(diagram, target -> target instanceof MermaidDiagram.Operation);
        for (boolean live : List.of(false, true)) {
            try (var terminal = new Session(document, live,
                    (console, reader) -> MermaidScreen.ir(console, document, reader, live ? "live committed state" : "saved state", root))) {
                terminal.await("Selected N0");
                terminal.select(operation);
                terminal.send("g", "Actual child IR regions");
                terminal.send(DOWN + "\r", "inference/node/0/false");
                terminal.await("Selected N0");
                terminal.send("\r", "Transient IR value");
                assertTrue(terminal.reads.isEmpty(), "nested ports without proven bindings cannot use shape/name guesses");
                terminal.send("q", "Selected N0");
                terminal.send("q", "Selected N" + operation + " |");
                terminal.select(state);
                terminal.send("s", live ? "42.5" : "0.0");
                assertEquals(List.of(new Read("shared/weight", 0, 2)), terminal.reads);
            }
        }
    }

    @Test void boxSelectionUpdatesRightInspectorWithoutReadingValuesAndRestoresParentOnExit() throws Exception {
        var document = document(aliasGraph(), 1, true);
        var root = document.model().program().structure().orElseThrow();
        var diagram = NnDiagrams.of(root, false);
        int child = node(diagram, target -> target instanceof MermaidDiagram.Block value
                && value.structure() == root.children().getFirst());
        try (var terminal = new Session(document, true, (console, reader) -> {
            var navigation = new TuiNavigation();
            console.setWorkspace(new StudioWorkspace(navigation));
            var parent = new StudioWorkspace.Details(() -> new StudioWorkspace.DetailContent("parent", "Parent", List.of("Parent metadata")));
            console.setDetails(parent);
            MermaidScreen.nn(console, document, reader, "live committed state", root);
            assertSame(parent, console.setDetails(parent), "diagram must restore its parent's inspector provider");
            for (;;) {
                var size = console.size();
                console.render(TuiView.page(List.of("Parent workspace"), TuiShortcuts.of("Esc back"), "", 0,
                        size.getColumns(), size.getRows()), null);
                if (TuiScreens.back(TuiScreens.read(console, 100))) break;
            }
        })) {
            terminal.await("Selected N0");
            terminal.select(child);
            String selected = terminal.await("N" + child + " / Details");
            assertTrue(selected.contains("/ Details"));
            assertTrue(selected.contains("Node properties"));
            assertTrue(selected.contains("Type") && selected.contains("Dense"));
            assertTrue(selected.contains("Name") && selected.contains("dense"));
            assertTrue(selected.contains("Inputs (1)"));
            assertFalse(selected.contains("TensorDescriptor["));
            assertTrue(terminal.reads.isEmpty(), "automatic inspector is metadata-only");
            terminal.send("\033[17~", "* N" + child + " / Details");
            terminal.send("\t\r", "▸ Inputs (1)");
            terminal.send(RIGHT, "▾ Inputs (1)");
            terminal.send("q", "Selected N" + child + " |");
            assertTrue(terminal.reads.isEmpty(), "inspector focus and folding must not read state");
            terminal.send("\t", "Selected N" + ((child + 1) % diagram.nodes().size()) + " |");
            terminal.send("q", "Parent metadata");
        }
    }

    private static int node(MermaidDiagram diagram, Predicate<MermaidDiagram.Target> target) {
        for (int i = 0; i < diagram.nodes().size(); i++) if (target.test(diagram.nodes().get(i).target())) return i;
        throw new AssertionError("Fixture has no matching selectable target");
    }

    private static Graph aliasGraph() {
        return new Graph(List.of(new GraphValue(new ValueId(0), F32), new GraphValue(new ValueId(1), F32)),
                List.of(), List.of(new ValueId(0), new ValueId(1)), List.of(new ValueId(0)));
    }

    private static Graph chainGraph(int count) {
        var values = new ArrayList<GraphValue>();
        var nodes = new ArrayList<GraphNode>();
        for (int i = 0; i < count + 2; i++) values.add(new GraphValue(new ValueId(i), F32));
        for (int i = 0; i < count; i++) nodes.add(new GraphNode(new NodeId(i), new GraphOperation.Primitive(new Operation.Neg()),
                List.of(new ValueId(i == 0 ? 0 : i + 1)), List.of(new ValueId(i + 2))));
        return new Graph(values, nodes, List.of(new ValueId(0), new ValueId(1)), List.of(new ValueId(count + 1)));
    }

    private static Graph conditionalGraph() {
        var local = new Graph(List.of(new GraphValue(new ValueId(0), F32), new GraphValue(new ValueId(1), F32)),
                List.of(), List.of(new ValueId(0), new ValueId(1)), List.of(new ValueId(0)));
        var branch = new GraphRegion(local, local.outputs(), List.of());
        return new Graph(List.of(new GraphValue(new ValueId(0), new TensorDescriptor(DataType.BOOL, Shape.scalar())),
                new GraphValue(new ValueId(1), F32), new GraphValue(new ValueId(2), F32), new GraphValue(new ValueId(3), F32)),
                List.of(new GraphNode(new NodeId(0), new GraphOperation.If(branch, branch),
                        List.of(new ValueId(0), new ValueId(1), new ValueId(2)), List.of(new ValueId(3)))),
                List.of(new ValueId(0), new ValueId(1), new ValueId(2)), List.of(new ValueId(3)));
    }

    private static ArtifactInspection document(Graph graph, int stateInput, boolean structured) {
        var schema = new StateSchema(List.of(new StateEntry("shared/weight", StateRole.PARAMETER, F32)));
        var inference = new StatefulGraph(new CapturedGraph(graph, graph.outputs(), List.of()), schema,
                List.of(new StateBinding(stateInput, OptionalInt.empty())), 1);
        var dense = new ModelStructure(new LayerInfo("dense", "Dense", List.of(F32), List.of(F32), List.of("shared/weight")), List.of(), Map.of());
        var structure = new ModelStructure(new LayerInfo("model", "Model", List.of(F32), List.of(F32), List.of("shared/weight")),
                List.of(dense), Map.of());
        var model = new ModelArtifact(new ModelProgram(inference, Optional.empty(), Map.of(), Optional.empty(),
                structured ? Optional.of(structure) : Optional.empty()), StateSnapshot.of(schema, Map.of("shared/weight", new byte[8])));
        return ArtifactInspection.from(model, null, "diagram fixture");
    }

    /** Each key sequence is gated on a completed visible terminal frame, not timing or preloaded input. */
    private static final class Session implements AutoCloseable {
        final Frames output = new Frames();
        final ExternalTerminal terminal;
        final List<Read> reads = new CopyOnWriteArrayList<>();
        final PipedOutputStream keys;
        final CompletableFuture<Void> done = new CompletableFuture<>();
        private int observed;

        Session(ArtifactInspection document, boolean live, Screen screen) throws IOException {
            var input = new PipedInputStream(8192);
            keys = new PipedOutputStream(input);
            terminal = new ExternalTerminal("mermaid-test", "xterm", input, output, StandardCharsets.UTF_8);
            terminal.setSize(Size.of(160, 32));
            Thread.ofPlatform().name("mermaid-test-ui").start(() -> {
                try (var console = TuiConsole.acquire(terminal)) {
                    screen.show(console, (name, offset, count) -> {
                        reads.add(new Read(name, offset, count));
                        if (!live) return CompletableFuture.completedFuture(StateSlice.from(document.model().state(), name, offset, count));
                        float[] values = new float[count];
                        Arrays.fill(values, 42.5f);
                        return CompletableFuture.completedFuture(new StateSlice(name, document.model().state().schema().entry(name).descriptor(),
                                offset, HostValue.floats(Shape.of(count), values), OptionalLong.of(17)));
                    });
                } catch (Throwable failure) { done.completeExceptionally(failure); return; }
                done.complete(null);
            });
        }

        String await(String text) throws Exception { return awaitFrom(observed, text); }

        private String awaitFrom(int mark, String text) throws Exception {
            String frame = output.await(mark, candidate -> candidate.contains(text));
            observed = output.mark();
            return frame;
        }

        String send(String sequence, String text) throws Exception {
            int mark = output.mark();
            keys.write(sequence.getBytes(StandardCharsets.UTF_8));
            keys.flush();
            return awaitFrom(mark, text);
        }

        void select(int node) throws Exception {
            send("j", "Diagram nodes");
            send("/", "Find item");
            send("N" + node + ":\r", "1/1");
            String frame = send("\r", "Selected N" + node + " |");
            assertTrue(frame.contains("N" + node + ":"), "selection reveals the actual badge in the cached diagram");
            assertTrue(frame.contains("> "), "selection has a separate margin marker without modifying box geometry");
        }

        @Override public void close() throws Exception {
            keys.close();
            done.get(10, TimeUnit.SECONDS);
        }
    }

    private static final class Frames extends OutputStream {
        private static final String START = "\033[?25l";
        private final ByteArrayOutputStream pending = new ByteArrayOutputStream();
        private final StringBuilder current = new StringBuilder();
        private final List<String> frames = new ArrayList<>();

        @Override public synchronized void write(int value) { pending.write(value); }
        @Override public synchronized void write(byte[] bytes, int offset, int count) { pending.write(bytes, offset, count); }
        @Override public synchronized void flush() {
            if (pending.size() == 0) return;
            current.append(pending.toString(StandardCharsets.UTF_8));
            pending.reset();
            int first = current.indexOf(START);
            if (first < 0) return;
            if (first > 0) current.delete(0, first);
            for (int next; (next = current.indexOf(START, START.length())) >= 0;) {
                frames.add(current.substring(0, next));
                current.delete(0, next);
            }
            notifyAll();
        }

        // Ignore a frame which started before a key was sent; puts/format may flush
        // many fragments per render, so OutputStream.flush is not a frame boundary.
        synchronized int mark() { return frames.size() + (current.indexOf(START) == 0 ? 1 : 0); }
        synchronized String transcript() { return String.join("", frames) + current; }
        synchronized String await(int start, Predicate<String> match) throws InterruptedException {
            long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(20);
            for (;;) {
                for (int i = start; i < frames.size(); i++) if (match.test(frames.get(i))) return frames.get(i);
                long remaining = deadline - System.nanoTime();
                if (remaining <= 0) throw new AssertionError("Expected terminal frame was not displayed. Last frame: "
                        + (frames.isEmpty() ? "<none>" : frames.getLast()));
                TimeUnit.NANOSECONDS.timedWait(this, remaining);
            }
        }
    }
}
