package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.extensions.onnx.OnnxDiagram;
import io.github.pho001.synaptik.extensions.workbench.NotebookDisplay;
import io.github.pho001.synaptik.extensions.workbench.ui.FigureOutput;
import io.github.pho001.synaptik.extensions.workbench.ui.Figures;
import io.github.pho001.synaptik.extensions.workbench.ui.graph.NetworkBlockStyle;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.layers.control.ControlFlow;
import io.github.pho001.synaptik.nn.layers.recurrent.Recurrent;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.awt.BorderLayout;
import java.awt.Component;
import java.awt.Container;
import java.awt.Point;
import java.awt.event.InputEvent;
import java.awt.event.MouseEvent;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Consumer;
import javax.swing.JButton;
import javax.swing.JComponent;
import javax.swing.JScrollPane;
import javax.swing.JTextArea;
import javax.swing.SwingUtilities;
import javax.swing.event.ChangeListener;
import org.eclipse.elk.core.options.CoreOptions;
import org.eclipse.elk.core.options.Direction;
import org.eclipse.elk.core.options.PortSide;
import org.eclipse.elk.graph.ElkNode;
import org.eclipse.elk.graph.ElkPort;
import org.eclipse.elk.graph.util.ElkGraphUtil;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

class NetworkLayoutTest {
    @Test void notebookDisplayConnectsGatherToTheNamedModelInput() throws Exception {
        var ids = new TensorDescriptor(DataType.INT64, Shape.of(2));
        var model = Model.builder().input(DataType.FLOAT32, 4)
                .input("ids", ids).named("selected").gather("ids", 0).build();
        var canvas = notebookCanvas(model);
        SwingUtilities.invokeAndWait(() -> {
            var use = model.structure().children().stream()
                    .filter(child -> child.layer().name().equals("selected")).findFirst().orElseThrow();
            var gather = canvas.nodeFor(use);
            assertNotNull(gather);
            var data = canvas.sourceOf(gather, 0);
            var indices = canvas.sourceOf(gather, 1);
            assertNotNull(data);
            assertNotNull(indices);
            assertEquals("Input", indices.node().name());
            assertSame(data.node(), indices.node());
            assertEquals(0, data.index());
            assertEquals(1, indices.index());
            assertEquals(ids, indices.descriptor());
        });
    }

    @Test void notebookDisplayPreservesRepeatedActualsInCollapsedLstmInletOrder() throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 5));
        var state = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        var init = new InitializationOptions(73, Initializers.glorotUniform(), Initializers.uniform(-1, 1));
        var cell = Recurrent.lstmCell("cell", input, 3, PrecisionPolicy.FLOAT32, init);
        var model = Model.builder().inputExact(input).input("initial", state)
                .then("step", cell, 1, "initial", "initial").build();
        var collapsed = model.structure().children().getFirst().children().getFirst();
        var diagram = notebookDiagram(model);
        var root = awaitCanvas(diagram, figure -> {});
        SwingUtilities.invokeAndWait(() -> {
            var step = root.nodeFor(collapsed);
            assertNotNull(step);
            assertEquals(List.of(input, state, state), step.inputs());
            assertEquals(List.of("x", "h", "c"), List.of(step.portName(false, 0), step.portName(false, 1), step.portName(false, 2)));
            assertEquals(0, root.sourceOf(step, 0).index());
            var hidden = root.sourceOf(step, 1);
            var memory = root.sourceOf(step, 2);
            assertNotNull(hidden);
            assertNotNull(memory);
            assertEquals("initial", hidden.node().portName(true, hidden.index()));
            assertSame(hidden.geometry(), memory.geometry());
        });
        var nested = awaitCanvas(diagram, figure -> {
            figure.inspect(root.nodeFor(collapsed));
            figureButton(figure, "Open block").doClick(0);
        });
        SwingUtilities.invokeAndWait(() -> {
            var primary = nested.nodeFor(collapsed.children().getFirst());
            assertNotNull(primary);
            var hidden = nested.sourceOf(primary, 1);
            var memory = nested.sourceOf(primary, 2);
            assertNotNull(hidden);
            assertNotNull(memory);
            assertSame(hidden.node(), memory.node());
            assertEquals("h", hidden.node().portName(true, hidden.index()));
            assertEquals("c", memory.node().portName(true, memory.index()));
            assertNotSame(hidden.geometry(), memory.geometry());
        });
    }

    @Test void notebookDisplayKeepsDetachedGatherIndicesConnectedAfterIntegerDropout() throws Exception {
        var ids = new TensorDescriptor(DataType.INT64, Shape.of(2));
        var model = Model.builder().input(DataType.INT64, 4)
                .dropout(.1).input("ids", ids).named("selected").gather("ids", 0).build();
        assertTrue(model.source().isEmpty());
        var canvas = notebookCanvas(model);
        SwingUtilities.invokeAndWait(() -> {
            var use = model.structure().children().stream()
                    .filter(child -> child.layer().name().equals("selected")).findFirst().orElseThrow();
            var gather = canvas.nodeFor(use);
            assertNotNull(gather);
            var indices = canvas.sourceOf(gather, 1);
            assertNotNull(indices);
            assertEquals("ids", indices.node().name());
            assertEquals(ids, indices.descriptor());
        });
    }

    @Test void notebookDisplayKeepsAuthoredChildGatherWiredInsideDetachedParent() throws Exception {
        var ids = new TensorDescriptor(DataType.INT64, Shape.of(4));
        var child = Model.builder().inputExact(ids).input("localIds", ids)
                .named("select").gather("localIds", 0).build();
        var parent = Model.builder().inputExact(ids).dropout(.1)
                .input("unusedIds", ids).input("chosenIds", ids)
                .then("pick", child, "chosenIds").build();
        assertTrue(child.source().isPresent());
        assertTrue(parent.source().isEmpty());

        var diagram = notebookDiagram(parent);
        var root = awaitCanvas(diagram, figure -> {});
        var pickUse = parent.structure().children().getLast();
        var nested = awaitCanvas(diagram, figure -> {
            var pick = root.nodeFor(pickUse);
            assertNotNull(pick);
            var incoming = root.sourceOf(pick, 1);
            assertNotNull(incoming);
            assertEquals("chosenIds", incoming.node().name());
            figure.inspect(pick);
            var open = figureButton(figure, "Open block");
            assertTrue(open.isEnabled());
            open.doClick(0);
        });
        SwingUtilities.invokeAndWait(() -> {
            var selectUse = pickUse.children().stream().filter(use -> use.layer().name().endsWith("/select"))
                    .findFirst().orElseThrow();
            var select = nested.nodeFor(selectUse);
            assertNotNull(select);
            var indices = nested.sourceOf(select, 1);
            assertNotNull(indices);
            assertEquals("localIds", indices.node().name());
            assertEquals(ids, indices.descriptor());
        });
    }

    @Test void aReopenedRepeatShowsTheSpareInputThatBypassesItsEnclosingScope(@TempDir Path temp) throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        var indices = new TensorDescriptor(DataType.INT64, Shape.of(3));
        var repeat = Model.builder().inputExact(input)
                .repeat("skip", 0, true, (descriptors, index) -> { throw new AssertionError("zero repeat"); }).build();
        var model = Model.builder().inputExact(input).input("spare", indices).then("nested", repeat).build();
        var original = temp.resolve("original.synmodel");
        Artifacts.save(original, ModelPreparation.inference(model, model.initialState()));

        var revision = ModelRevision.open(Artifacts.load(original));
        var repeatPort = revision.definition().children().getFirst().children().getFirst().children().getFirst();
        var source = revision.authoredSource().orElseThrow();
        var other = source.graph().inputs().get(source.inputs().getLast().graphInputIndex());
        var changed = temp.resolve("rewired.synmodel");
        Artifacts.save(changed, revision.withOperand(repeatPort.useId().orElseThrow(), 0,
                new ModelStructure.Anchor(List.of(), other)).build(true).artifact());

        var saved = Artifacts.load(changed);
        var reopened = Model.fromSource(saved.program().source().orElseThrow(), saved.state());
        var scope = reopened.structure().children().getFirst();
        var diagram = notebookDiagram(reopened);
        var root = awaitCanvas(diagram, figure -> {});
        var nested = awaitCanvas(diagram, figure -> {
            var block = root.nodeFor(scope);
            assertEquals(List.of(input, indices), block.inputs());
            var spare = root.sourceOf(block, 1);
            assertEquals("spare", spare.node().portName(true, spare.index()));
            figure.inspect(block);
            figureButton(figure, "Open block").doClick(0);
        });
        SwingUtilities.invokeAndWait(() -> {
            var port = nested.nodeFor(scope.children().getFirst());
            assertNotNull(port);
            var spare = nested.sourceOf(port, 0);
            assertEquals("spare", spare.node().portName(true, spare.index()));
            assertEquals(indices, spare.descriptor());
        });
    }

    @Test void detachedTransformOfAuthoredParentDrawsTheGatherDirectlyToItsScopeOutput() {
        var ids = new TensorDescriptor(DataType.INT64, Shape.of(4));
        var child = Model.builder().inputExact(ids).input("localIds", ids)
                .named("select").gather("localIds", 0).build();
        var parent = Model.builder().inputExact(ids).input("chosenIds", ids)
                .then("pick", child, "chosenIds").build();
        var detached = parent.then(value -> value);
        var scope = detached.structure().children().getFirst();
        var layout = NetworkLayout.compute(scope, Direction.RIGHT);
        var output = layout.nodes().stream().filter(node -> node.name().equals("Output")).findFirst().orElseThrow();
        var gather = layout.nodes().stream().filter(node -> node.name().endsWith("/select")).findFirst().orElseThrow();
        var connection = output.geometry().getPorts().getFirst().getIncomingEdges().getFirst();
        assertSame(gather.geometry(), ElkGraphUtil.getSourceNode(connection));
    }

    @Test void notebookDisplayLabelsSameTypeNamedInputsAtTheirActualGatherEdges() throws Exception {
        var ids = new TensorDescriptor(DataType.INT64, Shape.of(2));
        var model = Model.builder().input(DataType.FLOAT32, 3, 3)
                .input("rowIds", ids).input("columnIds", ids)
                .named("selectRows").gather("rowIds", 0).named("selectColumns").gather("columnIds", 1).build();
        var diagram = notebookDiagram(model);
        var canvas = awaitCanvas(diagram, figure -> {});
        SwingUtilities.invokeAndWait(() -> {
            canvas.setSize(canvas.getPreferredSize());
            canvas.doLayout();
            var children = model.structure().children();
            var rows = canvas.nodeFor(children.getFirst());
            var columns = canvas.nodeFor(children.getLast());
            assertNotNull(rows);
            assertNotNull(columns);
            assertGatherInput(diagram, canvas, rows, "rowIds");
            assertGatherInput(diagram, canvas, columns, "columnIds");

            var publication = model.source().orElseThrow().outputNames().getFirst();
            var edge = columns.output(0).getOutgoingEdges().getFirst();
            assertTrue(edge.getLabels().getFirst().getText().startsWith(publication + " · "));
            assertTrue(portTooltip(canvas, ElkGraphUtil.getTargetNode(edge), ElkGraphUtil.getTargetPort(edge))
                    .contains(" · " + publication + " · "));
            for (var component : canvas.getComponents()) {
                if (component instanceof JButton button && "Output".equals(button.getAccessibleContext().getAccessibleName())) {
                    button.doClick(0);
                    break;
                }
            }
            assertTrue(diagram.connectionDetails().getText().contains("In 1   " + publication + "   "));
        });
    }

    private static void assertGatherInput(NetworkDiagram diagram, NetworkCanvas canvas, NetworkLayout.Node gather, String name) {
        var source = canvas.sourceOf(gather, 1);
        assertNotNull(source);
        var edge = gather.geometry().getPorts().get(1).getIncomingEdges().getFirst();
        assertSame(source.geometry(), ElkGraphUtil.getSourcePort(edge));
        assertTrue(edge.getLabels().getFirst().getText().startsWith(name + " · "));
        assertTrue(portTooltip(canvas, source.node().geometry(), source.geometry()).contains(" · " + name + " · "));
        diagram.inspect(gather);
        assertTrue(diagram.connectionDetails().getText().lines().anyMatch(line -> line.startsWith("In 2 ")
                && line.endsWith("← " + name)));
    }

    private static String portTooltip(NetworkCanvas canvas, ElkNode box, ElkPort port) {
        int x = (int) Math.round(box.getX()) + (int) Math.round(port.getX() + port.getWidth() / 2);
        int y = (int) Math.round(box.getY()) + (int) Math.round(port.getY() + port.getHeight() / 2);
        var component = assertInstanceOf(JComponent.class, SwingUtilities.getDeepestComponentAt(canvas, x, y));
        var point = SwingUtilities.convertPoint(canvas, x, y, component);
        return component.getToolTipText(new MouseEvent(component, MouseEvent.MOUSE_MOVED, 0, 0, point.x, point.y, 0, false));
    }

    @Test void notebookDisplayDrawsDetachedCustomPresentationConnections() throws Exception {
        var value = new TensorDescriptor(DataType.FLOAT32, Shape.of(4));
        var ports = List.of(value);
        var first = new ModelStructure(new LayerInfo("prepare", "Step", ports, ports, List.of()), List.of(), Map.of());
        var second = new ModelStructure(new LayerInfo("publish", "Step", ports, ports, List.of()), List.of(), Map.of());
        var model = Model.define(PrecisionPolicy.FLOAT32, ports, new StateSchema(List.of()), Map.of(), Map.of(),
                (inputs, state, mode) -> ForwardResult.of(inputs),
                boundary -> new ModelStructure(new LayerInfo(boundary.name(), "Sequential", ports, ports, List.of()),
                        List.of(first, second), Map.of()));
        var canvas = notebookCanvas(model);
        SwingUtilities.invokeAndWait(() -> {
            var prepare = canvas.nodeFor(first);
            var publish = canvas.nodeFor(second);
            assertNotNull(prepare);
            assertNotNull(publish);
            var from = canvas.sourceOf(publish, 0);
            assertNotNull(from);
            assertSame(prepare, from.node());
        });
    }

    @Test void notebookDisplayOpensEachReusedAuthoredChildWithinTheScopeLimit() throws Exception {
        var builder = Model.builder().input(DataType.FLOAT32, 4);
        for (int i = 0; i < 130; i++) builder.named("relu" + i).relu();
        var child = builder.build();
        var model = Model.builder().input(DataType.FLOAT32, 4).then("first", child).then("second", child).build();
        var children = model.structure().children();
        var diagram = notebookDiagram(model);
        var root = awaitCanvas(diagram, figure -> {});
        SwingUtilities.invokeAndWait(() -> {
            var first = root.nodeFor(children.getFirst());
            var second = root.nodeFor(children.getLast());
            assertNotNull(first);
            assertNotNull(second);
            assertEquals("Input", root.sourceOf(first, 0).node().name());
            assertSame(first, root.sourceOf(second, 0).node());
        });
        for (var scope : children) {
            var nested = awaitCanvas(diagram, figure -> {
                var canvas = assertInstanceOf(NetworkCanvas.class, figure.snapshotView());
                figure.inspect(canvas.nodeFor(scope));
                var open = figureButton(figure, "Open block");
                assertTrue(open.isEnabled());
                open.doClick(0);
            });
            SwingUtilities.invokeAndWait(() -> {
                var first = nested.nodeFor(scope.children().getFirst());
                var beforeLast = nested.nodeFor(scope.children().get(128));
                var last = nested.nodeFor(scope.children().get(129));
                assertNotNull(first);
                assertNotNull(beforeLast);
                assertNotNull(last);
                assertEquals("Input", nested.sourceOf(first, 0).node().name());
                assertSame(beforeLast, nested.sourceOf(last, 0).node());
            });
            awaitCanvas(diagram, figure -> figureButton(figure, "Back").doClick(0));
        }
    }

    @Test void notebookDisplayOpensEachNestedRepeatOccurrence() throws Exception {
        var identity = Model.builder().input(DataType.FLOAT32, 4).identity().build();
        var model = ControlFlow.repeat("outer", 2, ControlFlow.repeat("inner", 130, identity));
        var occurrences = model.structure().children();
        var diagram = notebookDiagram(model);
        var root = awaitCanvas(diagram, figure -> {});
        SwingUtilities.invokeAndWait(() -> {
            var first = root.nodeFor(occurrences.getFirst());
            var second = root.nodeFor(occurrences.getLast());
            assertNotNull(first);
            assertNotNull(second);
            assertSame(first, root.sourceOf(second, 0).node());
        });
        for (var occurrence : occurrences) {
            var inner = awaitCanvas(diagram, figure -> {
                var canvas = assertInstanceOf(NetworkCanvas.class, figure.snapshotView());
                figure.inspect(canvas.nodeFor(occurrence));
                figureButton(figure, "Open block").doClick(0);
            });
            SwingUtilities.invokeAndWait(() -> {
                var iterations = occurrence.children();
                var first = inner.nodeFor(iterations.getFirst());
                var previous = inner.nodeFor(iterations.get(128));
                var last = inner.nodeFor(iterations.getLast());
                assertNotNull(first);
                assertNotNull(previous);
                assertNotNull(last);
                assertEquals("Input", inner.sourceOf(first, 0).node().name());
                assertSame(previous, inner.sourceOf(last, 0).node());
            });
            var iteration = awaitCanvas(diagram, figure -> {
                figure.inspect(inner.nodeFor(occurrence.children().getLast()));
                var open = figureButton(figure, "Open block");
                assertTrue(open.isEnabled());
                open.doClick(0);
            });
            SwingUtilities.invokeAndWait(() -> {
                var identityUse = occurrence.children().getLast().children().getFirst();
                var operation = iteration.nodeFor(identityUse);
                assertNotNull(operation);
                assertEquals("Input", iteration.sourceOf(operation, 0).node().name());
            });
            awaitCanvas(diagram, figure -> figureButton(figure, "Back").doClick(0));
            awaitCanvas(diagram, figure -> figureButton(figure, "Back").doClick(0));
        }
    }

    private static NetworkCanvas notebookCanvas(Model model) throws Exception {
        return awaitCanvas(notebookDiagram(model), figure -> {});
    }

    private static NetworkDiagram notebookDiagram(Model model) throws Exception {
        var result = new AtomicReference<NetworkDiagram>();
        SwingUtilities.invokeAndWait(() -> {
            FigureOutput.begin(figure -> result.set(assertInstanceOf(NetworkDiagram.class, Figures.render(figure))));
            try {
                NotebookDisplay.show(model);
            } finally {
                FigureOutput.end();
            }
        });
        return result.get();
    }

    private static NetworkCanvas awaitCanvas(NetworkDiagram diagram, Consumer<NetworkDiagram> action) throws Exception {
        var ready = new CompletableFuture<Component>();
        SwingUtilities.invokeAndWait(() -> {
            action.accept(diagram);
            var scroll = (JScrollPane) ((BorderLayout) diagram.getLayout()).getLayoutComponent(BorderLayout.CENTER);
            var viewport = scroll.getViewport();
            ChangeListener readyWhenLaidOut = event -> {
                var view = viewport.getView();
                if (view instanceof NetworkCanvas) ready.complete(view);
                else if (view instanceof JTextArea error) ready.completeExceptionally(new AssertionError(error.getText()));
            };
            viewport.addChangeListener(readyWhenLaidOut);
            ready.whenComplete((view, error) -> viewport.removeChangeListener(readyWhenLaidOut));
            readyWhenLaidOut.stateChanged(null);
        });
        return assertInstanceOf(NetworkCanvas.class, ready.get(5, TimeUnit.SECONDS));
    }

    private static JButton figureButton(Container container, String label) {
        for (var child : container.getComponents()) {
            if (child instanceof JButton button && label.equals(button.getText())) return button;
            if (child instanceof Container nested) {
                var match = figureButton(nested, label);
                if (match != null) return match;
            }
        }
        return null;
    }

    @Test void disconnectKeepsExactAuthoredHandlesWhenAnAnonymousValueLosesItsOnlyWire() {
        var model = ModelEditorTest.withHistoricalMaxPool1dUses(Model.builder().input(DataType.FLOAT32, 1, 1, 4).maxPool1d(1)
                .named("selected").gather("ids", -1).input("ids", new TensorDescriptor(DataType.INT64, Shape.of(2))).build());
        var source = model.source().orElseThrow();
        var region = AuthoredRegion.from(source, source.structure()).getFirst();
        var use = region.uses().stream().filter(item -> item.layer().name().equals("selected")).findFirst().orElseThrow();
        var values = new AuthoredPorts(region.graph()).inputs(use);
        var expectedData = values.getFirst();
        var result = NetworkLayout.compute(region, Direction.RIGHT,
                Set.of(new AuthoredRegion.Inlet(use.useId().orElseThrow(), 0)));
        var input = result.nodes().getFirst();
        var selected = result.nodes().stream().filter(node -> node.structure() == use).findFirst().orElseThrow();
        var anonymous = result.nodes().stream().filter(node -> node.title().equals("Graph value #" + expectedData.value()))
                .findFirst().orElseThrow();

        for (int i = 0; i < region.inputs().size(); i++)
            assertEquals(region.inputs().get(i), result.authoredOutlets().get(input.output(i)));
        assertEquals(use.anchor().orElseThrow().result(), result.authoredOutlets().get(selected.output(0)));
        assertEquals(expectedData, result.authoredOutlets().get(anonymous.output(0)));
        assertEquals(region.graph().value(expectedData).descriptor(), selected.inputs().getFirst());
        assertTrue(selected.geometry().getPorts().getFirst().getIncomingEdges().isEmpty());
        var retained = selected.geometry().getPorts().get(1).getIncomingEdges().getFirst();
        assertEquals(values.get(1), result.authoredOutlets().get(retained.getSources().getFirst()));
    }

    @Test void keepsOuterConnectionsWhenShowingAColoredGroupInline() throws Exception {
        var ports = List.of(new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 16)));
        var op = new OnnxDiagram("slice", "Slice", ports, ports, List.of(),
                Map.of("input/0", "in:0", "onnxNode", "0"));
        var group = new OnnxDiagram("Preprocessing", "Group", ports, ports, List.of(op),
                Map.of("input/0", "out:0:source/prepare", "output/0", "out:0:slice", "onnxGroup", "Preprocessing"));
        var layer = new OnnxDiagram("recurrent", "LSTM", ports, ports, List.of(),
                Map.of("input/0", "out:0:Preprocessing", "onnxNode", "1"));
        var flow = new OnnxDiagram("condition", "If", ports, ports, List.of(),
                Map.of("input/0", "out:0:recurrent", "onnxNode", "2"));
        var preparation = new OnnxDiagram("source/prepare", "Identity", ports, ports, List.of(),
                Map.of("input/0", "in:0", "onnxNode", "3"));
        var model = new OnnxDrawing(new OnnxDiagram("source/", "Wired", ports, ports,
                List.of(group, preparation, layer, flow), Map.of("output/0", "out:0:condition"))).root();
        for (var direction : List.of(Direction.RIGHT, Direction.DOWN)) {
            var collapsed = NetworkLayout.compute(model, direction);
            var expanded = NetworkLayout.compute(model, direction, Set.of("Preprocessing"));
            var frame = expanded.nodes().get(2);
            assertNull(collapsed.nodes().get(2).contents());
            assertEquals(NetworkBlockStyle.GROUP, frame.style());
            assertEquals(NetworkBlockStyle.OP, frame.contents().nodes().get(2).style());
            assertEquals(NetworkBlockStyle.LAYER, expanded.nodes().get(4).style());
            assertEquals(NetworkBlockStyle.FLOW, expanded.nodes().get(5).style());
            assertEquals(5, collapsed.graph().getContainedEdges().size());
            assertEquals(5, expanded.graph().getContainedEdges().size());
            assertTrue(expanded.graph().getContainedEdges().stream().anyMatch(edge ->
                    ElkGraphUtil.getSourceNode(edge) == expanded.nodes().get(3).geometry()
                            && ElkGraphUtil.getTargetNode(edge) == frame.geometry()));
            assertEquals(2, frame.contents().graph().getContainedEdges().size());
            assertTrue(frame.geometry().getWidth() >= frame.contents().canvasSize().width + 2 * NetworkLayout.GROUP_INSET);
            SwingUtilities.invokeAndWait(() -> {
                var placed = new AtomicReference<Map<String, Point>>();
                var groupCanvas = new AtomicReference<NetworkCanvas>();
                var canvas = new NetworkCanvas(expanded, null, node -> {}, Map.of(), null, null,
                        new NetworkCanvas.Groups(scope -> {}, (scope, contents) -> {
                            contents.enableEditing(new NetworkCanvas.Editing((from, into) -> {}, into -> {},
                                    node -> {}, placed::set), node -> {}, scope, Map.of());
                            groupCanvas.set(contents);
                        }));
                canvas.setSize(canvas.getPreferredSize());
                canvas.doLayout();
                var inner = groupCanvas.get();
                inner.setSize(inner.getPreferredSize());
                inner.doLayout();
                var slice = java.util.Arrays.stream(inner.getComponents()).filter(JButton.class::isInstance)
                        .filter(component -> "slice".equals(component.getAccessibleContext().getAccessibleName())).findFirst().orElseThrow();
                var before = inner.placements();
                var outer = canvas.placements();
                int dx = direction == Direction.RIGHT ? 9 : 0;
                int dy = direction == Direction.DOWN ? 9 : 0;
                mouse(slice, MouseEvent.MOUSE_PRESSED, 15, 15);
                mouse(slice, MouseEvent.MOUSE_DRAGGED, 15 + dx, 15 + dy);
                mouse(slice, MouseEvent.MOUSE_RELEASED, 15, 15);
                var expected = new java.util.LinkedHashMap<>(before);
                var original = before.get("layer/slice");
                expected.put("layer/slice", new Point(original.x + dx, original.y + dy));
                assertEquals(expected, placed.get());
                assertEquals(outer, canvas.placements());
            });
        }
    }

    private static void mouse(Component component, int event, int x, int y) {
        int modifiers = event == MouseEvent.MOUSE_RELEASED ? 0 : InputEvent.BUTTON1_DOWN_MASK;
        int button = event == MouseEvent.MOUSE_DRAGGED ? MouseEvent.NOBUTTON : MouseEvent.BUTTON1;
        component.dispatchEvent(new MouseEvent(component, event, 0, modifiers, x, y, 1, false, button));
    }

    @Test void routesASharedInitializerFromOnePortAndShowsItsTypeAndShape() {
        var weights = List.of(new TensorDescriptor(DataType.FLOAT32, Shape.of(512, 128)));
        String name = "initializer/base_model.lstm_local.weight_hh_l0";
        var initializer = new OnnxDiagram(name, "Initializer", List.of(), weights, List.of(),
                Map.of("onnxInitializer", "base_model.lstm_local.weight_hh_l0"));
        var operations = new java.util.ArrayList<OnnxDiagram>();
        operations.add(initializer);
        for (int i = 0; i < 4; i++) {
            operations.add(new OnnxDiagram("slice_" + i, "Slice", weights, weights, List.of(),
                    Map.of("input/0", "out:0:" + name, "onnxNode", Integer.toString(i))));
        }
        var scalar = new io.github.pho001.synaptik.tensor.TensorDescriptor(DataType.INT64,
                io.github.pho001.synaptik.tensor.shape.Shape.of());
        assertEquals("int64 · scalar", NetworkLayout.initializerDetails(scalar));
        var root = new OnnxDrawing(new OnnxDiagram("ONNX graph", "Wired", List.of(), List.of(), operations, Map.of())).root();

        for (var direction : List.of(Direction.RIGHT, Direction.DOWN)) {
            var graph = NetworkLayout.compute(root, direction);
            var source = graph.nodes().get(2);
            assertEquals(NetworkBlockStyle.INITIALIZER, source.style());
            assertEquals("weight_hh_l0", source.displayTitle());
            assertEquals("float32 · 512 × 128", source.displayParameters());
            var edges = graph.graph().getContainedEdges();
            assertEquals(4, edges.size());
            for (var edge : edges) assertSame(source.output(0), ElkGraphUtil.getSourcePort(edge));
        }
    }

    @Test void showsOperationTypesAndKeepsOnlyMeaningfulNamesInTheSubtitle() {
        var model = Model.builder().input(DataType.FLOAT32, 1, 16)
                .linear(8).named("classifier").linear(2).build();
        var graph = NetworkLayout.compute(model.structure(), Direction.DOWN);
        assertEquals("Input", graph.nodes().getFirst().displayTitle());
        var automatic = graph.nodes().get(2);
        assertEquals("Linear", automatic.displayTitle());
        assertEquals("16 → 8", automatic.displayParameters());
        assertEquals("", automatic.displaySubtitle());
        var named = graph.nodes().get(3);
        assertEquals("Linear", named.displayTitle());
        assertEquals("8 → 2", named.displayParameters());
        assertEquals("classifier", named.displaySubtitle());
    }

    @Test void showsSpatialKernelAndPoolingWindowInTheirAxisOrder() {
        var oneAxis = Model.builder().input(DataType.FLOAT32, 1, 2, 20).conv1d(4, 5).build();
        var twoAxes = Model.builder().input(DataType.FLOAT32, 1, 2, 16, 24)
                .named("extract").conv2d(4, 3, 5).maxPool2d(2, 3).relu().build();
        var threeAxes = Model.builder().input(DataType.FLOAT32, 1, 2, 16, 20, 24).conv3d(4, 3, 5, 7).build();
        assertEquals("Kernel 5", NetworkLayout.compute(oneAxis.structure(), Direction.DOWN).nodes().get(2).displayParameters());
        var graph = NetworkLayout.compute(twoAxes.structure(), Direction.RIGHT);
        assertEquals("Kernel 3 × 5", graph.nodes().get(2).displayParameters());
        assertEquals("extract", graph.nodes().get(2).displaySubtitle());
        assertEquals("Window 2 × 3", graph.nodes().get(3).displayParameters());
        assertEquals("", graph.nodes().get(4).displayParameters());
        assertEquals("Kernel 3 × 5 × 7",
                NetworkLayout.compute(threeAxes.structure(), Direction.DOWN).nodes().get(2).displayParameters());
    }

    @Test void routesTheResidualJoinThroughDifferentPortsInBothDirections() {
        var hidden = Model.builder().input(DataType.FLOAT32, 1, 6).linear(6).relu().build();
        var model = Model.builder().input(DataType.FLOAT32, 1, 6).residual("hidden", hidden).build();
        var scope = model.structure().children().getFirst();
        for (var direction : List.of(Direction.RIGHT, Direction.DOWN)) {
            var result = NetworkLayout.compute(scope, direction);
            var edges = result.graph().getContainedEdges();
            assertEquals(4, result.nodes().size());
            assertEquals(4, edges.size());
            var skip = edges.stream().filter(edge -> edge.getLabels().getFirst().getText().startsWith("skip")).findFirst().orElseThrow();
            var add = ElkGraphUtil.getTargetNode(skip);
            var main = edges.stream().filter(edge -> edge != skip && ElkGraphUtil.getTargetNode(edge) == add)
                    .findFirst().orElseThrow();
            assertNotSame(ElkGraphUtil.getTargetPort(skip), ElkGraphUtil.getTargetPort(main));
            assertEquals(direction == Direction.RIGHT ? PortSide.WEST : PortSide.NORTH,
                    ElkGraphUtil.getTargetPort(skip).getProperty(CoreOptions.PORT_SIDE));
            assertTrue(skip.getSections().getFirst().getBendPoints().size() >= 2);
            var input = ElkGraphUtil.getSourceNode(skip);
            var output = result.nodes().get(1).geometry();
            assertTrue(direction == Direction.RIGHT ? input.getX() < output.getX() : input.getY() < output.getY());
        }
    }

    @Test void fansOutOneInputAndJoinsTheBranchesAtAnExplicitMerge() {
        var model = Model.builder().input(DataType.FLOAT32, 1, 6)
                .fork("features").branch("left", branch -> branch.linear(3))
                .branch("right", branch -> branch.linear(3)).concat(1).build();
        var result = NetworkLayout.compute(model.structure().children().getFirst(), Direction.RIGHT);
        var edges = result.graph().getContainedEdges();
        var input = result.nodes().getFirst().geometry();
        var merge = result.nodes().stream().filter(node -> node.kind().equals("Concat")).findFirst().orElseThrow();
        var branches = edges.stream().filter(edge -> ElkGraphUtil.getSourceNode(edge) == input).toList();
        assertEquals(2, branches.size());
        assertSame(ElkGraphUtil.getSourcePort(branches.getFirst()), ElkGraphUtil.getSourcePort(branches.getLast()));
        assertEquals(2, edges.stream().filter(edge -> ElkGraphUtil.getTargetNode(edge) == merge.geometry()).count());
    }
}
