package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.extensions.workbench.ui.graph.NetworkBlockStyle;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.awt.Component;
import java.awt.Point;
import java.awt.event.InputEvent;
import java.awt.event.MouseEvent;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicReference;
import javax.swing.JButton;
import javax.swing.SwingUtilities;
import org.eclipse.elk.core.options.CoreOptions;
import org.eclipse.elk.core.options.Direction;
import org.eclipse.elk.core.options.PortSide;
import org.eclipse.elk.graph.util.ElkGraphUtil;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

class NetworkLayoutTest {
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
        var ports = Model.builder().input(DataType.FLOAT32, 1, 16).identity().build().inputDescriptors();
        var op = new ModelStructure(new LayerInfo("slice", "Slice", ports, ports, List.of()), List.of(),
                Map.of("input/0", "in:0", "onnxNode", "0"));
        var group = new ModelStructure(new LayerInfo("Preprocessing", "Group", ports, ports, List.of()), List.of(op),
                Map.of("input/0", "out:0:source/prepare", "output/0", "out:0:slice", "onnxGroup", "Preprocessing"));
        var layer = new ModelStructure(new LayerInfo("recurrent", "LSTM", ports, ports, List.of()), List.of(),
                Map.of("input/0", "out:0:Preprocessing", "onnxNode", "1"));
        var flow = new ModelStructure(new LayerInfo("condition", "If", ports, ports, List.of()), List.of(),
                Map.of("input/0", "out:0:recurrent", "onnxNode", "2"));
        var preparation = new ModelStructure(new LayerInfo("source/prepare", "Identity", ports, ports, List.of()), List.of(),
                Map.of("input/0", "in:0", "onnxNode", "3"));
        var model = new ModelStructure(new LayerInfo("source/", "Wired", ports, ports, List.of()),
                List.of(group, preparation, layer, flow), Map.of("output/0", "out:0:condition"));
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
                canvas.select(canvas.nodeFor(op));
                canvas.select(null);
            });
        }
    }

    private static void mouse(Component component, int event, int x, int y) {
        int modifiers = event == MouseEvent.MOUSE_RELEASED ? 0 : InputEvent.BUTTON1_DOWN_MASK;
        int button = event == MouseEvent.MOUSE_DRAGGED ? MouseEvent.NOBUTTON : MouseEvent.BUTTON1;
        component.dispatchEvent(new MouseEvent(component, event, 0, modifiers, x, y, 1, false, button));
    }

    @Test void routesASharedInitializerFromOnePortAndShowsItsTypeAndShape() {
        var weights = Model.builder().input(DataType.FLOAT32, 512, 128).identity().build().inputDescriptors();
        String name = "initializer/base_model.lstm_local.weight_hh_l0";
        var initializer = new ModelStructure(new LayerInfo(name, "Initializer", List.of(), weights, List.of()), List.of(),
                Map.of("onnxInitializer", "base_model.lstm_local.weight_hh_l0"));
        var operations = new java.util.ArrayList<ModelStructure>();
        operations.add(initializer);
        for (int i = 0; i < 4; i++) {
            operations.add(new ModelStructure(new LayerInfo("slice_" + i, "Slice", weights, weights, List.of()), List.of(),
                    Map.of("input/0", "out:0:" + name, "onnxNode", Integer.toString(i))));
        }
        var scalar = new io.github.pho001.synaptik.tensor.TensorDescriptor(DataType.INT64,
                io.github.pho001.synaptik.tensor.shape.Shape.of());
        assertEquals("int64 · scalar", NetworkLayout.initializerDetails(scalar));
        var root = new ModelStructure(new LayerInfo("ONNX graph", "Wired", List.of(), List.of(), List.of()), operations, Map.of());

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
