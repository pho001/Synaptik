package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StateBinding;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.NodeId;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.operation.Operation;
import java.util.BitSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.concurrent.atomic.AtomicInteger;
import org.jline.terminal.Size;
import org.junit.jupiter.api.Test;
import static io.github.pho001.synaptik.extensions.studio.InspectorContent.*;
import static io.github.pho001.synaptik.extensions.studio.ModelInspectionFixture.*;
import static org.junit.jupiter.api.Assertions.*;

class ModelDetailsTest {
    @Test void layerSectionsDistinguishDirectWeightsFromChildStateAndKeepCompleteTensorMetadata() {
        var document = capturedDocument("model");
        var child = structure().children().getFirst();
        var states = document.model().state().schema().entries();
        var details = ModelDetails.block(child, states);
        assertEquals(List.of("Node properties", "Attributes", "Inputs (1)", "Outputs (1)", "Weights (1)"),
                details.sections().stream().map(Section::title).toList());
        assertTrue(details.lines().contains("Type: Dense"));
        assertTrue(details.lines().contains(WEIGHT + ": float32[2,3]"));
        assertTrue(details.lines().contains("24 B"));
        var parent = new ModelStructure(new LayerInfo("parent", "Sequential", List.of(F32), List.of(F32), List.of()),
                List.of(child), Map.of());
        var inherited = ModelDetails.block(parent, states);
        assertFalse(inherited.sections().stream().anyMatch(section -> section.title().startsWith("Weights")));
        assertTrue(inherited.lines().contains("Weight tensors: 1"));
        assertFalse(inherited.lines().stream().anyMatch(line -> line.contains("TensorDescriptor")));
    }

    @Test void serializedConfigurationKeepsNestedListsAndQuotedCommasAndExplicitFieldsWin() {
        var attributes = ModelDetails.attributes(Map.of("configuration",
                "Settings[axes=[1, 2], nested=Inner[x=1, y=2], label=\"a,b\", groups=1]", "groups", "4"));
        assertEquals(List.of(new Field("axes", "[1, 2]"), new Field("nested", "Inner[x=1, y=2]"),
                new Field("label", "\"a,b\""), new Field("groups", "4")), attributes);
        assertEquals(List.of(new Field("configuration", "opaque[a,b]")), ModelDetails.attributes(Map.of("configuration", "opaque[a,b]")));
        assertEquals(List.of(new Field("configuration", "broken[x=[1,2]")), ModelDetails.attributes(Map.of("configuration", "broken[x=[1,2]")));
    }

    @Test void irAttributesComeFromRecordsAndPortsUseOnlyStoredCanonicalBindings() {
        var input = new ValueId(0);
        var weight = new ValueId(1);
        var output = new ValueId(2);
        var graph = new Graph(List.of(new GraphValue(input, F32), new GraphValue(weight, F32), new GraphValue(output, F32)),
                List.of(new GraphNode(new NodeId(0), new GraphOperation.Primitive(new Operation.Sum(List.of(), true)),
                        List.of(input), List.of(output))), List.of(input, weight), List.of(output));
        var fixture = capturedDocument("model");
        var inference = new StatefulGraph(new CapturedGraph(graph, graph.outputs(), List.of()), fixture.model().state().schema(),
                List.of(new StateBinding(1, OptionalInt.empty())), 1);
        var document = ArtifactInspection.from(new ModelArtifact(new ModelProgram(inference, Optional.empty(), Map.of(),
                Optional.empty(), Optional.empty()), fixture.model().state()), null, "primitive");
        var operation = ModelDetails.operation(document, document.roots().getFirst(), 0);
        assertTrue(operation.lines().contains("axes: []"));
        assertTrue(operation.lines().contains("keepDimensions: true"));
        assertFalse(operation.lines().stream().anyMatch(line -> line.contains("(List)") || line.contains("(boolean)")));
        var bound = ModelDetails.region(fixture, fixture.roots().getFirst());
        assertTrue(bound.lines().contains(WEIGHT + ": float32[2,3]"));
        assertTrue(bound.lines().contains("input[0]: float32[2,3]"));
        assertTrue(bound.lines().contains("output[0]: float32[2,3]"));
        // A graph with the same descriptors but no ownership cannot inherit canonical state.
        assertThrows(IllegalArgumentException.class, () -> ModelDetails.operation(fixture, document.roots().getFirst(), 0));
    }

    @Test void richRowsFitTinyWidthsSanitizeMetadataAndPreserveDistinctStyles() {
        var content = new Builder().section("Properties\033[2J\u202e", List.of(
                new Field("Name", "界a\u0301\033[2J\u202e"), new Field("veryLongAttributeName", "very/long/path/with/no/spaces"),
                new Tensor("weight", "float32[100,16,26,26]", "16 KiB"))).build();
        for (int width : new int[]{0, 1, 2, 3, 8, 18, 36, 48}) {
            var rows = content.render(width, new BitSet(), 0, false).lines();
            for (var row : rows) {
                assertTrue(row.columnLength() <= Math.max(1, width), width + ": " + row);
                assertFalse(row.toString().contains("\033"));
                assertFalse(row.toString().contains("\u202e"));
            }
        }
        var rows = content.render(48, new BitSet(), 0, false).lines();
        assertEquals(TuiTheme.style(TuiTheme.Role.HEADER), rows.getFirst().styleAt(0));
        var property = rows.stream().filter(line -> line.toString().contains("Name")).findFirst().orElseThrow();
        assertEquals(TuiTheme.style(TuiTheme.Role.MUTED), property.styleAt(property.toString().indexOf("Name")));
        assertEquals(TuiTheme.style(TuiTheme.Role.TEXT), property.styleAt(property.toString().indexOf("界")));
    }

    @Test void sectionFoldingAndFocusSurviveNestedProvidersAndResetForAnotherNode() {
        var content = new Builder().section("Properties", List.of(new Field("Name", "dense")))
                .section("Weights (1)", List.of(new Tensor(WEIGHT, "float32[2,3]", "24 B"))).build();
        var selected = new AtomicInteger();
        var workspace = new StudioWorkspace(new TuiNavigation());
        var parent = new StudioWorkspace.Details(() -> new StudioWorkspace.DetailContent(selected.get(), "Selection", content));
        workspace.setDetails(parent);
        var size = Size.of(150, 30);
        var child = TuiView.page(List.of("MODEL"), TuiShortcuts.of("Enter details"), "", 0, 80, 24);
        workspace.focus(StudioWorkspace.Focus.DETAILS);
        workspace.handle(key(TuiConsole.Kind.TAB), size);
        workspace.handle(key(TuiConsole.Kind.TIMEOUT), size);
        workspace.handle(key(TuiConsole.Kind.ENTER), size);
        String folded = text(workspace, child, size);
        assertTrue(folded.contains("▸ Weights (1)"));
        assertFalse(folded.contains(WEIGHT));
        var nested = new StudioWorkspace.Details(() -> new StudioWorkspace.DetailContent("nested", "Nested", content));
        workspace.setDetails(nested);
        assertTrue(text(workspace, child, size).contains(WEIGHT));
        workspace.setDetails(parent);
        assertEquals(folded, text(workspace, child, size));
        workspace.handle(key(TuiConsole.Kind.RIGHT), size);
        assertTrue(text(workspace, child, size).contains(WEIGHT));
        workspace.handle(key(TuiConsole.Kind.LEFT), size);
        selected.incrementAndGet();
        assertTrue(text(workspace, child, size).contains(WEIGHT));
        workspace.handle(key(TuiConsole.Kind.ESCAPE), size);
        assertEquals(StudioWorkspace.Focus.CONTENT, workspace.focus());
        assertTrue(text(workspace, child, Size.of(60, 20)).contains("MODEL"));
        workspace.handle(key(TuiConsole.Kind.F6), Size.of(60, 20));
        assertTrue(text(workspace, child, Size.of(60, 20)).contains(WEIGHT));
    }

    private static TuiConsole.Key key(TuiConsole.Kind kind) { return new TuiConsole.Key(kind, 0); }
    private static String text(StudioWorkspace workspace, TuiFrame child, Size size) {
        return String.join("\n", workspace.render(child, null, size).frame().lines());
    }
}
