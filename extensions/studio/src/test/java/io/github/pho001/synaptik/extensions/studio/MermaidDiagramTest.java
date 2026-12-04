package io.github.pho001.synaptik.extensions.studio;

import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class MermaidDiagramTest {
    @Test void maliciousMetadataCannotEscapeNodesEdgesOrTerminalCellsAndTargetsKeepOriginalDetails() {
        String original = "界😀a\u0301\u001b[31m\n\"] --> rogue[\"<br/>|&#34;\\`" + "x".repeat(300);
        var target = new MermaidDiagram.Boundary(original, List.of());
        var nodes = new ArrayList<>(List.of(new MermaidDiagram.Node(original, MermaidDiagram.Shape.BOX, target),
                new MermaidDiagram.Node("decision", MermaidDiagram.Shape.DECISION, target)));
        var edges = new ArrayList<>(List.of(new MermaidDiagram.Edge(0, 1, "\"|\nrogue --> n0", true)));
        var diagram = new MermaidDiagram("title", "note", nodes, edges);
        nodes.clear();
        edges.clear();
        String source = diagram.source(false);
        assertEquals(4, source.lines().count());
        assertTrue(source.startsWith("flowchart TD\n"));
        assertTrue(source.contains("n0[\"N0: "));
        assertTrue(source.contains("n1{\"N1: decision\"}"));
        assertTrue(source.contains("U+754C"));
        assertTrue(source.contains("U+1F600"));
        assertTrue(source.contains("U+0301"));
        assertTrue(source.contains("U+001B"));
        assertFalse(source.contains("\u001b"));
        assertFalse(source.contains("<br/>"));
        assertFalse(source.contains("&#34;"));
        assertTrue(source.codePoints().allMatch(code -> code == '\n' || code >= 32 && code <= 126));
        assertTrue(diagram.nodes().getFirst().label().contains("shortened; details"));
        assertTrue(diagram.nodes().getFirst().label().length() <= 112);
        assertEquals(original, ((MermaidDiagram.Boundary) diagram.nodes().getFirst().target()).name());
        assertThrows(UnsupportedOperationException.class, () -> diagram.nodes().clear());
        assertThrows(UnsupportedOperationException.class, () -> diagram.edges().clear());
    }

    @Test void sizeLimitsFailExplicitlyInsteadOfTruncatingSemanticNodesOrEdges() {
        var node = new MermaidDiagram.Node("long metadata ".repeat(20), MermaidDiagram.Shape.BOX,
                new MermaidDiagram.State("weight"));
        var edge = new MermaidDiagram.Edge(0, 1, "long dependency metadata ".repeat(20), false);
        assertThrows(IllegalArgumentException.class, () -> new MermaidDiagram("scope", "note",
                java.util.Collections.nCopies(257, node), List.of()));
        assertThrows(IllegalArgumentException.class, () -> new MermaidDiagram("scope", "note", List.of(node, node),
                java.util.Collections.nCopies(1025, edge)));
        var largeSource = new MermaidDiagram("scope", "note", java.util.Collections.nCopies(256, node),
                java.util.Collections.nCopies(1024, edge));
        var failure = assertThrows(IllegalArgumentException.class, () -> largeSource.source(false));
        assertTrue(failure.getMessage().contains("128 KiB"));
        assertTrue(failure.getMessage().contains("No dependencies were omitted"));
    }

    @Test void endpointsCannotReferToUnrenderedNodes() {
        var node = new MermaidDiagram.Node("one", MermaidDiagram.Shape.BOX, new MermaidDiagram.State("weight"));
        assertThrows(IllegalArgumentException.class, () -> new MermaidDiagram("title", "note", List.of(node),
                List.of(new MermaidDiagram.Edge(0, 1, "lost dependency", false))));
        assertThrows(IllegalArgumentException.class, () -> new MermaidDiagram("title", "note", List.of(node),
                List.of(new MermaidDiagram.Edge(-1, 0, "lost dependency", false))));
    }
}
