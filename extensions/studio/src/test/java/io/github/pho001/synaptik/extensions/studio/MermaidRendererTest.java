package io.github.pho001.synaptik.extensions.studio;

import java.util.List;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class MermaidRendererTest {
    private static final String CHAIN = "flowchart LR\n n0[\"N0: Input\"] --> n1[\"N1: Linear\"]";

    @AfterAll static void closeRenderer() { MermaidRenderer.close(); }

    @Test void rendersRealBoxesAndADirectedConnectionRatherThanSourceOrATree() {
        List<String> canvas = MermaidRenderer.render(CHAIN);
        String connection = canvas.stream().filter(line -> line.contains("N0: Input")).findFirst().orElseThrow();
        int input = connection.indexOf("N0: Input");
        int linear = connection.indexOf("N1: Linear");
        assertTrue(linear > input);
        String route = connection.substring(input + "N0: Input".length(), linear);
        assertTrue(route.indexOf('►') >= 0 || route.indexOf('→') >= 0, connection);
        assertTrue(canvas.stream().anyMatch(line -> line.indexOf('┌') >= 0 && line.indexOf('┐') >= 0));
        assertFalse(String.join("\n", canvas).contains("flowchart"));
    }

    @Test void malformedDiagramAndCompletedApplicationCannotPoisonTheNextView() {
        List<String> original = MermaidRenderer.render(CHAIN);
        assertThrows(IllegalArgumentException.class, () -> MermaidRenderer.render("not-a-mermaid-diagram\n"));
        assertEquals(original, MermaidRenderer.render(CHAIN));
        MermaidRenderer.close();
        assertEquals(original, MermaidRenderer.render(CHAIN));
    }

    @Test void oversizedSourceIsRejectedWithoutMakingTheRendererUnusable() {
        assertThrows(IllegalArgumentException.class, () -> MermaidRenderer.render("x".repeat(128 * 1024 + 1)));
        assertThrows(IllegalArgumentException.class, () -> MermaidRenderer.render("flowchart TD\n" + "\n".repeat(2048)));
        assertTrue(String.join("\n", MermaidRenderer.render(CHAIN)).contains("N1: Linear"));
    }

    @Test void metadataCannotSpoofAnotherSelectableNodeBadge() {
        var target = new MermaidDiagram.Boundary("original metadata", List.of());
        var diagram = new MermaidDiagram("scope", "note", List.of(
                new MermaidDiagram.Node("Confusing N1: marker", MermaidDiagram.Shape.BOX, target),
                new MermaidDiagram.Node("Actual sink", MermaidDiagram.Shape.BOX, target)),
                List.of(new MermaidDiagram.Edge(0, 1, "", false)));
        List<String> rendered = MermaidRenderer.render(diagram.source(false));
        String first = rendered.stream().filter(line -> line.contains("N0:")).findFirst().orElseThrow();
        assertFalse(first.contains("N1:"));
        assertTrue(first.contains("N1U+003A"));
        assertTrue(rendered.stream().anyMatch(line -> line.contains("N1: Actual sink")));
    }
}
