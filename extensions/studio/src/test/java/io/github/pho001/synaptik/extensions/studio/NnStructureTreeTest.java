package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.jline.utils.WCWidth;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class NnStructureTreeTest {
    private static final TensorDescriptor F32 = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));

    @Test void foldsDeclaredConditionalsLoopsRepeatsAndNestedModelsInOrder() {
        var conditional = node("choose", "If", List.of(leaf("true"), leaf("false")));
        var loop = node("loop", "While", List.of(leaf("condition"), leaf("body")));
        var scan = node("scan", "Scan", List.of(leaf("step")));
        var repeat = node("repeat", "Repeat", List.of(node("nested", "Model", List.of(leaf("dense")))));
        var tree = new NnStructureTree(node("root", "Model", List.of(conditional, loop, scan, repeat, leaf("opaque"))));
        assertEquals(List.of("root", "choose", "loop", "scan", "repeat", "opaque"), names(tree));
        tree.handle(key(TuiConsole.Kind.DOWN), 6);
        tree.handle(character(' '), 6);
        assertEquals(List.of("root", "choose", "true", "false", "loop", "scan", "repeat", "opaque"), names(tree));
        assertEquals("choose", tree.selectedStructure().layer().name());
        tree.handle(key(TuiConsole.Kind.DOWN), 6);
        tree.handle(character('-'), 6);
        assertEquals("choose", tree.selectedStructure().layer().name());
        assertEquals(6, tree.visibleNodes().size());
        tree.handle(key(TuiConsole.Kind.DOWN), 6);
        tree.handle(character('+'), 6);
        assertTrue(names(tree).containsAll(List.of("condition", "body")));
        tree.search("dense");
        assertEquals(List.of("root", "repeat", "nested", "dense"), names(tree));
        tree.handle(key(TuiConsole.Kind.END), 6);
        assertEquals("Custom", tree.selectedStructure().layer().kind());
        tree.search("step");
        assertEquals(List.of("root", "scan", "step"), names(tree));
    }

    @Test void cachedFlatteningSurvivesIdleFramesSelectionAndHorizontalScrolling() {
        var tree = new NnStructureTree(node("root", "Model", List.of(node("block", "Model", List.of(leaf("child"))))));
        var cached = tree.visibleNodes();
        tree.lines(80, 9);
        tree.handle(key(TuiConsole.Kind.TIMEOUT), 9);
        tree.handle(key(TuiConsole.Kind.DOWN), 9);
        tree.handle(key(TuiConsole.Kind.RIGHT), 9);
        assertSame(cached, tree.visibleNodes());
        assertEquals(8, tree.left());
        tree.handle(character('+'), 9);
        assertNotSame(cached, tree.visibleNodes());
        tree.search("child");
        var searched = tree.visibleNodes();
        tree.search("child");
        tree.lines(80, 9);
        assertSame(searched, tree.visibleNodes());
    }

    @Test void countsCanonicalSharedStateOnceWithoutLosingDeclaredLinks() {
        var weight = new StateEntry("shared/weight", StateRole.PARAMETER, F32);
        var buffer = new StateEntry("running", StateRole.BUFFER,
                new TensorDescriptor(DataType.INT64, Shape.scalar()));
        var schema = new StateSchema(List.of(weight, buffer));
        var shared = new ModelStructure(new LayerInfo("shared", "Dense", List.of(F32), List.of(F32),
                List.of(weight.name(), weight.name())), List.of(), Map.of("bias", "false"));
        var root = new ModelStructure(new LayerInfo("root", "Model", List.of(F32), List.of(F32),
                List.of(weight.name(), buffer.name())), List.of(shared, shared), Map.of("mode", "declared"));
        var tree = new NnStructureTree(root);
        assertEquals(List.of(weight, buffer), tree.selectedStates(schema));
        String details = String.join("\n", tree.selectedDetails(tree.selectedStates(schema)));
        assertTrue(details.contains("Unique referenced state in this subtree: 2 (shared links counted once)"));
        assertTrue(details.contains("PARAMETER: 1 unique tensors, 6 elements, 24 logical bytes"));
        assertTrue(details.contains("BUFFER: 1 unique tensors, 1 elements, 8 logical bytes"));
        assertTrue(details.contains("config mode: declared"));
        tree.handle(key(TuiConsole.Kind.DOWN), 10);
        String child = String.join("\n", tree.selectedDetails(tree.selectedStates(schema)));
        assertTrue(child.contains("Direct canonical state links: 2"));
        assertEquals(2, tree.selectedDetails(tree.selectedStates(schema)).stream()
                .filter(line -> line.equals("state -> shared/weight")).count());
        assertTrue(child.contains("Unique referenced state in this subtree: 1"));
        assertTrue(child.contains("input[0]: TensorDescriptor[dataType=FLOAT32, shape=Shape[2, 3]]"));
        assertTrue(child.contains("config bias: false"));
    }

    @Test void searchesRealConfigurationDescriptorsAndStateLinksRetainingOnlyAncestorContext() {
        var dense = new ModelStructure(new LayerInfo("dense", "Dense", List.of(F32), List.of(F32), List.of("weights/canonical")),
                List.of(), Map.of("activation", "GELU"));
        var tree = new NnStructureTree(node("root", "Model", List.of(dense, leaf("other"))));
        for (String term : List.of("gelu", "FLOAT32", "canonical")) {
            tree.search(term);
            assertEquals(List.of("root", "dense"), names(tree));
        }
        tree.search("missing");
        assertTrue(tree.visibleNodes().isEmpty());
        tree.handle(key(TuiConsole.Kind.END), 3);
        tree.handle(character(' '), 3);
        assertTrue(tree.lines(60, 5).isEmpty());
        tree.search("");
        assertEquals(List.of("root", "dense", "other"), names(tree));
    }

    @Test void indexesAndDisplaysVeryDeepStructureWithoutRecursiveTraversalOrHugeIndentation() {
        ModelStructure root = leaf("deep-target");
        for (int i = 0; i < 20_000; i++) root = node("scope-" + i, "Model", List.of(root));
        var tree = new NnStructureTree(root);
        assertEquals(2, tree.visibleNodes().size());
        tree.search("deep-target");
        assertEquals(20_001, tree.visibleNodes().size());
        tree.handle(key(TuiConsole.Kind.END), 7);
        assertEquals("deep-target", tree.selectedStructure().layer().name());
        assertEquals(" ".repeat(20), tree.rowWindow(tree.selected(), 0, 20));
        assertTrue(tree.rowWindow(tree.selected(), 40_000, 80).contains("deep-target"));
        assertEquals("", tree.rowWindow(tree.selected(), Integer.MAX_VALUE - 1, 80));
        var lines = tree.lines(80, 7);
        assertEquals(7, lines.size());
        assertTrue(lines.stream().allMatch(line -> line.columnLength() <= 80));
        tree.handle(character('-'), 7);
        assertEquals("scope-0", tree.selectedStructure().layer().name());
        assertEquals(20_000, tree.visibleNodes().size());
    }

    @Test void reachesOffscreenSelectionsAndPagesWithoutChangingTheCachedTree() {
        var children = new ArrayList<ModelStructure>();
        for (int i = 0; i < 2_000; i++) children.add(leaf("layer-" + i));
        var tree = new NnStructureTree(node("root", "Model", children));
        var cached = tree.visibleNodes();
        tree.handle(key(TuiConsole.Kind.END), 5);
        assertEquals("layer-1999", tree.selectedStructure().layer().name());
        assertEquals(1_996, tree.top());
        assertTrue(String.join("\n", tree.lines(100, 5)).contains("> │ · Custom layer-1999"));
        tree.handle(key(TuiConsole.Kind.PAGE_UP), 5);
        assertEquals("layer-1994", tree.selectedStructure().layer().name());
        tree.handle(key(TuiConsole.Kind.RIGHT), 5);
        tree.handle(key(TuiConsole.Kind.HOME), 5);
        assertEquals(0, tree.left());
        assertEquals(0, tree.top());
        assertSame(cached, tree.visibleNodes());
    }

    @Test void clipsUnicodeMetadataAndSearchNoticesSafelyAtDisplayCellBoundaries() {
        var tree = new NnStructureTree(leaf("界a\u0301😀\033[2J\r\u202eend"));
        assertEquals("界a\u0301😀", tree.rowWindow(0, 9, 5));
        assertEquals(" a\u0301😀", tree.rowWindow(0, 10, 4));
        tree.search("\u202e");
        for (String line : tree.lines(31, 5).stream().map(Object::toString).toList()) {
            assertFalse(line.contains("\033"));
            assertFalse(line.contains("\r"));
            assertFalse(line.contains("\u202e"));
            assertTrue(line.codePoints().map(cp -> Math.max(0, WCWidth.wcwidth(cp))).sum() <= 31);
        }
    }

    private static List<String> names(NnStructureTree tree) {
        var names = new ArrayList<String>();
        for (int row = 0; row < tree.visibleNodes().size(); row++) names.add(tree.rowWindow(row, 0, 300)
                .stripLeading().replaceFirst("^[▾▸·] ", "").split(" \\| ", 2)[0].split(" ", 2)[1]);
        return names;
    }
    private static ModelStructure leaf(String name) { return node(name, "Custom", List.of()); }
    private static ModelStructure node(String name, String kind, List<ModelStructure> children) {
        return new ModelStructure(new LayerInfo(name, kind, List.of(), List.of(), List.of()), children, Map.of());
    }
    private static TuiConsole.Key key(TuiConsole.Kind kind) { return new TuiConsole.Key(kind, 0); }
    private static TuiConsole.Key character(char value) { return new TuiConsole.Key(TuiConsole.Kind.CHARACTER, value); }
}
