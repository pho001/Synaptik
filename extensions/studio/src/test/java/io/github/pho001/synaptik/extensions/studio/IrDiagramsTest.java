package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StateBinding;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.NodeId;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class IrDiagramsTest {
    private static final TensorDescriptor F64 = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());
    private static final TensorDescriptor BOOL = new TensorDescriptor(DataType.BOOL, Shape.scalar());

    @Test void multiOutputRepeatedOperandsAndBothWindowBoundariesKeepEveryIncidentDependency() {
        var document = conditionalDocument();
        var region = document.roots().getFirst();
        var adapter = new IrDiagrams(document, region);
        var page = adapter.page(1, 1);
        assertTrue(page.title().contains("1-1 / 4"));
        assertPortEdge(page, 0, 3, "import result 0 = %3", true);
        assertPortEdge(page, 0, 4, "import result 1 = %4", true);
        assertPortEdge(page, 1, 3, "operand 0 = %3", false);
        assertPortEdge(page, 1, 4, "operand 1 = %4", false);
        assertPortEdge(page, 1, 5, "result 0 = %5", true);
        assertPortEdge(page, 2, 5, "export to operand 0 = %5", false);
        assertPortEdge(page, 2, 5, "export to operand 1 = %5", false);
        assertPortEdge(page, 3, 5, "export to operand 0 = %5", false);
        assertTrue(page.nodes().stream().anyMatch(node -> node.label().contains("External operation 0 (before window)")));
        assertTrue(page.nodes().stream().anyMatch(node -> node.label().contains("External operation 2 (after window)")));
        // Starting on the producer page keeps both canonical siblings, even though only later consumers use them.
        var first = adapter.page(0, 1);
        assertPortEdge(first, 0, 3, "result 0 = %3", true);
        assertPortEdge(first, 0, 4, "result 1 = %4", true);
        assertPortEdge(first, 1, 3, "export to operand 0 = %3", false);
        assertPortEdge(first, 1, 4, "export to operand 1 = %4", false);
        for (var diagram : List.of(page, first)) {
            for (var edge : diagram.edges()) {
                if (edge.label().contains("result 0 = %3")) assertEquals(0, edge.outputPort());
                if (edge.label().contains("result 1 = %4")) assertEquals(1, edge.outputPort());
            }
            for (boolean horizontal : List.of(false, true)) assertFalse(MermaidRenderer.render(diagram, horizontal).lines().isEmpty());
        }
    }

    @Test void rootStateBindingsAreTypedAndNeverGuessedForSameShapedInputsOrNestedAliases() {
        var document = conditionalDocument();
        var root = document.roots().getFirst();
        var diagram = new IrDiagrams(document, root).page(0, 24);
        assertTrue(port(diagram, 2).stateName().isPresent());
        assertEquals("weight", port(diagram, 2).stateName().orElseThrow());
        assertTrue(port(diagram, 1).stateName().isEmpty());
        var child = document.children(root).getFirst();
        var nested = new IrDiagrams(document, child).page(0, 24);
        assertTrue(nested.nodes().stream().filter(node -> node.target() instanceof MermaidDiagram.Port)
                .map(node -> (MermaidDiagram.Port) node.target()).allMatch(target -> target.stateName().isEmpty()));
        assertTrue(nested.edges().stream().anyMatch(edge -> edge.label().equals("input-output alias")));
        assertTrue(nested.nodes().stream().anyMatch(node -> node.label().contains("bound from state input weight")));
    }

    @Test void publicationOnlyInputAliasesAndConstantOnlyGraphsKeepTheirRealPorts() {
        var alias = document(new Graph(values(F64, F64), List.of(), List.of(id(0), id(1)), List.of(id(1), id(0))), false);
        var aliasDiagram = new IrDiagrams(alias, alias.roots().getFirst()).page(0, 24);
        assertEquals(2, aliasDiagram.edges().size());
        for (var edge : aliasDiagram.edges()) {
            assertEquals("input-output alias", edge.label());
            var from = (MermaidDiagram.Port) aliasDiagram.nodes().get(edge.from()).target();
            var to = (MermaidDiagram.Port) aliasDiagram.nodes().get(edge.to()).target();
            assertEquals(from.value(), to.value());
            assertTrue(to.role().contains("public output"));
        }
        var graph = new Graph(values(F64), List.of(primitive(0,
                new Operation.Full(Shape.scalar(), ScalarValue.float64(9)), List.of(), List.of(id(0)))), List.of(), List.of(id(0)));
        var constant = document(graph, false);
        var constantDiagram = new IrDiagrams(constant, constant.roots().getFirst()).page(0, 24);
        assertPortEdge(constantDiagram, 0, 0, "result 0 = %0", true);
        assertTrue(constantDiagram.edges().stream().anyMatch(edge -> edge.label().equals("publication")));
    }

    @Test void nestedSemanticResultAndSavedResidualAliasesKeepEveryPublicationRole() {
        var branch = new Graph(values(F64), List.of(), List.of(id(0)), List.of(id(0)));
        var boundary = new GraphRegion(branch, List.of(id(0), id(0)), List.of(id(0)));
        var graph = new Graph(values(BOOL, F64, F64, F64, F64, F64), List.of(
                new GraphNode(new NodeId(0), new GraphOperation.If(boundary, boundary),
                        List.of(id(0), id(1)), List.of(id(2), id(3), id(4), id(5)))),
                List.of(id(0), id(1)), List.of(id(2), id(3), id(4), id(5)));
        var document = document(graph, false);
        var child = document.children(document.roots().getFirst()).getFirst();
        var diagram = new IrDiagrams(document, child).page(0, 24);
        var publication = diagram.nodes().stream().map(MermaidDiagram.Node::target)
                .filter(target -> target instanceof MermaidDiagram.Port port && port.role().startsWith("region output"))
                .map(target -> (MermaidDiagram.Port) target).findFirst().orElseThrow();
        assertTrue(publication.role().contains("semantic result 0"));
        assertTrue(publication.role().contains("semantic result 1"));
        assertTrue(publication.role().contains("saved residual 0"));
        assertTrue(diagram.edges().stream().anyMatch(edge -> edge.label().equals("input-output alias")));
    }

    private static ArtifactInspection conditionalDocument() {
        var branch = new Graph(values(F64, F64), List.of(), List.of(id(0), id(1)), List.of(id(0), id(1)));
        var boundary = new GraphRegion(branch, branch.outputs(), List.of());
        var graph = new Graph(values(BOOL, F64, F64, F64, F64, F64, F64, F64), List.of(
                new GraphNode(new NodeId(0), new GraphOperation.If(boundary, boundary), List.of(id(0), id(1), id(2)), List.of(id(3), id(4))),
                primitive(1, new Operation.Add(), List.of(id(3), id(4)), List.of(id(5))),
                primitive(2, new Operation.Add(), List.of(id(5), id(5)), List.of(id(6))),
                primitive(3, new Operation.Neg(), List.of(id(5)), List.of(id(7)))),
                List.of(id(0), id(1), id(2)), List.of(id(1), id(6), id(7)));
        return document(graph, true);
    }

    private static ArtifactInspection document(Graph graph, boolean state) {
        var schema = new StateSchema(state ? List.of(new StateEntry("weight", StateRole.PARAMETER, F64)) : List.of());
        var captured = new CapturedGraph(graph, graph.outputs(), List.of());
        var stored = new StatefulGraph(captured, schema,
                state ? List.of(new StateBinding(2, OptionalInt.empty())) : List.of(), graph.outputs().size());
        var model = new ModelArtifact(new ModelProgram(stored, Optional.empty(), Map.of()),
                StateSnapshot.of(schema, state ? Map.of("weight", new byte[8]) : Map.of()));
        return ArtifactInspection.from(model, null, "detached");
    }
    private static void assertPortEdge(MermaidDiagram diagram, int operation, int value, String label, boolean result) {
        assertTrue(diagram.edges().stream().anyMatch(edge -> {
            var from = diagram.nodes().get(result ? edge.from() : edge.to()).target();
            var to = diagram.nodes().get(result ? edge.to() : edge.from()).target();
            return from instanceof MermaidDiagram.Operation op && op.nodeIndex() == operation
                    && to instanceof MermaidDiagram.Port port && port.value().value() == value && edge.label().equals(label);
        }), "missing dependency " + label);
    }
    private static MermaidDiagram.Port port(MermaidDiagram diagram, int value) {
        return diagram.nodes().stream().map(MermaidDiagram.Node::target)
                .filter(target -> target instanceof MermaidDiagram.Port port && port.value().value() == value)
                .map(target -> (MermaidDiagram.Port) target).findFirst().orElseThrow();
    }
    private static List<GraphValue> values(TensorDescriptor... descriptors) {
        var values = new ArrayList<GraphValue>();
        for (int i = 0; i < descriptors.length; i++) values.add(new GraphValue(id(i), descriptors[i]));
        return values;
    }
    private static GraphNode primitive(int index, Operation operation, List<ValueId> inputs, List<ValueId> outputs) {
        return new GraphNode(new NodeId(index), new GraphOperation.Primitive(operation), inputs, outputs);
    }
    private static ValueId id(int value) { return new ValueId(value); }
}
