package io.github.pho001.synaptik.graph.ir;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class GraphEditTest {
    private static final TensorDescriptor DATA = f(2, 4, 8);
    private static final TensorDescriptor OTHER = f(5, 6, 8);
    private static final TensorDescriptor BEFORE = f(2, 3, 8);
    private static final TensorDescriptor IDS = new TensorDescriptor(DataType.INT64, Shape.of(3));
    private static final TensorDescriptor BOOL = new TensorDescriptor(DataType.BOOL, Shape.scalar());

    @Test void axisAndLaterOperandRetypeBothIfBranchesWithoutChangingThePublishedRoles() {
        var graph = graph();
        var movedAxis = GraphEdit.replace(graph, n(0), gather(0), List.of(v(0), v(1)));
        assertEquals(f(3, 4, 8), movedAxis.graph().value(v(5)).descriptor());
        var connected = GraphEdit.replace(movedAxis.graph(), movedAxis.node(n(0)), gather(0), List.of(v(6), v(1)));
        var rewritten = connected.graph();
        var lookup = rewritten.node(connected.node(n(0)));
        var conditional = assertInstanceOf(GraphOperation.If.class, rewritten.node(connected.node(n(1))).operation());
        assertTrue(connected.node(n(2)).value() < lookup.id().value(), "producer must precede its new consumer");
        assertEquals(List.of(v(6), v(1)), lookup.inputs());
        assertEquals(graph.inputs(), rewritten.inputs());
        assertEquals(graph.outputs(), rewritten.outputs());
        assertEquals(f(3, 6, 8), rewritten.value(connected.value(v(5))).descriptor());
        for (var region : List.of(conditional.whenTrue(), conditional.whenFalse())) {
            assertEquals(f(3, 6, 8), region.graph().value(region.graph().inputs().getFirst()).descriptor());
            assertEquals(f(3, 6, 8), region.graph().value(region.results().getFirst()).descriptor());
        }
        assertEquals(BEFORE, graph.value(v(5)).descriptor());
    }

    @Test void refusesACycleAnAbsentOperandAndNonIntegralIndices() {
        var graph = graph();
        var cycle = assertThrows(IllegalArgumentException.class,
                () -> GraphEdit.replace(graph, n(0), gather(1), List.of(v(5), v(1))));
        assertTrue(cycle.getMessage().contains("cycle"), cycle::getMessage);
        assertThrows(IllegalArgumentException.class,
                () -> GraphEdit.replace(graph, n(0), gather(1), List.of(v(17), v(1))));
        var indices = assertThrows(IllegalArgumentException.class,
                () -> GraphEdit.replace(graph, n(0), gather(1), List.of(v(0), v(2))));
        assertTrue(indices.getMessage().contains("indices"), indices::getMessage);
        assertEquals(List.of(v(0), v(1)), graph.node(n(0)).inputs());
    }

    @Test void descriptorRecipeRetypesOnlyItsOccurrenceOfASharedBranch() {
        var branch = aliasAndFull();
        var region = new GraphRegion(branch, branch.outputs(), List.of());
        var graph = new Graph(List.of(new GraphValue(v(0), BOOL), new GraphValue(v(1), f(2)), new GraphValue(v(2), f(2))),
                List.of(new GraphNode(n(0), new GraphOperation.If(region, region), List.of(v(0), v(1)), List.of(v(2)))),
                List.of(v(0), v(1)), List.of(v(2)));
        var recipe = new GraphEdit.DescriptorRecipe(v(1), descriptor -> fullRecipe(descriptor, descriptor.dataType()));
        var recipes = Map.of(List.of(new GraphEdit.Region(n(0), "whenTrue")), Map.of(n(1), recipe));

        var failure = assertThrows(IllegalArgumentException.class,
                () -> GraphEdit.retypeInputs(graph, List.of(BOOL, f(3)), recipes, List.of()));
        assertTrue(failure.getMessage().contains("if result descriptors"), failure::getMessage);
    }

    @Test void rejectsDescriptorRecipeThatAdvertisesTheWrongFullDtype() {
        var graph = aliasAndFull();
        var recipe = new GraphEdit.DescriptorRecipe(v(1), descriptor -> fullRecipe(descriptor, DataType.INT64));
        var recipes = Map.of(List.<GraphEdit.Region>of(), Map.of(n(1), recipe));

        var failure = assertThrows(IllegalArgumentException.class,
                () -> GraphEdit.retypeInputs(graph, List.of(f(3)), recipes, List.of()));
        assertTrue(failure.getMessage().contains("Invalid stored primitive result in a descriptor recipe"), failure::getMessage);
    }

    @Test void refusesStructuredDescriptorRecipesWithAnInvalidNestedResult() {
        var graph = aliasAndFull();
        var recipe = new GraphEdit.DescriptorRecipe(v(1), descriptor -> {
            var wrong = fullRecipe(descriptor, DataType.INT64);
            var correct = fullRecipe(new TensorDescriptor(DataType.INT64, descriptor.shape()), DataType.INT64);
            var yes = new GraphRegion(wrong, wrong.outputs(), List.of());
            var no = new GraphRegion(correct, correct.outputs(), List.of());
            var result = wrong.value(v(0)).descriptor();
            return new Graph(List.of(new GraphValue(v(0), BOOL), new GraphValue(v(1), result)),
                    List.of(new GraphNode(n(0), full(BOOL), List.of(), List.of(v(0))),
                            new GraphNode(n(1), new GraphOperation.If(yes, no), List.of(v(0)), List.of(v(1)))),
                    List.of(), List.of(v(1)));
        });
        var recipes = Map.of(List.<GraphEdit.Region>of(), Map.of(n(1), recipe));
        var error = assertThrows(IllegalArgumentException.class,
                () -> GraphEdit.retypeInputs(graph, List.of(f(3)), recipes, List.of()));
        assertTrue(error.getMessage().contains("Descriptor recipes cannot contain structured operations"), error::getMessage);
    }

    private static Graph aliasAndFull() {
        var descriptor = f(2);
        return new Graph(List.of(new GraphValue(v(0), descriptor), new GraphValue(v(1), descriptor),
                new GraphValue(v(2), descriptor)),
                List.of(new GraphNode(n(0), new GraphOperation.Alias(), List.of(v(0)), List.of(v(1))),
                        new GraphNode(n(1), full(descriptor), List.of(), List.of(v(2)))),
                List.of(v(0)), List.of(v(2)));
    }

    private static Graph fullRecipe(TensorDescriptor descriptor, DataType publishedType) {
        return new Graph(List.of(new GraphValue(v(0), new TensorDescriptor(publishedType, descriptor.shape()))),
                List.of(new GraphNode(n(0), full(descriptor), List.of(), List.of(v(0)))), List.of(), List.of(v(0)));
    }

    private static GraphOperation full(TensorDescriptor descriptor) {
        return new GraphOperation.Primitive(new Operation.Full(descriptor.shape(), ScalarValue.zero(descriptor.dataType())));
    }

    private static Graph graph() {
        var branch = new Graph(List.of(new GraphValue(v(0), BEFORE), new GraphValue(v(1), BEFORE)),
                List.of(new GraphNode(n(0), new GraphOperation.Alias(), List.of(v(0)), List.of(v(1)))), List.of(v(0)), List.of(v(1)));
        var region = new GraphRegion(branch, List.of(v(1)), List.of());
        return new Graph(List.of(new GraphValue(v(0), DATA), new GraphValue(v(1), IDS), new GraphValue(v(2), OTHER),
                new GraphValue(v(3), BOOL), new GraphValue(v(4), BEFORE), new GraphValue(v(5), BEFORE), new GraphValue(v(6), OTHER)),
                List.of(new GraphNode(n(0), gather(1), List.of(v(0), v(1)), List.of(v(4))),
                        new GraphNode(n(1), new GraphOperation.If(region, region), List.of(v(3), v(4)), List.of(v(5))),
                        new GraphNode(n(2), new GraphOperation.Alias(), List.of(v(2)), List.of(v(6)))),
                List.of(v(0), v(1), v(2), v(3)), List.of(v(5), v(6)));
    }

    private static GraphOperation gather(int axis) { return new GraphOperation.Primitive(new IndexOperation.Gather(axis)); }
    private static TensorDescriptor f(long... shape) { return new TensorDescriptor(DataType.FLOAT32, Shape.of(shape)); }
    private static ValueId v(int i) { return new ValueId(i); }
    private static NodeId n(int i) { return new NodeId(i); }
}
