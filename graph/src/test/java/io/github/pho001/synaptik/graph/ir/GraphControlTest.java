package io.github.pho001.synaptik.graph.ir;

import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.ScanBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.RecurrentDirection;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Optional;
import java.util.OptionalInt;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class GraphControlTest {
    private static final TensorDescriptor FLOAT = descriptor(DataType.FLOAT64, Shape.scalar());
    private static final TensorDescriptor INT = descriptor(DataType.INT64, Shape.scalar());
    private static final TensorDescriptor BOOL = descriptor(DataType.BOOL, Shape.scalar());

    @Test void aliasRolesCountAsPortsButNotAsRepeatedPhysicalRegionOutputs() {
        GraphRegion sourceTrue = region(List.of(FLOAT, INT), List.of(BOOL), List.of(0, 0), List.of(2, 0, 2));
        var results = new ArrayList<>(sourceTrue.results());
        var residuals = new ArrayList<>(sourceTrue.residuals());
        GraphRegion whenTrue = new GraphRegion(sourceTrue.graph(), results, residuals);
        results.clear(); residuals.clear();
        GraphRegion whenFalse = region(List.of(FLOAT, INT), List.of(FLOAT), List.of(0, 0), List.of(2));
        GraphOperation.If operation = new GraphOperation.If(whenTrue, whenFalse);
        Graph graph = outer(operation, List.of(BOOL, FLOAT, INT), List.of(FLOAT, FLOAT, BOOL, FLOAT, BOOL, FLOAT));
        assertEquals(6, graph.node(new NodeId(0)).outputs().size());
        assertEquals(2, whenTrue.graph().outputs().size());
        assertThrows(IllegalArgumentException.class, () -> operation.validateArity(3, 3));
        Graph wrongOrder = new Graph(whenTrue.graph().values(), whenTrue.graph().nodes(),
                whenTrue.graph().inputs(), List.of(id(2), id(0)));
        assertThrows(IllegalArgumentException.class,
                () -> new GraphRegion(wrongOrder, whenTrue.results(), whenTrue.residuals()));
        assertThrows(IllegalArgumentException.class,
                () -> new GraphRegion(whenTrue.graph(), List.of(id(99)), whenTrue.residuals()));
        assertThrows(IllegalArgumentException.class,
                () -> new GraphRegion(whenTrue.graph(), List.of(), whenTrue.residuals()));
        assertThrows(UnsupportedOperationException.class, () -> whenTrue.results().clear());
        assertThrows(UnsupportedOperationException.class, () -> whenTrue.residuals().clear());
    }

    @Test void ifChecksIndependentFormalResultAndOuterResidualDescriptors() {
        GraphRegion whenTrue = region(List.of(FLOAT), List.of(BOOL), List.of(0), List.of(1));
        GraphRegion whenFalse = region(List.of(FLOAT), List.of(INT), List.of(0), List.of(1));
        GraphOperation.If operation = new GraphOperation.If(whenTrue, whenFalse);
        Graph graph = outer(operation, List.of(BOOL, FLOAT), List.of(FLOAT, BOOL, INT));
        assertEquals(List.of(FLOAT, BOOL, INT),
                graph.outputs().stream().map(graph::value).map(GraphValue::descriptor).toList());
        assertThrows(IllegalArgumentException.class, () -> new GraphOperation.If(whenTrue,
                region(List.of(INT), List.of(), List.of(0), List.of())));
        assertThrows(IllegalArgumentException.class, () -> new GraphOperation.If(whenTrue,
                region(List.of(FLOAT), List.of(INT), List.of(1), List.of())));
        assertThrows(IllegalArgumentException.class, () -> new GraphOperation.If(whenTrue,
                region(List.of(FLOAT), List.of(), List.of(0, 0), List.of())));
        assertThrows(IllegalArgumentException.class,
                () -> outer(operation, List.of(FLOAT, FLOAT), List.of(FLOAT, BOOL, INT)));
        assertThrows(IllegalArgumentException.class, () -> outer(operation,
                List.of(descriptor(DataType.BOOL, Shape.of(1)), FLOAT), List.of(FLOAT, BOOL, INT)));
        assertThrows(IllegalArgumentException.class,
                () -> outer(operation, List.of(BOOL, INT), List.of(FLOAT, BOOL, INT)));
        assertThrows(IllegalArgumentException.class,
                () -> outer(operation, List.of(BOOL, FLOAT), List.of(FLOAT, INT, BOOL)));
    }

    @Test void whileChecksPredicateCarryAndBothIndependentFormalTuples() {
        GraphRegion condition = region(List.of(FLOAT, INT), List.of(BOOL), List.of(2), List.of());
        GraphRegion body = region(List.of(FLOAT, INT), List.of(), List.of(0), List.of());
        GraphOperation.While operation = new GraphOperation.While(condition, body, 1);
        Graph graph = outer(operation, List.of(FLOAT, INT), List.of(FLOAT));
        assertEquals(FLOAT, graph.value(graph.outputs().getFirst()).descriptor());
        assertThrows(IllegalArgumentException.class, () -> new GraphOperation.While(condition, body, 0));
        assertThrows(IllegalArgumentException.class, () -> new GraphOperation.While(condition, body, 3));
        assertThrows(IllegalArgumentException.class, () -> new GraphOperation.While(
                region(List.of(FLOAT, FLOAT), List.of(BOOL), List.of(2), List.of()), body, 1));
        assertThrows(IllegalArgumentException.class, () -> new GraphOperation.While(condition,
                region(List.of(FLOAT, INT), List.of(), List.of(1), List.of()), 1));
        assertThrows(IllegalArgumentException.class, () -> new GraphOperation.While(
                region(List.of(FLOAT, INT), List.of(BOOL), List.of(2, 2), List.of()), body, 1));
        assertThrows(IllegalArgumentException.class, () -> new GraphOperation.While(
                region(List.of(FLOAT, INT), List.of(descriptor(DataType.BOOL, Shape.of(1))), List.of(2), List.of()), body, 1));
        assertThrows(IllegalArgumentException.class, () -> new GraphOperation.While(
                region(List.of(FLOAT, INT), List.of(FLOAT), List.of(2), List.of()), body, 1));
        assertThrows(IllegalArgumentException.class, () -> new GraphOperation.While(
                region(List.of(FLOAT, INT), List.of(BOOL), List.of(2), List.of(0)), body, 1));
        assertThrows(IllegalArgumentException.class, () -> new GraphOperation.While(condition,
                region(List.of(FLOAT, INT), List.of(), List.of(0), List.of(1)), 1));
        assertThrows(IllegalArgumentException.class, () -> outer(operation, List.of(FLOAT, FLOAT), List.of(FLOAT)));
        assertThrows(IllegalArgumentException.class, () -> outer(operation, List.of(FLOAT, INT), List.of(INT)));
        assertThrows(IllegalArgumentException.class, () -> operation.validateArity(2, 2));
    }

    @Test void scanCountsRoleAliasesAndKeepsLengthsOutsideTheBodyFormalTuple() {
        GraphRegion body = region(List.of(FLOAT, FLOAT, INT), List.of(), List.of(0, 1), List.of(0, 0));
        var axes = new ArrayList<>(List.of(OptionalInt.of(0)));
        GraphOperation.Scan operation = new GraphOperation.Scan(body, 1, 1, 1, 1, true, true, 1, axes, Optional.empty());
        axes.clear();
        TensorDescriptor sequence = descriptor(DataType.FLOAT64, Shape.of(3));
        TensorDescriptor lengths = descriptor(DataType.INT64, Shape.of(1));
        Graph graph = outer(operation, List.of(FLOAT, sequence, INT, lengths), List.of(FLOAT, sequence, sequence, sequence));
        assertEquals(4, graph.node(new NodeId(0)).outputs().size());
        assertThrows(IllegalArgumentException.class, () -> operation.validateArity(5, 4));
        assertThrows(IllegalArgumentException.class, () -> operation.validateArity(4, 3));
        assertThrows(IllegalArgumentException.class, () -> outer(operation,
                List.of(INT, sequence, INT, lengths), List.of(FLOAT, sequence, sequence, sequence)));
        assertThrows(IllegalArgumentException.class, () -> outer(operation,
                List.of(FLOAT, sequence, FLOAT, lengths), List.of(FLOAT, sequence, sequence, sequence)));
        assertThrows(IllegalArgumentException.class, () -> outer(operation,
                List.of(FLOAT, sequence, INT, lengths), List.of(INT, sequence, sequence, sequence)));
        assertThrows(IllegalArgumentException.class, () -> new GraphOperation.Scan(
                region(List.of(FLOAT, FLOAT, INT, lengths), List.of(), List.of(0, 1), List.of()),
                1, 1, 1, 1, false, true, 1, List.of(OptionalInt.of(0)), Optional.empty()));
        assertThrows(UnsupportedOperationException.class, () -> operation.sequenceRowAxes().clear());
    }

    @Test void scanRejectsInvalidRoleAndRowHeadersWithoutEvaluatingLengths() {
        GraphRegion body = region(List.of(FLOAT, FLOAT), List.of(), List.of(0), List.of());
        assertThrows(IllegalArgumentException.class, () -> scan(body, -1, 1, 0, 0, false, 0, List.of()));
        assertThrows(IllegalArgumentException.class, () -> scan(body, 1, 0, 0, 0, false, 0, List.of()));
        assertThrows(IllegalArgumentException.class, () -> scan(body, 1, 1, -1, 0, false, 0, List.of()));
        assertThrows(IllegalArgumentException.class, () -> scan(body, 1, 1, 0, -1, false, 0, List.of()));
        assertThrows(IllegalArgumentException.class, () -> scan(body, 0, 2, 0, 0, false, 0, List.of()));
        assertThrows(IllegalArgumentException.class, () -> scan(body, 1, 1, 0, 1, false, 0, List.of()));
        assertThrows(IllegalArgumentException.class, () -> scan(body, 1, 1, 0, 0, true, -1, List.of(OptionalInt.empty())));
        assertThrows(IllegalArgumentException.class, () -> scan(body, 1, 1, 0, 0, true, 2, List.of(OptionalInt.empty())));
        assertThrows(IllegalArgumentException.class, () -> scan(body, 1, 1, 0, 0, true, 1, List.of()));
        assertThrows(IllegalArgumentException.class, () -> scan(body, 1, 1, 0, 0, true, 1, List.of(OptionalInt.of(-1))));
        assertThrows(IllegalArgumentException.class, () -> scan(body, 1, 1, 0, 0, false, 1, List.of()));
        assertThrows(IllegalArgumentException.class, () -> scan(body, 1, 1, 0, 0, false, 0, List.of(OptionalInt.empty())));
        assertThrows(IllegalArgumentException.class, () -> scan(
                region(List.of(FLOAT, INT), List.of(), List.of(1), List.of()), 1, 1, 0, 0, false, 0, List.of()));
        GraphOperation.Scan emissionsOnly = scan(region(List.of(FLOAT), List.of(), List.of(0, 0), List.of()),
                0, 1, 0, 2, false, 0, List.of());
        assertThrows(IllegalArgumentException.class, () -> emissionsOnly.validateArity(1, 1));
    }

    @Test void primitiveRejectsEveryFrontendBodyButPreservesBodylessStructuredParameters() {
        Tensor formal = Tensor.input(DataType.FLOAT64, Shape.scalar());
        FunctionBody function = new FunctionBody(List.of(formal), List.of(formal));
        ScanBody scan = new ScanBody(List.of(), List.of(formal), List.of(), List.of(), List.of(formal));
        for (Operation operation : List.of(new StructuredOperation.If(function, function),
                new StructuredOperation.While(function, function, 1),
                new StructuredOperation.Scan(scan, false, false, 0, List.of())))
            assertThrows(IllegalArgumentException.class, () -> new GraphOperation.Primitive(operation));
        List<Operation> bodyless = List.of(new StructuredOperation.RngState(Long.MIN_VALUE, -1),
                new StructuredOperation.Dropout(-0.0), new StructuredOperation.Rnn(RecurrentDirection.REVERSE),
                new StructuredOperation.Gru(RecurrentDirection.FORWARD), new StructuredOperation.Lstm(RecurrentDirection.REVERSE));
        for (Operation operation : bodyless) {
            Graph graph = outer(new GraphOperation.Primitive(operation), List.of(), List.of(FLOAT));
            assertSame(operation, ((GraphOperation.Primitive) graph.node(new NodeId(0)).operation()).operation());
        }
        StructuredOperation.Dropout dropout = (StructuredOperation.Dropout) bodyless.get(1);
        assertEquals(Double.doubleToRawLongBits(-0.0), Double.doubleToRawLongBits(dropout.probability()));
    }

    private static GraphOperation.Scan scan(GraphRegion body, int carry, int sequence, int invariant, int emission,
                                            boolean lengthAware, int rowCarry, List<OptionalInt> axes) {
        return new GraphOperation.Scan(body, carry, sequence, invariant, emission, false, lengthAware,
                rowCarry, axes, Optional.empty());
    }

    private static GraphRegion region(List<TensorDescriptor> formals, List<TensorDescriptor> constants,
                                      List<Integer> results, List<Integer> residuals) {
        var values = new ArrayList<GraphValue>();
        var nodes = new ArrayList<GraphNode>();
        var inputs = new ArrayList<ValueId>();
        for (TensorDescriptor formal : formals) {
            ValueId id = id(values.size());
            values.add(new GraphValue(id, formal));
            inputs.add(id);
        }
        for (TensorDescriptor constant : constants) {
            ValueId id = id(values.size());
            values.add(new GraphValue(id, constant));
            nodes.add(new GraphNode(new NodeId(nodes.size()), new GraphOperation.Primitive(
                    new Operation.Full(constant.shape(), ScalarValue.zero(constant.dataType()))), List.of(), List.of(id)));
        }
        List<ValueId> resultIds = results.stream().map(GraphControlTest::id).toList();
        List<ValueId> residualIds = residuals.stream().map(GraphControlTest::id).toList();
        var outputs = new LinkedHashSet<>(resultIds);
        outputs.addAll(residualIds);
        return new GraphRegion(new Graph(values, nodes, inputs, List.copyOf(outputs)), resultIds, residualIds);
    }

    private static Graph outer(GraphOperation operation, List<TensorDescriptor> inputs, List<TensorDescriptor> outputs) {
        var values = new ArrayList<GraphValue>();
        var inputIds = new ArrayList<ValueId>();
        var outputIds = new ArrayList<ValueId>();
        for (TensorDescriptor input : inputs) {
            ValueId id = id(values.size());
            values.add(new GraphValue(id, input));
            inputIds.add(id);
        }
        for (TensorDescriptor output : outputs) {
            ValueId id = id(values.size());
            values.add(new GraphValue(id, output));
            outputIds.add(id);
        }
        return new Graph(values, List.of(new GraphNode(new NodeId(0), operation, inputIds, outputIds)), inputIds, outputIds);
    }

    private static TensorDescriptor descriptor(DataType type, Shape shape) { return new TensorDescriptor(type, shape); }
    private static ValueId id(int value) { return new ValueId(value); }
}
