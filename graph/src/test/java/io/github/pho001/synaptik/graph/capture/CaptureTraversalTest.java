package io.github.pho001.synaptik.graph.capture;

import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.graph.ir.GraphScanActivity;
import io.github.pho001.synaptik.graph.ir.NodeId;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.tensor.DropoutResult;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.GraphRngState;
import io.github.pho001.synaptik.tensor.If;
import io.github.pho001.synaptik.tensor.Scan;
import io.github.pho001.synaptik.tensor.ScanBody;
import io.github.pho001.synaptik.tensor.ScanResult;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.TopKResult;
import io.github.pho001.synaptik.tensor.While;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.ScanActivity;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;

import static org.junit.jupiter.api.Assertions.*;

final class CaptureTraversalTest {
    @Test
    void preservesIdentityOccurrencesRepeatedOperandsAndDeterministicEncounterOrder() {
        Tensor left = input(), right = input(), leafRoot = input();
        Tensor shared = right.add(left);
        Tensor equalButDistinct = right.add(left);
        Tensor repeated = shared.mul(shared);
        List<Tensor> roots = List.of(repeated, leafRoot, equalButDistinct, left, shared);

        CaptureTraversal.Result captured = capture(roots);
        Graph graph = captured.graph();
        assertEquals(ids(0, 1, 4), graph.inputs());
        assertEquals(ids(3, 4, 5, 1, 2), graph.outputs());
        assertEquals(3, graph.nodes().size());
        assertEquals(ids(2, 2), graph.nodes().get(1).inputs());
        assertEquals(graph.nodes().get(0).operation(), graph.nodes().get(2).operation());
        assertNotEquals(captured.values().get(shared), captured.values().get(equalButDistinct));
        assertSame(left.descriptor(), graph.value(new ValueId(1)).descriptor());
        assertEquals(graph, capture(roots).graph());
        assertEquals(new ValueId(0), capture(List.of(input())).graph().inputs().getFirst());
    }

    @Test
    void retainsUnusedExplicitInputsAndRejectsUndeclaredOrNonleafDeclarations() {
        Tensor left = input(), right = input(), unused = input();
        Tensor output = left.sub(right);
        CaptureTraversal.Result captured = CaptureTraversal.capture(List.of(output),
                Optional.of(List.of(unused, right, left)));
        assertEquals(ids(0, 1, 2), captured.graph().inputs());
        assertEquals(ids(2, 1), captured.graph().nodes().getFirst().inputs());
        assertEquals(new ValueId(0), captured.values().get(unused));
        assertEquals(ids(3), captured.graph().outputs());
        assertThrows(IllegalArgumentException.class,
                () -> CaptureTraversal.capture(List.of(output), Optional.of(List.of(left))));
        assertThrows(IllegalArgumentException.class,
                () -> CaptureTraversal.capture(List.of(output), Optional.of(List.of(left, right, left))));
        assertThrows(IllegalArgumentException.class,
                () -> CaptureTraversal.capture(List.of(output), Optional.of(List.of(output))));
        assertThrows(IllegalArgumentException.class,
                () -> CaptureTraversal.capture(List.of(left), Optional.of(List.of())));
    }

    @Test
    void includesEveryCanonicalMultioutputSlotEvenWhenOnlyTheLastIsRequested() {
        Tensor source = Tensor.input(DataType.FLOAT32, Shape.of(5));
        TopKResult top = source.topK(3, 0);
        CaptureTraversal.Result captured = capture(List.of(top.indices()));
        assertEquals(ids(1, 2), captured.graph().nodes().getFirst().outputs());
        assertEquals(ids(2), captured.graph().outputs());
        assertEquals(new ValueId(1), captured.values().get(top.values()));
        assertSame(top.values().descriptor(), captured.graph().value(new ValueId(1)).descriptor());
        assertEquals(ids(2, 1), capture(List.of(top.indices(), top.values())).graph().outputs());
    }

    @Test
    void preservesOpaqueRngWordsStateEdgesAndHiddenDropoutSiblings() {
        Tensor source = input();
        DropoutResult first = source.dropout(-0.0, GraphRngState.initial(Long.MIN_VALUE, -1));
        DropoutResult second = source.dropout(.25, first.nextState());
        TensorProducer firstProducer = producer(first.output());
        CaptureTraversal.Result captured = capture(List.of(second.output()));
        Graph graph = captured.graph();
        assertEquals(3, graph.nodes().size());
        assertEquals(new StructuredOperation.RngState(Long.MIN_VALUE, -1),
                primitive(graph.nodes().get(0).operation()));
        assertEquals(ids(2, 3, 4), graph.nodes().get(1).outputs());
        assertEquals(ids(0, 4), graph.nodes().get(2).inputs());
        assertEquals(DataType.BOOL, graph.value(new ValueId(3)).descriptor().dataType());
        assertEquals(new ValueId(4), captured.values().get(firstProducer.output(2)));
        assertEquals(Double.doubleToRawLongBits(-0.0), Double.doubleToRawLongBits(
                ((StructuredOperation.Dropout) primitive(graph.nodes().get(1).operation())).probability()));
    }

    @Test
    void capturesSamplerStateChainsAndRetainsUnrequestedSampleSiblings() {
        var initial = GraphRngState.initial(Long.MIN_VALUE, -1);
        var first = initial.uniform(Shape.scalar(), DataType.FLOAT16);
        var second = first.nextState().normal(Shape.of(0, 3), DataType.FLOAT64);
        CaptureTraversal.Result captured = capture(List.of(second.nextState().tensor()));
        Graph graph = captured.graph();
        assertTrue(graph.inputs().isEmpty());
        assertEquals(3, graph.nodes().size());
        assertEquals(new StructuredOperation.RandomUniform(Shape.scalar(), DataType.FLOAT16),
                primitive(graph.nodes().get(1).operation()));
        assertEquals(new StructuredOperation.RandomNormal(Shape.of(0, 3), DataType.FLOAT64),
                primitive(graph.nodes().get(2).operation()));
        assertEquals(ids(1, 2), graph.nodes().get(1).outputs());
        assertEquals(ids(2), graph.nodes().get(2).inputs());
        assertEquals(ids(3, 4), graph.nodes().get(2).outputs());
        assertEquals(new ValueId(1), captured.values().get(first.output()));
        assertEquals(new ValueId(3), captured.values().get(second.output()));
    }

    @Test
    void preservesFullScalarRawBitsAcrossEveryScalarRepresentation() {
        List<ScalarValue> scalars = List.of(
                ScalarValue.float64(Double.longBitsToDouble(0xfff8000000000123L)),
                ScalarValue.float64(-0.0),
                ScalarValue.float32(Float.intBitsToFloat(0xffc00123)),
                ScalarValue.float32(-0.0f),
                ScalarValue.bfloat16Bits((short) 0xffc5),
                ScalarValue.float16Bits((short) 0xfe55),
                ScalarValue.float8E4m3Bits((byte) 0xff),
                ScalarValue.float8E5m2Bits((byte) 0xfe),
                ScalarValue.int32(Integer.MIN_VALUE),
                ScalarValue.int64(Long.MIN_VALUE + 7),
                ScalarValue.bool(true), ScalarValue.bool(false));
        List<Tensor> roots = scalars.stream().map(value -> Tensor.full(Shape.of(2), value)).toList();
        Graph graph = capture(roots).graph();
        assertTrue(graph.inputs().isEmpty());
        assertEquals(scalars.size(), graph.nodes().size());
        for (int i = 0; i < scalars.size(); i++) {
            Operation.Full full = assertInstanceOf(Operation.Full.class, primitive(graph.nodes().get(i).operation()));
            assertSame(scalars.get(i), full.value());
            assertEquals(scalars.get(i), full.value());
        }
    }

    @Test
    void capturesDeepOrdinaryChainsWithoutRecursiveTraversal() {
        int depth = 30_000;
        Tensor root = input();
        for (int i = 0; i < depth; i++) root = root.neg();
        Graph graph = capture(List.of(root)).graph();
        assertEquals(depth, graph.nodes().size());
        assertEquals(ids(depth), graph.outputs());
        assertEquals(ids(depth - 1), graph.nodes().getLast().inputs());
    }

    @Test
    void preservesAliasRolesUnusedFormalsAndIndependentScopesForReusedNestedTemplates() {
        Tensor formal = input(), unused = input();
        Tensor local = formal.neg();
        FunctionBody branch = new FunctionBody(List.of(formal, unused), List.of(local, local));
        Tensor outerFormal = input(), outerUnused = input();
        Tensor localPredicate = Tensor.scalar(ScalarValue.bool(true));
        List<Tensor> nested = If.apply(localPredicate, List.of(outerFormal, outerUnused), branch, branch);
        FunctionBody outer = new FunctionBody(List.of(outerFormal, outerUnused), List.of(nested.getFirst(), nested.getFirst()));
        Tensor predicate = Tensor.input(DataType.BOOL, Shape.scalar());
        List<Tensor> first = If.apply(predicate, List.of(input(), input()), outer, outer);
        List<Tensor> second = If.apply(predicate, List.of(input(), input()), outer, outer);
        Graph graph = capture(List.of(first.getFirst(), second.getFirst())).graph();
        GraphOperation.If firstIf = assertInstanceOf(GraphOperation.If.class, graph.nodes().get(0).operation());
        GraphOperation.If secondIf = assertInstanceOf(GraphOperation.If.class, graph.nodes().get(1).operation());
        assertNotSame(firstIf.whenTrue().graph(), firstIf.whenFalse().graph());
        assertNotSame(firstIf.whenTrue().graph(), secondIf.whenTrue().graph());
        assertEquals(firstIf.whenTrue(), secondIf.whenTrue());
        GraphRegion outerRegion = firstIf.whenTrue();
        assertEquals(outerRegion.results().get(0), outerRegion.results().get(1));
        assertEquals(ids(0, 1), outerRegion.graph().inputs());
        GraphOperation.If nestedIf = assertInstanceOf(GraphOperation.If.class,
                outerRegion.graph().nodes().getLast().operation());
        GraphRegion region = nestedIf.whenTrue();
        assertEquals(ids(0, 1), region.graph().inputs());
        assertEquals(ids(2, 2), region.results());
        assertEquals(ids(2), region.residuals());
        assertEquals(ids(2), region.graph().outputs());
        assertNotSame(region.graph(), nestedIf.whenFalse().graph());
        assertEquals(2 + firstIf.whenTrue().residuals().size() + firstIf.whenFalse().residuals().size(),
                graph.nodes().getFirst().outputs().size());
    }

    @Test
    void capturesDeeplyNestedRegionsWithoutRecursiveScopeConversion() {
        int depth = 2_000;
        Tensor conditionFormal = input();
        FunctionBody condition = new FunctionBody(List.of(conditionFormal),
                List.of(Tensor.scalar(ScalarValue.bool(false))));
        Tensor formal = input();
        FunctionBody body = new FunctionBody(List.of(formal), List.of(formal));
        for (int i = 0; i < depth; i++) {
            Tensor nextFormal = input();
            Tensor nested = While.apply(List.of(nextFormal), condition, body).getFirst();
            body = new FunctionBody(List.of(nextFormal), List.of(nested));
        }
        Tensor root = While.apply(List.of(input()), condition, body).getFirst();
        Graph graph = capture(List.of(root)).graph();
        for (int i = 0; i <= depth; i++) {
            GraphOperation.While loop = assertInstanceOf(GraphOperation.While.class,
                    graph.nodes().getFirst().operation());
            assertEquals(1, loop.carryCount());
            assertTrue(loop.condition().residuals().isEmpty());
            assertTrue(loop.body().residuals().isEmpty());
            assertEquals(ids(0), loop.condition().graph().inputs());
            graph = loop.body().graph();
        }
        assertTrue(graph.nodes().isEmpty());
        assertEquals(ids(0), graph.outputs());
    }

    @Test
    void preservesLengthAwareScanHeaderActualsAndOrderedRowRolesWithoutLengthFormal() {
        var batch = new DynamicDimension("B");
        Shape row = Shape.ofDimensions(batch, new StaticDimension(3));
        Tensor carry = Tensor.input(DataType.FLOAT32, row);
        Tensor step = Tensor.input(DataType.FLOAT32, row);
        Tensor unused = input();
        Tensor next = carry.add(step);
        Tensor globalStep = input();
        ScanBody body = new ScanBody(List.of(carry), List.of(step, globalStep), List.of(unused),
                List.of(next), List.of(next, next));
        Tensor actualCarry = Tensor.input(DataType.FLOAT32, row);
        Tensor sequence = Tensor.input(DataType.FLOAT32,
                Shape.ofDimensions(new StaticDimension(4), batch, new StaticDimension(3)));
        Tensor lengths = Tensor.input(DataType.INT64, Shape.ofDimensions(batch));
        Tensor globalSequence = Tensor.input(DataType.FLOAT64, Shape.of(4));
        ScanResult result = Scan.apply(List.of(actualCarry), List.of(sequence, globalSequence), List.of(input()),
                lengths, 1, List.of(OptionalInt.of(0), OptionalInt.empty()), body, true);
        CaptureTraversal.Result captured = capture(List.of(result.outputs().get(1)));
        GraphOperation.Scan scan = assertInstanceOf(GraphOperation.Scan.class,
                captured.graph().nodes().getFirst().operation());
        assertTrue(scan.reverse());
        assertTrue(scan.lengthAware());
        assertEquals(1, scan.carryCount());
        assertEquals(2, scan.sequenceCount());
        assertEquals(1, scan.invariantCount());
        assertEquals(2, scan.emissionCount());
        assertEquals(1, scan.rowCarryCount());
        assertEquals(List.of(OptionalInt.of(0), OptionalInt.empty()), scan.sequenceRowAxes());
        assertEquals(captured.values().get(lengths), captured.graph().nodes().getFirst().inputs().getLast());
        assertEquals(ids(0, 1, 2, 3), scan.body().graph().inputs());
        assertEquals(ids(4, 4, 4), scan.body().results());
        assertEquals(ids(0, 4), scan.body().residuals());
        assertEquals(ids(4, 0), scan.body().graph().outputs());
        assertEquals(3 + body.retainedValues().size(), captured.graph().nodes().getFirst().outputs().size());
    }

    @Test
    void remapsAllScanPresenceMetadataToActualBodyLocalNodesIncludingReusedOccurrences() {
        Tensor firstCarry = input(), secondCarry = input(), step = input(), unused = input();
        Tensor product = firstCarry.mul(step);
        Tensor merged = product.add(secondCarry);
        Tensor accumulated = secondCarry.add(step);
        ScanActivity activity = new ScanActivity(2, List.of(false, true),
                List.of(List.of(0, 2), List.of(1)), true,
                Map.of(producer(product), List.of(0, 2), producer(merged), List.of(1),
                        producer(accumulated), List.of(0, 1)),
                Map.of(producer(merged), new ScanActivity.Merge(List.of(0, 2), List.of(1))),
                Map.of(producer(accumulated), List.of(0, 1, 2)));
        ScanBody body = new ScanBody(List.of(firstCarry, secondCarry), List.of(step), List.of(unused),
                List.of(merged, accumulated), List.of(merged, merged), activity);
        Tensor sequence = Tensor.input(DataType.FLOAT64, Shape.of(4)).neg();
        ScanResult first = Scan.apply(List.of(input(), input()), List.of(sequence), List.of(input()), body, true);
        ScanResult second = Scan.apply(List.of(input(), input()), List.of(sequence), List.of(input()), body, false);
        Graph graph = capture(List.of(first.outputs().getFirst(), second.outputs().getFirst())).graph();
        GraphOperation.Scan firstScan = assertInstanceOf(GraphOperation.Scan.class, graph.nodes().get(1).operation());
        GraphOperation.Scan secondScan = assertInstanceOf(GraphOperation.Scan.class, graph.nodes().get(2).operation());
        GraphScanActivity captured = firstScan.activity().orElseThrow();
        assertEquals(2, captured.channelCount());
        assertEquals(List.of(false, true), captured.initialPresence());
        assertEquals(activity.nextCarryScopes(), captured.nextCarryScopes());
        assertTrue(captured.emissionSeed());
        assertEquals(Map.of(new NodeId(0), List.of(0, 2), new NodeId(1), List.of(1),
                new NodeId(2), List.of(0, 1)), captured.operations());
        assertEquals(Map.of(new NodeId(1), new GraphScanActivity.Merge(List.of(0, 2), List.of(1))),
                captured.merges());
        assertEquals(Map.of(new NodeId(2), List.of(0, 1, 2)), captured.accumulators());
        assertEquals(List.of(new NodeId(0), new NodeId(1), new NodeId(2)),
                List.copyOf(captured.operations().keySet()));
        assertEquals(ids(0, 1, 2, 3), firstScan.body().graph().inputs());
        assertEquals(ids(5, 6, 5, 5), firstScan.body().results());
        assertEquals(captured, secondScan.activity().orElseThrow());
        assertNotSame(firstScan.body().graph(), secondScan.body().graph());
        assertEquals(graph, capture(List.of(first.outputs().getFirst(), second.outputs().getFirst())).graph());
    }

    @Test
    void convertsIfAndWhileBodiesNestedInsideScan() {
        Tensor loopFormal = input();
        FunctionBody condition = new FunctionBody(List.of(loopFormal), List.of(Tensor.scalar(ScalarValue.bool(false))));
        Tensor updateFormal = input();
        FunctionBody update = new FunctionBody(List.of(updateFormal), List.of(updateFormal.neg()));
        Tensor branchFormal = input();
        Tensor loop = While.apply(List.of(branchFormal), condition, update).getFirst();
        FunctionBody branch = new FunctionBody(List.of(branchFormal), List.of(loop));
        Tensor step = input();
        Tensor selected = If.apply(Tensor.scalar(ScalarValue.bool(true)), List.of(step), branch, branch).getFirst();
        ScanBody body = new ScanBody(List.of(), List.of(step), List.of(), List.of(), List.of(selected));
        Tensor root = Scan.apply(List.of(), List.of(Tensor.input(DataType.FLOAT64, Shape.of(2))),
                List.of(), body, false).outputs().getFirst();
        GraphOperation.Scan scan = assertInstanceOf(GraphOperation.Scan.class, capture(List.of(root)).graph().nodes().getFirst().operation());
        GraphOperation.If conditional = assertInstanceOf(GraphOperation.If.class, scan.body().graph().nodes().getLast().operation());
        GraphOperation.While capturedLoop = assertInstanceOf(GraphOperation.While.class,
                conditional.whenTrue().graph().nodes().getFirst().operation());
        assertEquals(ids(0), capturedLoop.body().graph().inputs());
        assertEquals(ids(1), capturedLoop.body().results());
        assertTrue(capturedLoop.body().residuals().isEmpty());
    }

    private static Tensor input() { return Tensor.input(DataType.FLOAT64, Shape.scalar()); }
    private static TensorProducer producer(Tensor value) { return value.provenance().orElseThrow().producer(); }
    private static CaptureTraversal.Result capture(List<Tensor> roots) {
        return CaptureTraversal.capture(roots, Optional.empty());
    }
    private static Operation primitive(GraphOperation operation) {
        return assertInstanceOf(GraphOperation.Primitive.class, operation).operation();
    }
    private static List<ValueId> ids(int... values) {
        return java.util.Arrays.stream(values).mapToObj(ValueId::new).toList();
    }
}
