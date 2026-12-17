package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.*;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.OperationInference;
import io.github.pho001.synaptik.tensor.operation.ScatterReduction;
import io.github.pho001.synaptik.tensor.operation.ScanSemantics;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.List;
import java.util.Map;
import java.util.OptionalInt;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class ScanControlFlowTest {
    private static Tensor input(Shape shape) { return Tensor.input(DataType.FLOAT64, shape); }
    private static Tensor scalar(double value) { return Tensor.scalar(ScalarValue.float64(value)); }
    private static Tensor predicate() { return Tensor.input(DataType.BOOL, Shape.scalar()); }

    @Test void differentiatesOnlyTheSelectedBranchInsideAllValidScan() {
        Tensor step = input(Shape.scalar()), flag = predicate();
        Tensor positive = input(Shape.scalar()), negative = input(Shape.scalar());
        Tensor selected = If.apply(flag, List.of(step),
                new FunctionBody(List.of(positive), List.of(positive.mul(positive))),
                new FunctionBody(List.of(negative), List.of(negative.neg()))).getFirst();
        ScanBody body = new ScanBody(List.of(), List.of(step), List.of(flag), List.of(), List.of(selected));
        Tensor sequence = input(Shape.of(2)), actualFlag = predicate();
        Tensor loss = Scan.apply(List.of(), List.of(sequence), List.of(actualFlag), body, false)
                .outputs().getFirst().sum();
        Tensor gradient = loss.backward().get(sequence);
        assertArrayEquals(new double[] {-4, 6}, TensorEvaluator.evaluate(gradient,
                Map.of(sequence, new double[] {-2, 3}, actualFlag, new double[] {1})));
        assertArrayEquals(new double[] {-1, -1}, TensorEvaluator.evaluate(gradient,
                Map.of(sequence, new double[] {-2, 3}, actualFlag, new double[] {0})));
    }

    @Test void replaysDormantHistoryAndDifferentiatesUsingTheSavedLayout() {
        Tensor step = input(Shape.scalar()), sequence = input(Shape.of(2));
        Tensor squared = step.mul(step), emission = squared.mul(squared), history = step.neg();
        ScanBody body = ScanBody.replay(List.of(), List.of(step), List.of(), List.of(),
                List.of(emission), List.of(history, emission, squared));
        var invocation = Scan.apply(List.of(), List.of(sequence), List.of(), body, true);
        var values = Map.of(sequence, new double[] {-3, 5});
        assertArrayEquals(new double[] {3, -5}, TensorEvaluator.evaluate(invocation.residuals().getFirst(), values));
        var gradient = invocation.outputs().getFirst().sum().backward().get(sequence);
        assertArrayEquals(new double[] {-108, 500}, TensorEvaluator.evaluate(gradient, values));
        var partial = ScanBody.replay(List.of(), List.of(step), List.of(), List.of(),
                List.of(emission), List.of(history, step, history));
        var sparseInvocation = Scan.apply(List.of(), List.of(sequence), List.of(), partial, true);
        assertArrayEquals(new double[] {-3, 5}, TensorEvaluator.evaluate(sparseInvocation.residuals().get(1), values));
        assertArrayEquals(new double[] {3, -5}, TensorEvaluator.evaluate(sparseInvocation.residuals().get(2), values));
        assertThrows(IllegalArgumentException.class, () -> ScanBody.replay(List.of(), List.of(step), List.of(),
                List.of(), List.of(emission), List.of(input(Shape.scalar()))));
    }

    @Test void acceptsRowPreservingBranchesAndSharedConditionLoopsInLengthAwareScan() {
        Shape row = Shape.of(2, 3);
        Tensor step = input(row), flag = predicate();
        Tensor left = input(row), right = input(row);
        Tensor selected = If.apply(flag, List.of(step),
                new FunctionBody(List.of(left), List.of(left.neg())),
                new FunctionBody(List.of(right), List.of(right.mul(right)))).getFirst();
        Tensor looped = rowLoop(selected, step);
        ScanBody body = new ScanBody(List.of(), List.of(step), List.of(flag), List.of(), List.of(looped));
        ScanResult result = lengthAware(body, row, List.of(predicate()));
        assertEquals(Shape.of(4, 2, 3), result.outputs().getFirst().descriptor().shape());
    }

    @Test void provesNestedControlFlowWithAnUnboundNamedBatch() {
        Shape row = Shape.ofDimensions(new DynamicDimension("B"), new StaticDimension(3));
        Tensor step = input(row), flag = predicate();
        Tensor left = input(row), right = input(row);
        Tensor selected = If.apply(flag, List.of(step),
                new FunctionBody(List.of(left), List.of(rowLoop(left, left))),
                new FunctionBody(List.of(right), List.of(right))).getFirst();
        ScanBody body = new ScanBody(List.of(), List.of(step), List.of(flag), List.of(), List.of(selected));
        Tensor sequence = input(Shape.ofDimensions(new StaticDimension(4),
                row.dimension(0), row.dimension(1)));
        Tensor lengths = Tensor.input(DataType.INT64, Shape.ofDimensions(row.dimension(0)));
        assertEquals(sequence.descriptor(), Scan.apply(List.of(), List.of(sequence), List.of(predicate()), lengths,
                0, List.of(OptionalInt.of(0)), body, false).outputs().getFirst().descriptor());
    }

    @Test void rejectsPredicatesReducedAcrossRowsForBothFamilies() {
        Shape row = Shape.of(2, 3);
        Tensor step = input(row), left = input(row), right = input(row);
        Tensor selected = If.apply(step.sum().greaterThan(scalar(0)), List.of(step),
                new FunctionBody(List.of(left), List.of(left)),
                new FunctionBody(List.of(right), List.of(right.neg()))).getFirst();
        ScanBody conditional = new ScanBody(List.of(), List.of(step), List.of(), List.of(), List.of(selected));
        assertThrows(IllegalArgumentException.class, () -> lengthAware(conditional, row, List.of()));

        Tensor conditionRow = input(row), bodyRow = input(row);
        Tensor looped = While.apply(List.of(step),
                new FunctionBody(List.of(conditionRow), List.of(conditionRow.sum().greaterThan(scalar(0)))),
                new FunctionBody(List.of(bodyRow), List.of(bodyRow.neg()))).getFirst();
        ScanBody loop = new ScanBody(List.of(), List.of(step), List.of(), List.of(), List.of(looped));
        assertThrows(IllegalArgumentException.class, () -> lengthAware(loop, row, List.of()));
    }

    @Test void rejectsDifferentBranchRowAxesEvenWhenTheirExtentsAreEqual() {
        Shape square = Shape.of(2, 2);
        Tensor step = input(square), flag = predicate(), left = input(square), right = input(square);
        Tensor selected = If.apply(flag, List.of(step),
                new FunctionBody(List.of(left), List.of(left.transpose())),
                new FunctionBody(List.of(right), List.of(right))).getFirst();
        ScanBody body = new ScanBody(List.of(), List.of(step), List.of(flag), List.of(), List.of(selected));
        assertThrows(IllegalArgumentException.class, () -> lengthAware(body, square, List.of(predicate())));
    }

    @Test void rejectsWhileCarryAxisChangesDespiteEqualExtents() {
        Shape square = Shape.of(2, 2);
        Tensor step = input(square), conditionRow = input(square), bodyRow = input(square);
        Tensor looped = While.apply(List.of(step),
                new FunctionBody(List.of(conditionRow), List.of(predicateConstant())),
                new FunctionBody(List.of(bodyRow), List.of(bodyRow.transpose()))).getFirst();
        ScanBody body = emissionBody(step, looped);
        assertThrows(IllegalArgumentException.class, () -> lengthAware(body, square, List.of()));
    }

    @Test void rejectsTerminalFeedbackThroughWhileCarry() {
        Shape row = Shape.of(2, 3);
        Tensor step = input(row), conditionRow = input(row), conditionShared = input(Shape.scalar());
        Tensor bodyRow = input(row), bodyShared = input(Shape.scalar());
        Tensor looped = While.apply(List.of(step, scalar(0)),
                new FunctionBody(List.of(conditionRow, conditionShared), List.of(conditionShared.lessThan(scalar(2)))),
                new FunctionBody(List.of(bodyRow, bodyShared), List.of(bodyRow, bodyRow.sum()))).getFirst();
        ScanBody body = new ScanBody(List.of(), List.of(step), List.of(), List.of(), List.of(looped));
        assertThrows(IllegalArgumentException.class, () -> lengthAware(body, row, List.of()));
    }

    @Test void elementScatterMayNarrowFeaturesButNotTheMaskedRowCoordinate() {
        var operation = new IndexOperation.ScatterElements(-1, ScatterReduction.ADD);
        Shape shape = Shape.of(2, 3, 4);
        var data = input(shape).descriptor();
        var batch = shape.dimension(0);
        var row = new Scan.ValueSemantics(OptionalInt.of(0), false, List.of());
        var shared = new Scan.ValueSemantics(OptionalInt.empty(), false, List.of());
        Shape narrowerFeatures = Shape.of(2, 2, 1);
        var rowInputs = List.of(data, new TensorDescriptor(DataType.INT32, narrowerFeatures), input(narrowerFeatures).descriptor());
        assertEquals(OptionalInt.of(0), ScanSemantics.ordinary(operation, rowInputs, List.of(row, row, row),
                List.of(data), batch).getFirst().rowAxis());
        Shape narrowerBatch = Shape.of(1, 2, 1);
        var sharedInputs = List.of(data, new TensorDescriptor(DataType.INT32, narrowerBatch), input(narrowerBatch).descriptor());
        assertThrows(IllegalArgumentException.class, () -> ScanSemantics.ordinary(operation, sharedInputs,
                List.of(row, shared, shared), List.of(data), batch));
        var gatherRows = new IndexOperation.GatherElements(-3);
        assertThrows(IllegalArgumentException.class, () -> ScanSemantics.ordinary(gatherRows, rowInputs.subList(0, 2),
                List.of(row, row), List.of(rowInputs.get(2)), batch));
        var scatterRows = new IndexOperation.ScatterElements(-3, ScatterReduction.ADD);
        assertThrows(IllegalArgumentException.class, () -> ScanSemantics.ordinary(scatterRows, rowInputs,
                List.of(row, row, row), List.of(data), batch));
    }

    @Test void tracksOnlyActualBranchContributorsAndAllResidualRoles() {
        Shape row = Shape.of(2, 3);
        Tensor left = input(row), unusedLeft = input(Shape.scalar());
        Tensor right = input(row), unusedRight = input(Shape.scalar());
        var operation = new StructuredOperation.If(
                new FunctionBody(List.of(left, unusedLeft), List.of(left.neg(), left.sum())),
                new FunctionBody(List.of(right, unusedRight), List.of(right.mul(right), right.sum())));
        var descriptors = List.of(predicate().descriptor(), left.descriptor(), unusedLeft.descriptor());
        var facts = ScanSemantics.ordinary(operation, descriptors,
                List.of(new Scan.ValueSemantics(OptionalInt.empty(), false, List.of()),
                        new Scan.ValueSemantics(OptionalInt.of(0), false, List.of()),
                        new Scan.ValueSemantics(OptionalInt.empty(), true, List.of())),
                OperationInference.infer(operation, descriptors), row.dimension(0));
        assertEquals(6, facts.size());
        for (int i = 0; i < facts.size(); i++) {
            assertEquals(i % 2 == 0 ? OptionalInt.of(0) : OptionalInt.empty(), facts.get(i).rowAxis());
            assertEquals(i % 2 != 0, facts.get(i).terminal());
            assertEquals(List.of(0, 1), facts.get(i).directInputs());
        }
    }

    @Test void closesWhileContributorsAcrossTheWholeCarryTuple() {
        Tensor a = input(Shape.scalar()), b = input(Shape.scalar()), c = input(Shape.scalar()), invariant = input(Shape.scalar());
        Tensor ca = input(Shape.scalar()), cb = input(Shape.scalar()), cc = input(Shape.scalar()), ci = input(Shape.scalar());
        var operation = new StructuredOperation.While(
                new FunctionBody(List.of(ca, cb, cc, ci), List.of(ca.lessThan(scalar(0)))),
                new FunctionBody(List.of(a, b, c, invariant), List.of(b, c, invariant)), 3);
        var descriptors = operation.body().inputDescriptors();
        var shared = new Scan.ValueSemantics(OptionalInt.empty(), false, List.of());
        var facts = ScanSemantics.ordinary(operation, descriptors, List.of(shared, shared, shared, shared),
                OperationInference.infer(operation, descriptors), new StaticDimension(2));
        // The predicate reads carry 0, so its recurrence dependencies control every result.
        for (var fact : facts) assertEquals(List.of(0, 1, 2, 3), fact.directInputs());
    }

    @Test void validatesInactiveBranchAndBothWhileTemplateGeometries() {
        Tensor step = input(Shape.scalar()), left = input(Shape.scalar()), right = input(Shape.scalar());
        Tensor hiddenGeometry = Tensor.full(Shape.ofDimensions(new DynamicDimension("hidden")), ScalarValue.float64(1)).sum();
        Tensor selected = If.apply(predicateConstant(), List.of(step),
                new FunctionBody(List.of(left), List.of(left)),
                new FunctionBody(List.of(right), List.of(right.add(hiddenGeometry)))).getFirst();
        assertThrows(IllegalArgumentException.class, () -> emissionBody(step, selected));

        Tensor conditionFormal = input(Shape.scalar()), bodyFormal = input(Shape.scalar());
        Tensor invalidCondition = While.apply(List.of(step),
                new FunctionBody(List.of(conditionFormal), List.of(hiddenGeometry.greaterThan(scalar(0)))),
                new FunctionBody(List.of(bodyFormal), List.of(bodyFormal))).getFirst();
        assertThrows(IllegalArgumentException.class, () -> emissionBody(step, invalidCondition));

        Tensor otherCondition = input(Shape.scalar()), otherBody = input(Shape.scalar());
        Tensor otherHidden = Tensor.full(Shape.ofDimensions(new DynamicDimension("other")), ScalarValue.float64(1)).sum();
        Tensor invalidBody = While.apply(List.of(step),
                new FunctionBody(List.of(otherCondition), List.of(predicateConstant())),
                new FunctionBody(List.of(otherBody), List.of(otherBody.add(otherHidden)))).getFirst();
        assertThrows(IllegalArgumentException.class, () -> emissionBody(step, invalidBody));
    }

    @Test void rejectsAnInnerFormalReusedAsAnOuterScanLocal() {
        Tensor step = input(Shape.scalar()), other = input(Shape.scalar());
        assertThrows(IllegalArgumentException.class, () -> {
            Tensor selected = If.apply(predicateConstant(), List.of(step),
                    new FunctionBody(List.of(step), List.of(step.neg())),
                    new FunctionBody(List.of(other), List.of(other))).getFirst();
            emissionBody(step, selected);
        });
    }

    private static Tensor rowLoop(Tensor initial, Tensor delta) {
        Shape row = initial.descriptor().shape();
        Tensor conditionRow = input(row), conditionCount = input(Shape.scalar()), conditionDelta = input(row);
        Tensor bodyRow = input(row), bodyCount = input(Shape.scalar()), bodyDelta = input(row);
        return While.apply(List.of(initial, scalar(0)), List.of(delta),
                new FunctionBody(List.of(conditionRow, conditionCount, conditionDelta), List.of(conditionCount.lessThan(scalar(2)))),
                new FunctionBody(List.of(bodyRow, bodyCount, bodyDelta), List.of(bodyRow.add(bodyDelta), bodyCount.add(scalar(1))))).getFirst();
    }

    private static Tensor predicateConstant() { return scalar(1).greaterThan(scalar(0)); }

    private static ScanBody emissionBody(Tensor step, Tensor output) {
        return new ScanBody(List.of(), List.of(step), List.of(), List.of(), List.of(output));
    }

    private static ScanResult lengthAware(ScanBody body, Shape row, List<Tensor> invariants) {
        Shape sequence = Shape.of(4, row.dimension(0).staticSize().orElseThrow(), row.dimension(1).staticSize().orElseThrow());
        return Scan.apply(List.of(), List.of(input(sequence)), invariants,
                Tensor.input(DataType.INT64, Shape.of(2)), 0, List.of(OptionalInt.of(0)), body, false);
    }
}
