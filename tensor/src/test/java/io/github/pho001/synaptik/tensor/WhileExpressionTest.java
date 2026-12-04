package io.github.pho001.synaptik.tensor;

import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.OperationInference;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.operation.WhileInference;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class WhileExpressionTest {
    private static Tensor floating(Shape shape) { return Tensor.input(DataType.FLOAT64, shape); }
    private static Tensor predicate() { return Tensor.scalar(ScalarValue.bool(false)); }
    private static FunctionBody condition(Tensor... formals) {
        return new FunctionBody(List.of(formals), List.of(predicate()));
    }

    @Test void snapshotsOperandsAndPublishesCanonicalImmutableCarryPorts() {
        Tensor initial = floating(Shape.of(2));
        Tensor count = Tensor.input(DataType.INT32, Shape.scalar());
        Tensor bound = Tensor.input(DataType.INT32, Shape.scalar());
        Tensor cx = floating(Shape.of(2)), ci = Tensor.input(count.descriptor()), cn = Tensor.input(bound.descriptor());
        FunctionBody condition = new FunctionBody(List.of(cx, ci, cn), List.of(ci.lessThan(cn)));
        Tensor bx = floating(Shape.of(2)), bi = Tensor.input(count.descriptor()), bn = Tensor.input(bound.descriptor());
        FunctionBody body = new FunctionBody(List.of(bx, bi, bn), List.of(bx.neg(), bi));
        var carry = new ArrayList<>(List.of(initial, count));
        var invariants = new ArrayList<>(List.of(bound));
        List<Tensor> outputs = While.apply(carry, invariants, condition, body);
        carry.clear(); invariants.clear();
        TensorProducer producer = outputs.getFirst().provenance().orElseThrow().producer();
        assertEquals(List.of(initial, count, bound), producer.inputs());
        assertEquals(2, producer.outputs().size());
        assertSame(outputs.get(0), producer.output(0));
        assertSame(outputs.get(1), producer.output(1));
        assertEquals(initial.descriptor(), outputs.getFirst().descriptor());
        var operation = assertInstanceOf(StructuredOperation.While.class, producer.operation());
        assertSame(condition, operation.condition());
        assertSame(body, operation.body());
        assertEquals(2, operation.carryCount());
        assertThrows(UnsupportedOperationException.class, outputs::clear);
        assertEquals(outputs.stream().map(Tensor::descriptor).toList(),
                OperationInference.infer(operation, producer.inputs().stream().map(Tensor::descriptor).toList()));
    }

    @Test void constructsSymbolicEmptyAndOverflowingShapesWithoutReadingValuesOrCounts() {
        for (Shape shape : List.of(Shape.ofDimensions(new DynamicDimension("N"), new StaticDimension(3)),
                Shape.of(0, 4), Shape.of(Long.MAX_VALUE, 2))) {
            Tensor initial = floating(shape), c = floating(shape), b = floating(shape);
            FunctionBody condition = condition(c);
            FunctionBody body = new FunctionBody(List.of(b), List.of(b.neg()));
            Tensor output = While.apply(List.of(initial), condition, body).getFirst();
            assertEquals(initial.descriptor(), output.descriptor());
            assertEquals(List.of(initial.descriptor()),
                    WhileInference.infer(new StructuredOperation.While(condition, body, 1), List.of(initial.descriptor())));
        }
    }

    @Test void rejectsMissingCarryAndMismatchedFormalTuples() {
        Tensor actual = floating(Shape.scalar()), c = floating(Shape.scalar()), b = floating(Shape.scalar());
        FunctionBody body = new FunctionBody(List.of(b), List.of(b));
        assertThrows(IllegalArgumentException.class, () -> While.apply(List.of(), condition(), body));
        assertThrows(IllegalArgumentException.class, () -> While.apply(List.of(actual), condition(), body));
        assertThrows(IllegalArgumentException.class, () -> While.apply(List.of(actual), condition(c),
                new FunctionBody(List.of(), List.of(Tensor.scalar(ScalarValue.float64(0))))));
        Tensor wrongType = Tensor.input(DataType.FLOAT32, Shape.scalar());
        assertThrows(IllegalArgumentException.class, () -> While.apply(List.of(actual), condition(wrongType), body));
        Tensor wrongShape = floating(Shape.of(1));
        assertThrows(IllegalArgumentException.class, () -> While.apply(List.of(actual), condition(c),
                new FunctionBody(List.of(wrongShape), List.of(wrongShape))));
        assertThrows(IllegalArgumentException.class, () -> WhileInference.infer(
                new StructuredOperation.While(condition(c), body, 2), List.of(actual.descriptor())));
    }

    @Test void rejectsNonScalarNonBooleanAndMultipleConditionOutputs() {
        Tensor initial = floating(Shape.scalar());
        for (List<Tensor> roots : List.of(List.of(Tensor.scalar(ScalarValue.int32(0))),
                List.of(Tensor.full(Shape.of(1), ScalarValue.bool(false))), List.of(predicate(), predicate()))) {
            Tensor c = floating(Shape.scalar()), b = floating(Shape.scalar());
            assertThrows(IllegalArgumentException.class, () -> While.apply(List.of(initial),
                    new FunctionBody(List.of(c), roots), new FunctionBody(List.of(b), List.of(b))));
        }
    }

    @Test void rejectsBodyArityTypeAndShapeDriftWithoutPromotion() {
        Tensor initial = floating(Shape.of(2)), c = floating(Shape.of(2)), b = floating(Shape.of(2));
        FunctionBody condition = condition(c);
        for (List<Tensor> roots : List.of(List.of(b, b), List.of(b.cast(DataType.FLOAT32)), List.of(b.sum()))) {
            assertThrows(IllegalArgumentException.class, () -> While.apply(List.of(initial), condition,
                    new FunctionBody(List.of(b), roots)));
        }
    }

    @Test void rejectsUndeclaredCapturesActualLocalsAndCrossTemplateSharing() {
        Tensor c = floating(Shape.scalar()), b = floating(Shape.scalar()), hidden = floating(Shape.scalar());
        assertThrows(IllegalArgumentException.class, () -> new FunctionBody(List.of(b), List.of(b.add(hidden))));
        FunctionBody condition = condition(c);
        Tensor local = b.neg();
        FunctionBody body = new FunctionBody(List.of(b), List.of(local));
        assertThrows(IllegalArgumentException.class, () -> While.apply(List.of(b), condition, body));
        assertThrows(IllegalArgumentException.class, () -> While.apply(List.of(local), condition, body));
        assertThrows(IllegalArgumentException.class, () -> While.apply(List.of(c), condition, body));
        Tensor initial = floating(Shape.scalar());
        Tensor output = While.apply(List.of(initial), condition, body).getFirst();
        assertThrows(IllegalArgumentException.class, () -> StructuredScopes.validate(List.of(output, local)));
        assertThrows(IllegalArgumentException.class, () -> While.apply(List.of(initial), condition(c),
                new FunctionBody(List.of(c), List.of(c))));
        Tensor shared = Tensor.scalar(ScalarValue.float64(1));
        FunctionBody sharedCondition = new FunctionBody(List.of(c), List.of(c.lessThan(shared)));
        FunctionBody sharedBody = new FunctionBody(List.of(b), List.of(b.add(shared)));
        assertThrows(IllegalArgumentException.class, () -> While.apply(List.of(initial), sharedCondition, sharedBody));
    }

    @Test void reusesTheSameTemplatesForIndependentApplications() {
        Tensor c = floating(Shape.scalar()), b = floating(Shape.scalar());
        FunctionBody condition = condition(c), body = new FunctionBody(List.of(b), List.of(b.neg()));
        Tensor x = floating(Shape.scalar()), y = floating(Shape.scalar());
        Tensor first = While.apply(List.of(x), condition, body).getFirst();
        Tensor second = While.apply(List.of(y), condition, body).getFirst();
        assertDoesNotThrow(() -> StructuredScopes.validate(List.of(first, second)));
        assertNotSame(first.provenance().orElseThrow().producer(), second.provenance().orElseThrow().producer());
    }
}
