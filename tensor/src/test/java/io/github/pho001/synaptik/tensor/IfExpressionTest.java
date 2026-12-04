package io.github.pho001.synaptik.tensor;

import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IfInference;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class IfExpressionTest {
    private static Tensor input(Shape shape) { return Tensor.input(DataType.FLOAT64, shape); }
    private static Tensor predicate() { return Tensor.input(DataType.BOOL, Shape.scalar()); }
    private static FunctionBody identity(Tensor formal) { return new FunctionBody(List.of(formal), List.of(formal)); }

    @Test void preservesPublicTupleAndCanonicalPrivateResidualSiblings() {
        Tensor a = input(Shape.scalar()), b = input(Shape.scalar()), square = a.mul(a), negative = b.neg();
        var roots = new ArrayList<>(List.of(square, square));
        FunctionBody whenTrue = new FunctionBody(List.of(a), roots);
        roots.clear();
        FunctionBody whenFalse = new FunctionBody(List.of(b), List.of(negative, b));
        Tensor actual = input(Shape.scalar()), predicate = predicate();
        List<Tensor> outputs = If.apply(predicate, List.of(actual), whenTrue, whenFalse);
        var producer = outputs.getFirst().provenance().orElseThrow().producer();
        assertEquals(2, outputs.size());
        assertEquals(4, producer.outputs().size());
        assertSame(producer, outputs.get(1).provenance().orElseThrow().producer());
        assertNotSame(outputs.getFirst(), outputs.get(1));
        assertSame(predicate, producer.inputs().getFirst());
        assertSame(actual, producer.inputs().get(1));
        assertEquals(producer.outputDescriptors(), IfInference.infer(
                (StructuredOperation.If) producer.operation(), producer.inputs().stream().map(Tensor::descriptor).toList()));
        assertThrows(UnsupportedOperationException.class, outputs::clear);
    }

    @Test void permitsZeroOperandsAndIdenticalTemplateReuse() {
        FunctionBody constant = new FunctionBody(List.of(), List.of(Tensor.scalar(ScalarValue.float64(3))));
        assertEquals(1, If.apply(predicate(), List.of(), constant, constant).size());
        Tensor local = input(Shape.scalar());
        FunctionBody body = identity(local);
        assertEquals(local.descriptor(), If.apply(predicate(), List.of(input(Shape.scalar())), body, body).getFirst().descriptor());
    }

    @Test void requiresScalarBooleanPredicateAndExactActualDescriptors() {
        FunctionBody a = identity(input(Shape.scalar())), b = identity(input(Shape.scalar()));
        assertThrows(IllegalArgumentException.class, () -> If.apply(input(Shape.scalar()), List.of(input(Shape.scalar())), a, b));
        assertThrows(IllegalArgumentException.class, () -> If.apply(Tensor.input(DataType.BOOL, Shape.of(1)), List.of(input(Shape.scalar())), a, b));
        assertThrows(IllegalArgumentException.class, () -> If.apply(predicate(), List.of(), a, b));
        assertThrows(IllegalArgumentException.class, () -> If.apply(predicate(), List.of(Tensor.input(DataType.FLOAT32, Shape.scalar())), a, b));
        assertThrows(IllegalArgumentException.class, () -> If.apply(predicate(), List.of(input(Shape.of(1))), a, b));
    }

    @Test void validatesBothBranchSignaturesWithoutPromotionOrSymbolicBroadcasting() {
        Shape n = Shape.ofDimensions(new DynamicDimension("N"));
        Shape m = Shape.ofDimensions(new DynamicDimension("M"));
        FunctionBody a = identity(input(n));
        assertEquals(n, If.apply(predicate(), List.of(input(n)), a, identity(input(n))).getFirst().descriptor().shape());
        assertThrows(IllegalArgumentException.class, () -> If.apply(predicate(), List.of(input(n)), a, identity(input(m))));
        Tensor b = input(n);
        FunctionBody differentOutput = new FunctionBody(List.of(b), List.of(b.sum()));
        assertThrows(IllegalArgumentException.class, () -> If.apply(predicate(), List.of(input(n)), a, differentOutput));
        Tensor c = input(n);
        FunctionBody differentType = new FunctionBody(List.of(c), List.of(c.cast(DataType.FLOAT32)));
        assertThrows(IllegalArgumentException.class, () -> If.apply(predicate(), List.of(input(n)), a, differentType));
        Tensor d = input(n);
        FunctionBody differentArity = new FunctionBody(List.of(d), List.of(d, d));
        assertThrows(IllegalArgumentException.class, () -> If.apply(predicate(), List.of(input(n)), a, differentArity));
    }

    @Test void rejectsImplicitCapturesActualLocalsAndSharedTemplateLocals() {
        Tensor local = input(Shape.scalar()), hidden = input(Shape.scalar());
        assertThrows(IllegalArgumentException.class, () -> new FunctionBody(List.of(local), List.of(local.add(hidden))));
        FunctionBody a = new FunctionBody(List.of(local), List.of(local.exp()));
        FunctionBody b = identity(input(Shape.scalar()));
        assertThrows(IllegalArgumentException.class, () -> If.apply(predicate(), List.of(local), a, b));
        assertThrows(IllegalArgumentException.class, () -> If.apply(predicate(), List.of(a.outputs().getFirst()), a, b));
        FunctionBody sharedLocal = new FunctionBody(List.of(local), List.of(local.neg()));
        assertThrows(IllegalArgumentException.class, () -> If.apply(predicate(), List.of(input(Shape.scalar())), a, sharedLocal));
        Tensor actual = input(Shape.scalar());
        Tensor output = If.apply(predicate(), List.of(actual), a, b).getFirst();
        assertThrows(IllegalArgumentException.class, () -> output.add(local).backward());
    }
}
