package io.github.pho001.synaptik.tensor;

import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class FunctionBodyTest {
    @Test
    void requiresDistinctLeafFormalsAndAClosedNonemptyOutputTuple() {
        Tensor x = scalarInput();
        Tensor free = scalarInput();
        assertThrows(IllegalArgumentException.class, () -> new FunctionBody(List.of(x, x), List.of(x)));
        assertThrows(IllegalArgumentException.class, () -> new FunctionBody(List.of(x.mul(x)), List.of(x)));
        assertThrows(IllegalArgumentException.class, () -> new FunctionBody(List.of(x), List.of(x.add(free))));
        assertThrows(IllegalArgumentException.class, () -> new FunctionBody(List.of(x), List.of()));
    }

    @Test
    void snapshotsDeclarationsSoLaterEditsCannotIntroduceFreeLeaves() {
        Tensor x = scalarInput();
        Tensor y = x.mul(x);
        var formals = new ArrayList<>(List.of(x));
        var outputs = new ArrayList<>(List.of(y));
        FunctionBody body = new FunctionBody(formals, outputs);
        formals.set(0, scalarInput());
        outputs.clear();
        Tensor actual = scalarInput();
        List<Tensor> selected = If.apply(predicate(), List.of(actual), body, body);
        assertEquals(actual.descriptor(), selected.getFirst().descriptor());
        assertSame(x, body.formals().getFirst());
        assertSame(y, body.outputs().getFirst());
        assertThrows(UnsupportedOperationException.class, () -> body.formals().clear());
        assertThrows(UnsupportedOperationException.class, () -> body.outputs().clear());
    }

    @Test
    void templateReuseIsValidButItsLocalsCannotEscapeAlongsideAnOccurrence() {
        Tensor x = scalarInput();
        Tensor squared = x.mul(x);
        FunctionBody body = new FunctionBody(List.of(x), List.of(squared));
        Tensor actual = scalarInput();
        Tensor selected = If.apply(predicate(), List.of(actual), body, body).getFirst();
        assertEquals(actual.descriptor(), selected.backward().get(actual).descriptor());
        assertThrows(IllegalArgumentException.class, () -> selected.add(squared).backward());
    }

    @Test
    void ownershipIncludesUnusedFormalsAndUnselectedBranchLocals() {
        Tensor unused = scalarInput();
        Tensor other = scalarInput();
        FunctionBody whenTrue = new FunctionBody(List.of(unused), List.of(Tensor.scalar(ScalarValue.float64(2))));
        FunctionBody whenFalse = new FunctionBody(List.of(other), List.of(Tensor.scalar(ScalarValue.float64(3))));
        Tensor chosen = If.apply(predicate(), List.of(scalarInput()), whenTrue, whenFalse).getFirst();
        assertThrows(IllegalArgumentException.class,
                () -> StructuredScopes.validate(List.of(chosen.add(unused))));
        assertThrows(IllegalArgumentException.class,
                () -> StructuredScopes.validate(List.of(chosen.add(whenFalse.outputs().getFirst()))));
    }

    @Test
    void nestedFunctionCanBeReusedByIndependentOuterTemplates() {
        Tensor innerFormal = scalarInput();
        FunctionBody inner = new FunctionBody(List.of(innerFormal), List.of(innerFormal.mul(innerFormal)));
        Tensor leftFormal = scalarInput();
        Tensor leftPredicate = predicate();
        FunctionBody left = new FunctionBody(List.of(leftFormal, leftPredicate),
                If.apply(leftPredicate, List.of(leftFormal), inner, inner));
        Tensor rightFormal = scalarInput();
        Tensor rightPredicate = predicate();
        FunctionBody right = new FunctionBody(List.of(rightFormal, rightPredicate),
                If.apply(rightPredicate, List.of(rightFormal), inner, inner));
        Tensor actual = scalarInput();
        Tensor result = If.apply(predicate(), List.of(actual, predicate()), left, right).getFirst();
        assertEquals(actual.descriptor(), result.backward().get(actual).descriptor());
    }

    @Test
    void sharedConstantsMustBeExplicitOperandsRatherThanCrossTemplateLocals() {
        Tensor constant = Tensor.scalar(ScalarValue.float64(2));
        FunctionBody left = new FunctionBody(List.of(), List.of(constant));
        FunctionBody right = new FunctionBody(List.of(), List.of(constant));
        assertThrows(IllegalArgumentException.class, () -> If.apply(predicate(), List.of(), left, right));
    }

    @Test
    void recomputingBranchesPublishNoResidualsButStillOwnTheirPrivateIntermediates() {
        Tensor x = scalarInput(), squared = x.mul(x), cubed = squared.mul(x);
        FunctionBody body = FunctionBody.recomputing(List.of(x), List.of(cubed));
        assertTrue(body.retainedValues().isEmpty());
        Tensor actual = scalarInput();
        List<Tensor> occurrence = If.apply(predicate(), List.of(actual), body, body);
        assertEquals(1, occurrence.size());
        Tensor first = occurrence.getFirst().backward().get(actual);
        Tensor second = first.backward().get(actual), third = second.backward().get(actual);
        assertEquals(actual.descriptor(), third.descriptor());
        assertThrows(IllegalArgumentException.class,
                () -> StructuredScopes.validate(List.of(occurrence.getFirst().add(squared))));
    }

    private static Tensor scalarInput() {
        return Tensor.input(DataType.FLOAT64, Shape.scalar());
    }

    private static Tensor predicate() {
        return Tensor.input(DataType.BOOL, Shape.scalar());
    }
}
