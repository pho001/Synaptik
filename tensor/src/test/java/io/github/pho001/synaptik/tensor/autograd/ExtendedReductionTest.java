package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.*;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.*;
import io.github.pho001.synaptik.tensor.ops.CreationOps;
import io.github.pho001.synaptik.tensor.shape.*;
import java.util.ArrayList;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Set;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import static org.junit.jupiter.api.Assertions.*;

class ExtendedReductionTest {
    @ParameterizedTest
    @EnumSource(value = DataType.class, names = "BOOL", mode = EnumSource.Mode.EXCLUDE)
    void ordinaryNumericAndScansPreserveTypesIncludingEmptyDomains(DataType type) {
        Tensor input = Tensor.input(type, Shape.of(2, 0, 4));
        for (Tensor result : List.of(input.prod(1), input.min(1), input.max(1))) {
            assertEquals(new TensorDescriptor(type, Shape.of(2, 4)), result.descriptor());
            assertEquals(List.of(input), result.provenance().orElseThrow().producer().inputs());
        }
        for (Tensor result : List.of(input.cumSum(-1), input.cumProd(1, true, true))) {
            assertSame(input.descriptor().shape(), result.descriptor().shape());
            assertEquals(type, result.descriptor().dataType());
        }
        assertEquals(new ReductionOperation.CumProd(1, true, true), operation(input.cumProd(1, true, true)));
    }

    @Test
    void fullAndExplicitEmptyAxesRemainDistinctAndParametersAreImmutable() {
        Tensor input = Tensor.input(DataType.FLOAT32, Shape.of(2, 3, 4));
        assertEquals(Shape.scalar(), input.mean().descriptor().shape());
        assertEquals(input.descriptor(), input.mean(new int[0]).descriptor());
        assertEquals(input.descriptor(), input.logSumExp().descriptor());
        int[] axes = {-1, 0};
        Tensor result = input.prod(axes, true);
        axes[0] = 1;
        assertEquals(new ReductionOperation.Prod(List.of(2, 0), true), operation(result));
        assertEquals(Shape.of(1, 3, 1), result.descriptor().shape());
        var mutable = new ArrayList<>(List.of(2, 0));
        var record = new ReductionOperation.Mean(mutable, false);
        mutable.clear();
        assertEquals(List.of(2, 0), record.axes());
        assertThrows(UnsupportedOperationException.class, () -> record.axes().clear());
        assertThrows(IllegalArgumentException.class, () -> input.prod(new int[]{2, -1}, true));
    }

    @Test
    void statisticalDomainValidationRetainsDeferredAndOverflowSemantics() {
        Tensor empty = Tensor.input(DataType.FLOAT64, Shape.of(0, 3));
        assertThrows(IllegalArgumentException.class, () -> empty.variance(0));
        Tensor known = Tensor.input(DataType.FLOAT64, Shape.of(2, 3));
        assertThrows(IllegalArgumentException.class, () -> known.variance(new int[]{1}, false, 3));
        assertThrows(IllegalArgumentException.class, () -> known.standardDeviation(new int[0], false, 1));
        assertEquals(known.descriptor(), known.variance(new int[0]).descriptor());
        var dynamic = new DynamicDimension("N");
        Tensor symbolic = Tensor.input(DataType.FLOAT64, Shape.ofDimensions(dynamic, new StaticDimension(3)));
        assertEquals(Shape.of(3), symbolic.variance(new int[]{0}, false, Long.MAX_VALUE).descriptor().shape());
        Tensor huge = Tensor.input(DataType.FLOAT64, Shape.of(Long.MAX_VALUE, 2));
        assertEquals(Shape.scalar(), huge.variance(new int[]{0, 1}, false, Long.MAX_VALUE).descriptor().shape());
        Tensor provenEmpty = Tensor.input(DataType.FLOAT64, Shape.ofDimensions(dynamic, new StaticDimension(0)));
        assertThrows(IllegalArgumentException.class, () -> provenEmpty.variance(0, 1));
        assertThrows(IllegalArgumentException.class, () -> known.variance(new int[]{99}, false, -1));
        assertThrows(IllegalArgumentException.class, () -> Tensor.input(DataType.INT32, Shape.of(3)).mean(99));
    }

    @Test
    void booleanMaskedAndArgExtremaValidationPrecedesAxisHandling() {
        Tensor input = Tensor.input(DataType.FLOAT32, Shape.of(2, 3));
        Tensor mask = Tensor.input(DataType.BOOL, Shape.of(3));
        Tensor mean = input.mean(-1, mask);
        assertEquals(Shape.of(2), mean.descriptor().shape());
        assertEquals(List.of(input, mask), mean.provenance().orElseThrow().producer().inputs());
        assertThrows(IllegalArgumentException.class, () -> input.sum(99, input));
        Tensor enlarging = Tensor.input(DataType.BOOL, Shape.of(4, 2, 3));
        assertThrows(IllegalArgumentException.class, () -> input.sum(1, enlarging));
        assertEquals(DataType.BOOL, mask.all().descriptor().dataType());
        assertEquals(Shape.scalar(), mask.any().descriptor().shape());
        assertThrows(IllegalArgumentException.class, () -> input.all(99));
        assertThrows(IllegalArgumentException.class, () -> mask.cumSum(99));
        assertEquals(new ReductionOperation.ArgMax(1, true, ArgExtremaTiePolicy.LAST_INDEX),
                operation(input.argMax(-1, true, ArgExtremaTiePolicy.LAST_INDEX)));
        assertEquals(new TensorDescriptor(DataType.INT64, Shape.of(2)), input.argMin(1).descriptor());
        Tensor empty = Tensor.input(DataType.INT64, Shape.of(2, 0));
        assertThrows(IllegalArgumentException.class, () -> empty.argMax(1));
        assertThrows(NullPointerException.class, () -> mask.argMax(99, false, null));
        assertThrows(IndexOutOfBoundsException.class, () -> Tensor.input(DataType.FLOAT32, Shape.scalar()).argMin(0));
    }

    @Test
    void orderingAndTopKKeepCanonicalSiblingsAndSymbolicDimensions() {
        var n = new DynamicDimension("N");
        Shape shape = Shape.ofDimensions(n, new StaticDimension(4));
        Tensor input = Tensor.input(DataType.BOOL, shape);
        assertSame(shape, input.sort(1).descriptor().shape());
        assertEquals(DataType.INT64, input.argsort(-1, true).descriptor().dataType());
        TopKResult result = input.topK(0, -1, false, false);
        TensorProducer producer = result.values().provenance().orElseThrow().producer();
        assertSame(producer, result.indices().provenance().orElseThrow().producer());
        assertSame(result.values(), producer.output(0));
        assertSame(result.indices(), producer.output(1));
        assertSame(result.values().descriptor().shape(), result.indices().descriptor().shape());
        assertSame(n, result.values().descriptor().shape().dimension(0));
        assertEquals(new ReductionOperation.TopK(1, 0, false, false), producer.operation());
        assertEquals(producer.outputDescriptors(), ReductionInference.infer((ReductionOperation) producer.operation(), List.of(input.descriptor())));
        assertThrows(IllegalArgumentException.class, () -> input.topK(5, 1));
        assertThrows(IndexOutOfBoundsException.class, () -> input.topK(-1, 99));
        assertEquals(Shape.of(100, 4), input.topK(100, 0).values().descriptor().shape());
    }

    @Test
    void gradientsComposeZeroSafeScansAndReuseSavedTopKIndices() {
        Tensor input = Tensor.input(DataType.FLOAT64, Shape.of(2, 3));
        Tensor product = input.prod(new int[]{1, 0}, false);
        Tensor derivative = vjp(product).getFirst();
        assertEquals(input.descriptor(), derivative.descriptor());
        assertTrue(nodes(derivative).stream().anyMatch(t -> operation(t) instanceof ReductionOperation.CumProd));
        Tensor sum = input.cumSum(1, true, true);
        Tensor scanDerivative = vjp(sum).getFirst();
        assertEquals(new ReductionOperation.CumSum(1, true, false), operation(scanDerivative));
        TopKResult topK = input.topK(2, 1);
        Tensor topKDerivative = vjp(topK.values()).getFirst();
        assertTrue(nodes(topKDerivative).contains(topK.indices()));
        assertEquals(input.descriptor(), topKDerivative.descriptor());
        Tensor mask = Tensor.input(DataType.BOOL, Shape.of(3));
        Tensor masked = input.mean(1, mask);
        List<Tensor> contributions = vjp(masked);
        assertEquals(input.descriptor(), contributions.getFirst().descriptor());
        assertNull(contributions.get(1));
        Tensor scan = input.cumProd(1, true, false);
        assertEquals(input.descriptor(), vjp(scan).getFirst().descriptor());
    }

    private static List<Tensor> vjp(Tensor output) {
        TensorProvenance provenance = output.provenance().orElseThrow();
        TensorProducer producer = provenance.producer();
        return ExtendedReductionVjpRules.apply((ReductionOperation) producer.operation(),
                producer.inputs(), producer.outputs(), provenance.outputIndex(), CreationOps.onesLike(output));
    }

    private static Operation operation(Tensor tensor) {
        return tensor.provenance().map(p -> p.producer().operation()).orElse(null);
    }

    private static Set<Tensor> nodes(Tensor root) {
        Set<Tensor> seen = Collections.newSetFromMap(new IdentityHashMap<>());
        collect(root, seen);
        return seen;
    }

    private static void collect(Tensor tensor, Set<Tensor> seen) {
        if (!seen.add(tensor)) return;
        tensor.provenance().ifPresent(p -> p.producer().inputs().forEach(t -> collect(t, seen)));
    }
}
