package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexInference;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.OperationInference;
import io.github.pho001.synaptik.tensor.operation.ScatterReduction;
import io.github.pho001.synaptik.tensor.operation.SliceSpec;
import io.github.pho001.synaptik.tensor.ops.CreationOps;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import static org.junit.jupiter.api.Assertions.*;

class TensorIndexTransformTest {
    private static List<Tensor> vjp(Tensor output) {
        var source = output.provenance().orElseThrow();
        var producer = source.producer();
        return IndexVjpRules.apply((IndexOperation) producer.operation(), producer.inputs(),
                producer.outputs(), source.outputIndex(), CreationOps.onesLike(output));
    }

    @ParameterizedTest
    @EnumSource(DataType.class)
    void logicalMovementPreservesTypesAndCanonicalInference(DataType type) {
        Tensor x = Tensor.input(type, Shape.of(2, 3));
        for (Tensor result : List.of(x.permute(-1, -2), x.transpose(), x.contiguous(),
                x.flip(-1), x.sliceAxis(1, 0, 3, 2), x.select(-1, -1),
                x.pad(new long[]{0, 1}, new long[]{0, 2}, ScalarValue.zero(type)), x.tile(2, 1))) {
            assertSame(type, result.descriptor().dataType());
            var producer = result.provenance().orElseThrow().producer();
            assertSame(result, producer.output(0));
            assertEquals(List.of(result.descriptor()), OperationInference.infer(producer.operation(), List.of(x.descriptor())));
        }
        assertEquals(Shape.of(3, 2), x.transpose().descriptor().shape());
        assertEquals(Shape.of(2), x.select(-1, -1).descriptor().shape());
        assertThrows(IllegalStateException.class, () -> x.select(0, 0).transpose());
    }

    @Test void clipsSignedStridesAndRejectsDuplicateNormalizedAxes() {
        var shape = Shape.of(5);
        var result = IndexInference.slice(shape, new long[]{4}, new long[]{-6}, new int[]{-1}, new long[]{-2});
        assertEquals(new SliceSpec(List.of(4L), List.of(3L), List.of(0), List.of(-2L)), result);
        assertEquals(List.of(0L), IndexInference.slice(Shape.of(0), new long[]{Long.MAX_VALUE},
                new long[]{Long.MIN_VALUE}, new int[]{0}, new long[]{-1}).lengths());
        assertThrows(IllegalArgumentException.class, () -> IndexInference.slice(shape,
                new long[2], new long[2], new int[]{0, -1}, new long[]{1, 1}));
    }

    @Test
    void reverseSliceBoundsEmptyAxesAndCallerSnapshotsArePreserved() {
        Tensor x = Tensor.input(DataType.FLOAT64, Shape.of(6));
        long[] starts = {5}, ends = {Long.MIN_VALUE}, steps = {-2};
        int[] axes = {-1};
        Tensor reversed = x.slice(starts, ends, axes, steps);
        starts[0] = 0;
        ends[0] = 0;
        steps[0] = 1;
        axes[0] = 9;
        var slice = ((IndexOperation.Slice) reversed.provenance().orElseThrow().producer().operation()).slice();
        assertEquals(new SliceSpec(List.of(5L), List.of(3L), List.of(0), List.of(-2L)), slice);
        assertEquals(Shape.of(3), reversed.descriptor().shape());
        assertEquals(Shape.of(0), x.sliceAxis(0, -100, 100, -1).descriptor().shape());
        Tensor empty = Tensor.input(DataType.BOOL, Shape.of(0));
        assertEquals(Shape.of(0), empty.flip(0).descriptor().shape());
        assertEquals(Shape.of(0), empty.sliceAxis(0, 1, -1, Long.MIN_VALUE).descriptor().shape());
        assertEquals(Shape.scalar(), Tensor.input(DataType.BOOL, Shape.scalar()).permute().descriptor().shape());
        assertThrows(IllegalArgumentException.class, () -> x.permute(0, 0));
        assertThrows(IllegalArgumentException.class, () -> x.flip(0, -1));
        assertThrows(IllegalArgumentException.class, () -> x.sliceByLength(new long[]{0}, new long[]{2}, new int[]{0}, new long[]{-1}));
    }

    @Test
    void symbolicSlicesCropsAndCompositionRetainDimensionAlgebra() {
        var n = new DynamicDimension("N");
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(n, new StaticDimension(3)));
        assertThrows(IllegalArgumentException.class, () -> x.sliceAxis(0, 0, 2));
        assertEquals(x.descriptor(), x.flip(0).descriptor());
        Tensor selected = x.sliceByLength(new long[]{4}, new long[]{2}, new int[]{0}, new long[]{2});
        assertEquals(Shape.of(2, 3), selected.descriptor().shape());
        Tensor cropped = x.cropToShape(Shape.of(2, 3), Shape.of(4, 0));
        assertEquals(Shape.of(2, 3), cropped.descriptor().shape());
        assertEquals(x.descriptor(), x.sliceUpdate(cropped, Shape.of(4, 0)).descriptor());
        Tensor concat = Tensor.concat(0, x, x);
        assertEquals(DimensionExpressions.multiply(n, 2), concat.descriptor().shape().dimension(0));
        List<Tensor> contributions = vjp(concat);
        assertEquals(2, contributions.size());
        var second = (IndexOperation.Crop) contributions.get(1).provenance().orElseThrow().producer().operation();
        assertSame(n, second.prefixShape().dimension(0));
        assertEquals(x.descriptor(), contributions.get(1).descriptor());
        var other = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("M"), new StaticDimension(2)));
        assertEquals(Shape.ofDimensions(n, new StaticDimension(5)), Tensor.concat(1, x, other).descriptor().shape());
        assertEquals(Shape.ofDimensions(n, new StaticDimension(3), new StaticDimension(2)), Tensor.stack(-1, x, x).descriptor().shape());
        assertThrows(IndexOutOfBoundsException.class, () -> Tensor.concat(2, x));
        assertEquals(List.of(), Tensor.input(DataType.FLOAT32, Shape.of(0, 3)).unstack(0));
        assertThrows(UnsupportedOperationException.class, () -> Tensor.input(DataType.FLOAT32, Shape.of(2)).unstack(0).clear());
    }

    @Test
    void gatherNdBatchPrefixAndAxisIndexShapesFollowOriginalRules() {
        Tensor data = Tensor.input(DataType.FLOAT64, Shape.of(2, 3, 4));
        Tensor indices = Tensor.input(DataType.INT64, Shape.of(2, 5, 1));
        assertEquals(Shape.of(2, 5, 4), data.gatherNd(indices, 1).descriptor().shape());
        Tensor update = Tensor.input(DataType.FLOAT64, Shape.of(2, 5, 4));
        assertEquals(data.descriptor(), data.scatterNd(indices, update, ScatterReduction.ADD, 1).descriptor());
        assertThrows(IllegalArgumentException.class, () -> data.gatherNd(Tensor.input(DataType.INT32, Shape.of(7, 1)), 1));
        assertThrows(IllegalArgumentException.class, () -> data.gatherNd(Tensor.input(DataType.INT32, Shape.of(2, 5, 0)), 1));
        assertThrows(IllegalArgumentException.class, () -> data.gatherNd(Tensor.input(DataType.INT64, Shape.of(2, 5, 3)), 1));
        Shape dynamicDepth = Shape.ofDimensions(new StaticDimension(2), new DynamicDimension("K"));
        assertThrows(IllegalArgumentException.class, () -> data.gatherNd(Tensor.input(DataType.INT64, dynamicDepth), 1));
        Tensor scalarIndex = Tensor.input(DataType.INT32, Shape.scalar());
        assertEquals(Shape.of(2, 4), data.gather(scalarIndex, 1).descriptor().shape());
        assertEquals(Shape.of(6), scalarIndex.oneHot(6).descriptor().shape());
        assertSame(DataType.BOOL, scalarIndex.oneHot(6).descriptor().dataType());
        Tensor bad = Tensor.input(DataType.FLOAT32, Shape.of(9));
        var invalidType = assertThrows(IllegalArgumentException.class, () -> data.gather(bad, 1));
        assertTrue(invalidType.getMessage().contains("INT32 or INT64"));
        assertEquals(invalidType.getMessage(),
                assertThrows(IllegalArgumentException.class, () -> data.gather(bad, 99)).getMessage());
        Tensor boolData = Tensor.input(DataType.BOOL, Shape.of(2));
        Tensor index = Tensor.input(DataType.INT32, Shape.of(2));
        assertThrows(IllegalArgumentException.class, () -> boolData.scatterElements(index, boolData, 0, ScatterReduction.ADD));
        assertEquals(boolData.descriptor(), boolData.scatterElements(index, boolData, 0).descriptor());
    }

    @Test
    void elementsIndexingAllowsPrefixesOfNonselectedDimensions() {
        Tensor data = Tensor.input(DataType.FLOAT64, Shape.of(3, 2, 4));
        Shape prefix = Shape.of(2, 5, 3);
        Tensor indices = Tensor.input(DataType.INT64, prefix);
        Tensor updates = Tensor.input(DataType.FLOAT64, prefix);
        Tensor gathered = data.gatherElements(indices, -2);
        assertEquals(prefix, gathered.descriptor().shape());
        assertEquals(data.descriptor(), vjp(gathered).getFirst().descriptor());
        assertEquals(data.descriptor(), data.scatterElements(indices, updates, -2).descriptor());

        Tensor oversized = Tensor.input(DataType.INT32, Shape.of(4, 5, 3));
        Tensor oversizedUpdates = Tensor.input(DataType.FLOAT64, oversized.descriptor().shape());
        assertThrows(IllegalArgumentException.class, () -> data.gatherElements(oversized, 1));
        assertThrows(IllegalArgumentException.class, () -> data.scatterElements(oversized, oversizedUpdates, 1));
        assertThrows(IllegalArgumentException.class, () -> data.gatherElements(Tensor.input(DataType.INT32, Shape.of(2, 5)), 1));
        assertThrows(IllegalArgumentException.class, () -> data.scatterElements(indices, oversizedUpdates, 1));
        Shape empty = Shape.of(0, 5, 3);
        assertEquals(empty, data.gatherElements(Tensor.input(DataType.INT32, empty), 1).descriptor().shape());
    }

    @ParameterizedTest
    @EnumSource(ScatterReduction.class)
    void indexedGradientCoveragePreservesContributionsAndNondifferentiableIndexRole(ScatterReduction reduction) {
        Tensor data = Tensor.input(DataType.FLOAT64, Shape.of(3, 2));
        Tensor indices = Tensor.input(DataType.INT32, Shape.of(4, 1));
        Tensor elementUpdates = Tensor.input(DataType.FLOAT64, Shape.of(4, 1));
        Tensor output = data.scatterElements(indices, elementUpdates, 0, reduction);
        var contributions = vjp(output);
        assertEquals(3, contributions.size());
        assertEquals(data.descriptor(), contributions.get(0).descriptor());
        assertNull(contributions.get(1));
        assertEquals(elementUpdates.descriptor(), contributions.get(2).descriptor());
        Tensor ndIndices = Tensor.input(DataType.INT64, Shape.of(4, 1));
        Tensor updates = Tensor.input(DataType.FLOAT64, Shape.of(4, 2));
        Tensor ndOutput = data.scatterNd(ndIndices, updates, reduction);
        var ndContributions = vjp(ndOutput);
        assertEquals(data.descriptor(), ndContributions.get(0).descriptor());
        assertNull(ndContributions.get(1));
        assertEquals(updates.descriptor(), ndContributions.get(2).descriptor());
    }

    @Test
    void sliceUpdateAndTileGradientsRemainOrdinaryDifferentiableOperations() {
        Tensor data = Tensor.input(DataType.FLOAT64, Shape.of(8, 3));
        Tensor update = Tensor.input(DataType.FLOAT64, Shape.of(3, 3));
        Tensor placed = data.sliceUpdate(update, new long[]{6}, new int[]{0}, new long[]{-2});
        var contributions = vjp(placed);
        assertInstanceOf(IndexOperation.SliceUpdate.class, contributions.get(0).provenance().orElseThrow().producer().operation());
        assertInstanceOf(IndexOperation.Slice.class, contributions.get(1).provenance().orElseThrow().producer().operation());
        assertEquals(update.descriptor(), contributions.get(1).descriptor());
        assertEquals(data.descriptor(), data.tile(2, 4).sum().backward().get(data).descriptor());
        Tensor derivative = placed.sum().backward().get(update);
        assertEquals(update.descriptor(), derivative.descriptor());
        assertEquals(data.descriptor(), derivative.sum().backward().get(data).descriptor());
        assertThrows(IllegalArgumentException.class, () -> IndexInference.infer(new IndexOperation.Slice(new SliceSpec(List.of(7L), List.of(2L), List.of(0), List.of(1L))), List.of(data.descriptor())));
    }
}
