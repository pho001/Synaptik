package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.*;
import io.github.pho001.synaptik.tensor.ops.CreationOps;
import io.github.pho001.synaptik.tensor.shape.*;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.Set;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class SpatialAutogradTest {
    private static Tensor input(DataType type, long... shape) {
        return Tensor.input(new TensorDescriptor(type, Shape.of(shape)));
    }

    @Test
    void groupedBiasedConvolutionsBuildAllCotangentsAndMixedDerivatives() {
        Tensor x2 = input(DataType.FLOAT32, 2, 4, 5, 6);
        Tensor w2 = input(DataType.FLOAT64, 6, 2, 2, 3);
        Tensor b2 = input(DataType.FLOAT32, 6);
        Tensor y2 = x2.conv2d(w2, b2, new Conv2dAttrs(2, 1, 1, 1, 1, 1, 2));
        var gradients2 = y2.sum().backward();
        assertEquals(x2.descriptor(), gradients2.get(x2).descriptor());
        assertEquals(w2.descriptor(), gradients2.get(w2).descriptor());
        assertEquals(b2.descriptor(), gradients2.get(b2).descriptor());
        assertEquals(w2.descriptor(), gradients2.get(x2).sum().backward().get(w2).descriptor());

        Tensor x3 = input(DataType.FLOAT32, 1, 4, 4, 5, 6);
        Tensor w3 = input(DataType.FLOAT32, 6, 2, 2, 2, 3);
        Tensor b3 = input(DataType.FLOAT32, 6);
        Tensor y3 = x3.conv3d(w3, b3, new Conv3dAttrs(1, 2, 1, 0, 1, 1, 1, 1, 1, 2));
        var gradients3 = y3.sum().backward();
        assertEquals(x3.descriptor(), gradients3.get(x3).descriptor());
        assertEquals(w3.descriptor(), gradients3.get(w3).descriptor());
        assertEquals(b3.descriptor(), gradients3.get(b3).descriptor());
        assertTrue(reachable(gradients3.get(w3)).contains(x3));
    }

    @Test
    void convolutionAndWindowsRetainSymbolicBatchAndSpatialDimensions() {
        Dimension n = new DynamicDimension("n"), h = new DynamicDimension("h"), w = new DynamicDimension("w");
        Tensor input = Tensor.input(new TensorDescriptor(DataType.FLOAT32,
                Shape.ofDimensions(n, new StaticDimension(4), h, w)));
        Tensor weight = input(DataType.FLOAT32, 6, 2, 3, 3);
        Tensor output = input.conv2d(weight, new Conv2dAttrs(1, 1, 1, 1, 1, 1, 2));
        var contributions = apply(output, CreationOps.onesLike(output));
        assertEquals(input.descriptor(), contributions.get(0).descriptor());
        assertEquals(weight.descriptor(), contributions.get(1).descriptor());
        assertSame(input.descriptor().shape(), contributions.get(0).descriptor().shape());
    }

    @Test
    void configurableUnfoldPaddingHasNoAdjointAndFoldUsesZeroPadding() {
        Tensor input = input(DataType.FLOAT32, 1, 2, 3, 4);
        var window = new Window2dAttrs(2, 3, 1, 2, 1, 1, 1, 1, true);
        ScalarValue padding = ScalarValue.float32(Float.NaN);
        Tensor columns = input.unfold2d(window, padding);
        Tensor gradient = apply(columns, CreationOps.onesLike(columns)).getFirst();
        assertEquals(input.descriptor(), gradient.descriptor());
        assertInstanceOf(SpatialOperation.Fold2d.class, gradient.provenance().orElseThrow().producer().operation());
        Tensor columnGradient = apply(gradient, CreationOps.onesLike(gradient)).getFirst();
        assertInstanceOf(SpatialOperation.Unfold2d.class, columnGradient.provenance().orElseThrow().producer().operation());
        assertEquals(columns.descriptor(), columnGradient.descriptor());
    }

    @Test
    void averagePoolAndAxisWindowsSupportRepeatedDifferentiation() {
        Tensor input = input(DataType.FLOAT32, 1, 2, 5);
        Tensor pooled = input.averagePool1d(new AveragePool1dAttrs(3, 2, 1, 1, true));
        Tensor derivative = pooled.mul(pooled).sum().backward().get(input);
        assertEquals(input.descriptor(), derivative.descriptor());
        assertEquals(input.descriptor(), derivative.sum().backward().get(input).descriptor());
        Tensor axis = input.unfold(-1, 3, 1);
        Tensor axisGradient = axis.mul(axis).sum().backward().get(input);
        assertEquals(input.descriptor(), axisGradient.descriptor());
        assertEquals(input.descriptor(), axisGradient.sum().backward().get(input).descriptor());
        Tensor volume = input(DataType.FLOAT32, 1, 2, 3, 3, 3);
        Tensor average3d = volume.averagePool3d(new AveragePool3dAttrs(2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, true));
        assertEquals(volume.descriptor(), average3d.sum().backward().get(volume).descriptor());
    }

    private static java.util.List<Tensor> apply(Tensor output, Tensor gradient) {
        var provenance = output.provenance().orElseThrow();
        var producer = provenance.producer();
        return SpatialVjpRules.apply((SpatialOperation) producer.operation(), producer.inputs(),
                producer.outputs(), provenance.outputIndex(), gradient);
    }

    private static Set<Tensor> reachable(Tensor output) {
        Set<Tensor> result = Collections.newSetFromMap(new IdentityHashMap<>());
        visit(output, result);
        return result;
    }

    private static void visit(Tensor tensor, Set<Tensor> visited) {
        if (!visited.add(tensor)) return;
        tensor.provenance().ifPresent(provenance -> provenance.producer().inputs().forEach(input -> visit(input, visited)));
    }
}
