package io.github.pho001.synaptik.nn.layers;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.Initializer;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class PositionsTest {
    @Test void learnedDeclaresColdIndependentTrainableTablesAndSymbolicTransientInputs() {
        var batch = new DynamicDimension("B");
        var time = new DynamicDimension("T");
        var input = new TensorDescriptor(DataType.FLOAT32,
                Shape.ofDimensions(batch, time, new StaticDimension(4)));
        var bt = Shape.ofDimensions(batch, time);
        var fans = new ArrayList<List<Long>>();
        Initializer cold = new Initializer() {
            @Override public byte[] initialize(StateEntry entry, long seed) { throw new AssertionError("sampled host values"); }
            @Override public Tensor initialize(Shape shape, DataType type, long seed) { throw new AssertionError("sampled graph"); }
        };
        var options = new Layers.Options(71, (in, out) -> { fans.add(List.of(in, out)); return cold; }, cold);
        for (var policy : PrecisionPolicy.values()) {
            var model = Positions.learned("position", input, 32, true, true, policy, options);
            assertEquals(List.of(input, new TensorDescriptor(DataType.INT64, bt), new TensorDescriptor(DataType.BOOL, bt)),
                    model.inputDescriptors());
            assertEquals(List.of("position/weight"), model.trainableParameters());
            assertEquals(new TensorDescriptor(policy.parameterType(), Shape.of(32, 4)),
                    model.schema().entry("position/weight").descriptor());
            assertEquals(1, model.initializations().size());
            assertEquals(71, model.initializations().get("position/weight").seed());
            assertThrows(AssertionError.class, model::initialState);
            var another = Positions.learned("position", input, 32, true, true, policy, options);
            assertNotSame(model.stateInputs().get("position/weight"), another.stateInputs().get("position/weight"));
        }
        assertTrue(fans.stream().allMatch(value -> value.equals(List.of(4L, 32L))));
    }

    @Test void rotaryPreservesEveryFloatingDtypeAndRejectsInvalidGeometry() {
        Tensor positions = Tensor.input(DataType.INT32, Shape.of(2, 3));
        for (DataType type : DataType.values()) if (type.isFloating()) {
            Tensor x = Tensor.input(type, Shape.of(2, 5, 3, 6));
            assertEquals(x.descriptor(), Positions.rotary(x, positions, 10000).descriptor());
        }
        Tensor x = Tensor.input(DataType.FLOAT64, Shape.of(2, 5, 3, 6));
        for (double base : new double[]{0, -1, Double.NaN, Double.POSITIVE_INFINITY})
            assertThrows(IllegalArgumentException.class, () -> Positions.rotary(x, positions, base));
        for (long width : new long[]{0, 3})
            assertThrows(IllegalArgumentException.class, () -> Positions.rotary(
                    Tensor.input(DataType.FLOAT32, Shape.of(2, 1, 3, width)), positions, 10000));
        assertThrows(IllegalArgumentException.class, () -> Positions.rotary(x,
                Tensor.input(DataType.FLOAT32, Shape.of(2, 3)), 10000));
        assertThrows(IllegalArgumentException.class, () -> Positions.rotary(x,
                Tensor.input(DataType.INT64, Shape.of(2, 4)), 10000));
        assertThrows(IllegalArgumentException.class, () -> Positions.learned("position", x.descriptor(), 8,
                PrecisionPolicy.FLOAT64, 0));
        var model = Positions.rotaryModel(x.descriptor(), true, true, 10000, PrecisionPolicy.FLOAT64);
        assertTrue(model.parameters().isEmpty());
        assertTrue(model.initializations().isEmpty());
        assertEquals(x.descriptor(), model.outputDescriptor());
    }
}
