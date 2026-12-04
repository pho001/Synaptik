package io.github.pho001.synaptik.tensor;

import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.initialization.TensorInitializer;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertThrows;

class TensorInitializationTest {
    @Test void rejectsCustomPoliciesThatChangeTheRequestedBindingDescriptor() {
        Shape shape = Shape.of(2, 3);
        TensorInitializer wrongShape = (requested, type, seed) ->
                Tensor.full(Shape.scalar(), ScalarValue.one(type));
        TensorInitializer wrongType = (requested, type, seed) ->
                Tensor.full(requested, ScalarValue.float64(1));

        assertThrows(IllegalArgumentException.class,
                () -> Tensor.initialized(shape, DataType.FLOAT32, wrongShape, 42));
        assertThrows(IllegalArgumentException.class,
                () -> Tensor.initialized(shape, DataType.FLOAT32, wrongType, 42));
    }
}
