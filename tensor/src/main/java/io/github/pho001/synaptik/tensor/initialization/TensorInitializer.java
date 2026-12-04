package io.github.pho001.synaptik.tensor.initialization;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;

/**
 * A recipe for symbolic initial values with an explicit seed, independent of model or device state.
 * Implementations construct ordinary tensor expressions and preserve the requested shape and dtype;
 * invoking a recipe does not execute its graph or attach element storage to a Tensor.
 * <pre>{@code
 * TensorInitializer constant = (shape, type, seed) -> Tensor.full(
 *     shape, io.github.pho001.synaptik.tensor.dtype.ScalarValue.zero(type));
 * Tensor weights = constant.initialize(Shape.of(2, 3), DataType.FLOAT32, 42L);
 * // weights: lazy FLOAT32[2,3], mathematical elements zero; seed is unused.
 * }</pre>
 * <p>Initialized call forms:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportInitializer"}
 *
 */
@FunctionalInterface
public interface TensorInitializer {
    /**
     * Constructs a lazy initial-value expression for a parameter or other explicit input.
     * Implementations decide how the seed affects their recipe; no global generator is implied.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportInitializer"}
     *
     * @param shape requested logical extents to preserve in the result
     * @param dataType requested element representation to preserve in the result
     * @param seed explicit reproducibility input for random recipes; constant recipes may ignore it
     * @return tensor expression with the requested descriptor, not evaluated host values
     * @see Tensor#initialized(Shape, DataType, TensorInitializer, long)
     */
    Tensor initialize(Shape shape, DataType dataType, long seed);
}
