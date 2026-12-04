package io.github.pho001.synaptik.tensor;
import io.github.pho001.synaptik.tensor.ops.RandomOps;
import io.github.pho001.synaptik.tensor.operation.StructuredInference;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.Objects;
/**
 * Immutable symbolic INT64[2] key/counter pair; contains no sampled data or mutable generator.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportRngResults"}
 */
public final class GraphRngState {
    private final Tensor tensor;
    private GraphRngState(Tensor tensor) {
        this.tensor = Objects.requireNonNull(tensor, "tensor");
        if (!StructuredInference.state().equals(tensor.descriptor())) throw new IllegalArgumentException("state must be INT64[2]");
    }
    /**
     * Constructs a lazy key/counter constant, not a mutable host generator.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportRngResults"}
     * @param key deterministic stream key encoded as INT64
     * @param counter initial stream position encoded as INT64
     * @return immutable symbolic state
     */
    public static GraphRngState initial(long key, long counter) {
        return new GraphRngState(RandomOps.initialState(key, counter));
    }
    /**
     * Wraps an explicit INT64[2] value, including a symbolic input leaf supplied by runtime state.
     * No numerical values are inspected, sampled or retained outside the ordinary lazy DAG.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportRngResults"}
     *
     * @param tensor explicit key/counter expression
     * @return immutable wrapper retaining the supplied expression
     * @throws NullPointerException if tensor is null
     * @throws IllegalArgumentException if tensor is not INT64[2]
     */
    public static GraphRngState fromTensor(Tensor tensor) {
        return new GraphRngState(tensor);
    }
    /**
     * {@return symbolic INT64[2] key/counter port, never host storage}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportRngResults"}
     */
    public Tensor tensor() { return tensor; }
    /**
     * Constructs unit-uniform samples without mutating this state.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportRngResults"}
     *
     * @param shape requested sample extents
     * @param dataType requested floating representation
     * @return lazy samples and explicit successor state
     * @throws IllegalArgumentException if shape or dtype is inadmissible
     */
    public RandomResult uniform(Shape shape, DataType dataType) {
        return RandomOps.uniform(shape, dataType, this);
    }
    /**
     * Constructs standard-normal samples without mutating this state.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportRngResults"}
     *
     * @param shape requested sample extents
     * @param dataType requested floating representation
     * @return lazy samples and explicit successor state
     * @throws IllegalArgumentException if shape or dtype is inadmissible
     */
    public RandomResult normal(Shape shape, DataType dataType) {
        return RandomOps.normal(shape, dataType, this);
    }
    /**
     * Constructs dropout consuming this exact state position.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportRngResults"}
     *
     * @param input floating expression to mask
     * @param probability drop probability
     * @return masked output and successor state
     * @throws IllegalArgumentException if input or probability is inadmissible
     */
    public DropoutResult dropout(Tensor input, double probability) {
        var producer = RandomOps.dropoutProducer(input, probability, tensor);
        return new DropoutResult(producer.output(0), new GraphRngState(producer.output(2)));
    }
}
