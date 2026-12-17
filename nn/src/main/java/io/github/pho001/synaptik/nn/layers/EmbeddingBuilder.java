package io.github.pho001.synaptik.nn.layers;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.Objects;

/**
 * Caller-coordinated fluent configuration; file reading belongs outside the NN module.
 *
 * <p>See the initialized, shape-annotated consumer fragment:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="embeddingTable"}
 */
public final class EmbeddingBuilder {
    private final String name;
    private final TensorDescriptor input;
    private final EmbeddingWeights weights;
    private PrecisionPolicy precision = PrecisionPolicy.FLOAT32;
    private boolean trainable = true;

    private EmbeddingBuilder(String name, TensorDescriptor input, EmbeddingWeights weights) {
        StateEntry.validateName(Objects.requireNonNull(name, "name"));
        this.name = name;
        this.input = Objects.requireNonNull(input, "input");
        if (input.dataType() != DataType.INT32 && input.dataType() != DataType.INT64)
            throw new IllegalArgumentException("Embedding IDs must be INT32 or INT64");
        this.weights = Objects.requireNonNull(weights, "weights");
    }

    /**
     * Uses explicitly loaded tokenizer-aligned table rows; file loading and token remapping remain outside NN.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="embeddingTable"}
     * @param name stable name for the table owner
     * @param ids INT32 or INT64 descriptor of the input IDs
     * @param weights explicitly loaded immutable F32 row-major table whose row order already matches tokenizer IDs, including special tokens
     * @return this caller-coordinated builder for subsequent configuration
     */
    public static EmbeddingBuilder pretrained(String name, TensorDescriptor ids, EmbeddingWeights weights) {
        return new EmbeddingBuilder(name, ids, weights);
    }

    /**
     * Selects the canonical-state and forward autocast policy; the final builder setting applies globally.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="embeddingTable"}
     * @param policy explicit canonical-state and preferred compute policy; construction does not allocate state values
     * @return this caller-coordinated builder for subsequent configuration
     */
    public EmbeddingBuilder precision(PrecisionPolicy policy) {
        precision = Objects.requireNonNull(policy, "policy");
        return this;
    }

    /**
     * Selects whether the table participates in the default optimizer selection without changing its state role.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="embeddingTable"}
     * @param value true to include the table in default optimization; false freezes selection but retains parameter state
     * @return this caller-coordinated builder for subsequent configuration
     */
    public EmbeddingBuilder trainable(boolean value) {
        trainable = value;
        return this;
    }

    /**
     * Declares a fresh parameter identity. Requesting initial state converts table values to
     * detached native-order host bytes; only the separate execution boundary uploads device state.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="embeddingTable"}
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public Model build() {
        Tensor table = Tensor.input(precision.parameterType(), Shape.of(weights.vocabularySize(), weights.embeddingSize()));
        Model model = Model.builder().input(input).precision(precision).named(name).embedding(table).build()
                .withInitialization(name + "/weight", weights::initialize, 0);
        return trainable ? model : model.withTrainableParameters(List.of());
    }
}
