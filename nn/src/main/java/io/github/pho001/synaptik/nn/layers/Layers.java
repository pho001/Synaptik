package io.github.pho001.synaptik.nn.layers;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.internal.LayerState;
import io.github.pho001.synaptik.nn.layers.transformer.Positions;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.util.function.UnaryOperator;

/**
 * Reusable symbolic layer Models. Reusing the same returned Model shares its state identities;
 * another factory invocation declares independent state. Construction never samples state values.
 *
 * <p>See the initialized, shape-annotated consumer fragment:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersEmbedding0"}
 */
public final class Layers {
    private Layers() {}

    /**
     * Adds a learned [maxLength,features] table lookup to feature-last sequence activations.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersLearnedPositions0"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @param maxLength positive learned-position table row capacity; positions are checked against it rather than clipped
     * @param policy explicit canonical-state and preferred compute policy; construction does not allocate state values
     * @param seed explicit deterministic initialization input; no mutable global random stream is consumed
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model learnedPositions(String name, TensorDescriptor input, long maxLength,
                                         PrecisionPolicy policy, long seed) {
        return Positions.learned(name, input, maxLength, policy, seed);
    }

    /**
     * Adds a learned [maxLength,features] table lookup to feature-last sequence activations.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersLearnedPositions1"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @param maxLength positive learned-position table row capacity; positions are checked against it rather than clipped
     * @param explicitPositions whether an INT64 [batch,time] position input follows the activation instead of automatic zero-based positions
     * @param paddingMask whether to append explicit BOOL valid-row inputs; true mask entries retain the corresponding rows
     * @param policy explicit canonical-state and preferred compute policy; construction does not allocate state values
     * @param options immutable geometry, mode-independent configuration and cold initialization choices for this layer family
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model learnedPositions(String name, TensorDescriptor input, long maxLength,
                                         boolean explicitPositions, boolean paddingMask,
                                         PrecisionPolicy policy, InitializationOptions options) {
        return Positions.learned(name, input, maxLength, explicitPositions, paddingMask, policy, options);
    }

    /**
     * Creates parameter-free adjacent-pair rotation for [batch,heads,time,depth] activations.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersRotaryPositions0"}
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @param explicitPositions whether an INT64 [batch,time] position input follows the activation instead of automatic zero-based positions
     * @param paddingMask whether to append explicit BOOL valid-row inputs; true mask entries retain the corresponding rows
     * @param base finite positive adjacent-pair rotary frequency base; positions multiply inverse frequencies derived from it
     * @param policy explicit canonical-state and preferred compute policy; construction does not allocate state values
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model rotaryPositions(TensorDescriptor input, boolean explicitPositions,
                                        boolean paddingMask, double base, PrecisionPolicy policy) {
        return Positions.rotaryModel(input, explicitPositions, paddingMask, base, policy);
    }

    /**
     * Fluent pretrained table configuration; source reading is explicit and outside NN.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersEmbedding0"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @return this caller-coordinated builder for subsequent configuration
     */
    public static EmbeddingBuilder embedding(String name, TensorDescriptor input) {
        return new EmbeddingBuilder(name, input);
    }

    /**
     * Configures inverted dropout: training emits an explicit RNG update; inference is identity.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersDropout0"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @param probability finite element drop probability in [0,1); training rescales kept values, inference is identity
     * @param policy explicit canonical-state and preferred compute policy; construction does not allocate state values
     * @param seed explicit deterministic initialization input; no mutable global random stream is consumed
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model dropout(String name, TensorDescriptor input, double probability, PrecisionPolicy policy, long seed) {
        return LayerState.builder(name, input, policy, InitializationOptions.defaults(seed)).dropout(probability).build();
    }
    /**
     * Creates a stateless symbolic transform Model from an arbitrary {@code UnaryOperator<Tensor>}.
     * The callback may change the output descriptor but must not capture undeclared input leaves;
     * its inferred output signature must be stable across forward calls and modes.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersActivation0"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @param transform pure tensor-expression callback applied to the policy-prepared activation; declare any captured state through Model.define instead
     * @param policy explicit canonical-state and preferred compute policy; construction does not allocate state values
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model activation(String name, TensorDescriptor input, UnaryOperator<Tensor> transform, PrecisionPolicy policy) {
        return Model.builder().input(input).precision(policy).named(name).then(transform).build();
    }
}
