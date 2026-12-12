package io.github.pho001.synaptik.nn.layers;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.Initializer;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.initialization.WeightInitializer;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelBuilder;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.operation.*;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.TransposedConvolution;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.Objects;
import java.util.function.Function;
import java.util.function.IntFunction;
import java.util.function.UnaryOperator;

/**
 * Reusable symbolic layer Models. Reusing the same returned Model shares its state identities;
 * another factory invocation declares independent state. Construction never samples state values.
 *
 * <p>See the initialized, shape-annotated consumer fragment:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersLinear0"}
 */
public final class Layers {
    private Layers() {}

    /**
     * Lazy selection of compatible output tuples; the predicate is a read-only scalar BOOL Model.
     *
     * <p>Structured bodies treat parameters as read-only. Capturing a body that publishes
     * a PARAMETER update is rejected; BUFFER/RNG updates are explicitly threaded.</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersConditional0"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param predicate read-only scalar BOOL condition with the branch input signature; it must not publish state updates
     * @param whenTrue model executed when the scalar predicate is true; its full output signature must match the false branch
     * @param whenFalse model executed when the scalar predicate is false; its full output signature must match the true branch
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model conditional(String name, Model predicate, Model whenTrue, Model whenFalse) {
        return NNBranches.conditional(name, predicate, whenTrue, whenFalse);
    }

    /**
     * Constructs a lazy scalar-BOOL branch with identical branch tuple descriptors and explicitly threaded state.
     *
     * <p>Structured bodies treat parameters as read-only. Capturing a body that publishes
     * a PARAMETER update is rejected; BUFFER/RNG updates are explicitly threaded.</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersConditional1"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param predicate read-only scalar BOOL condition with the branch input signature; it must not publish state updates
     * @param whenTrue model executed when the scalar predicate is true; its full output signature must match the false branch
     * @param whenFalse model executed when the scalar predicate is false; its full output signature must match the true branch
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model conditional(String name, Function<List<Tensor>, Tensor> predicate,
                                    Model whenTrue, Model whenFalse) {
        return conditional(name, ControlState.predicate(whenTrue, predicate), whenTrue, whenFalse);
    }

    /**
     * Statically repeats a tuple-preserving block with shared state, including the zero-count identity.
     *
     * <p>Structured bodies treat parameters as read-only. Capturing a body that publishes
     * a PARAMETER update is rejected; BUFFER/RNG updates are explicitly threaded.</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersRepeat0"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param count number of static repetitions; a shared block permits zero, while a factory requires a positive count
     * @param block tuple-preserving model reused at each repetition; shared state is threaded between invocations
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model repeat(String name, int count, Model block) {
        return NNBranches.repeat(name, count, block);
    }

    /**
     * Constructs one block per index, once; count must be positive to determine the boundary.
     *
     * <p>Structured bodies treat parameters as read-only. Capturing a body that publishes
     * a PARAMETER update is rejected; BUFFER/RNG updates are explicitly threaded.</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersRepeat1"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param count number of static repetitions; a shared block permits zero, while a factory requires a positive count
     * @param factory construction-time callback invoked once per zero-based repetition index; fresh models give independent state
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model repeat(String name, int count, IntFunction<Model> factory) {
        return NNBranches.repeat(name, count, factory);
    }

    /**
     * Body inputs are carry followed by read-only invariants; outputs are the next carry.
     * Changed buffers/RNG are threaded internally. The condition must not publish updates.
     *
     * <p>Structured bodies treat parameters as read-only. Capturing a body that publishes
     * a PARAMETER update is rejected; BUFFER/RNG updates are explicitly threaded.</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersWhileLoop0"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param carryCount number of leading public carry ports; while requires at least one, scan permits zero
     * @param condition read-only scalar BOOL loop condition over carry followed by invariants; it must not publish updates
     * @param body closed loop body taking carry then invariants and returning exactly descriptor-matching next carry
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model whileLoop(String name, int carryCount, Model condition, Model body) {
        return NNLoops.whileLoop(name, carryCount, condition, body);
    }

    /**
     * Constructs a closed loop over leading carry ports and read-only invariants, with explicit mutable-state carry.
     *
     * <p>Structured bodies treat parameters as read-only. Capturing a body that publishes
     * a PARAMETER update is rejected; BUFFER/RNG updates are explicitly threaded.</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersWhileLoop1"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param carryCount number of leading public carry ports; while requires at least one, scan permits zero
     * @param condition read-only scalar BOOL loop condition over carry followed by invariants; it must not publish updates
     * @param body closed loop body taking carry then invariants and returning exactly descriptor-matching next carry
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model whileLoop(String name, int carryCount, Function<List<Tensor>, Tensor> condition, Model body) {
        return whileLoop(name, carryCount, ControlState.predicate(body, condition), body);
    }

    /**
     * Step inputs: carry, sequence slices, read-only invariants. Step outputs: next carry, emissions.
     * The supplied descriptors describe full sequences with a common static time extent at
     * sequenceAxis. Returned outputs are final carry followed by time-major emitted sequences.
     * Reverse traversal preserves original time positions in emissions; zero steps preserve state.
     *
     * <p>Structured bodies treat parameters as read-only. Capturing a body that publishes
     * a PARAMETER update is rejected; BUFFER/RNG updates are explicitly threaded.</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersScan0"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param step scan body taking carry, sequence slices and invariants, returning next carry followed by emissions
     * @param carryCount number of leading public carry ports; while requires at least one, scan permits zero
     * @param sequences descriptors of full sequences, not slices; their selected static time extents must agree
     * @param sequenceAxis time axis of each full sequence, with negative axes normalized per rank; emissions are always time-major
     * @param reverse whether to traverse time backward while preserving original time positions in emitted sequences
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model scan(String name, Model step, int carryCount, List<TensorDescriptor> sequences,
                             int sequenceAxis, boolean reverse) {
        return NNLoops.scan(name, step, carryCount, sequences, sequenceAxis, reverse);
    }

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
                                         PrecisionPolicy policy, Options options) {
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
     * Per-factory initialization; fan geometry is inferred by the underlying builder recipe.
     *
     * <p>Cold root seed and layout-aware weight/bias policies, independent of all tensor storage.</p>
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="layersOptions"}
     * @param seed explicit deterministic initialization input; no mutable global random stream is consumed
     * @param weights fan-aware selector receiving the applying layer's actual incoming/outgoing geometry and returning a cold weight recipe
     * @param biases cold floating bias initializer; does not replace canonical normalization unit scales
     */
    public record Options(long seed, WeightInitializer weights, Initializer biases) {
        /**
         * Validates and snapshots the immutable configuration; numerical state initialization remains explicit.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="layersOptions"}
         */
        public Options {
            Objects.requireNonNull(weights, "weights");
            Objects.requireNonNull(biases, "biases");
        }
        /**
         * Returns immutable family defaults with explicit geometry, precision and cold initialization seed.
         * Uses Glorot-uniform weight policies and exact-zero bias recipes with the supplied seed.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="layersOptions"}
         * @param seed explicit deterministic initialization input; no mutable global random stream is consumed
         * @return validated immutable options with the requested configuration; the original instance is unchanged
         */
        public static Options defaults(long seed) {
            return new Options(seed, Initializers.glorotUniform(), Initializers.zeros());
        }
    }

    private static ModelBuilder builder(String name, TensorDescriptor input, PrecisionPolicy policy, Options options) {
        Objects.requireNonNull(options, "options");
        return Model.builder().input(input).precision(policy).seed(options.seed())
                .weights(options.weights()).biases(options.biases()).named(name);
    }

    private static ModelBuilder builder(String name, TensorDescriptor input, PrecisionPolicy policy) {
        return Model.builder().input(input).precision(policy).named(name);
    }

    /**
     * Appends or creates a feature-last affine map with weight [out,in] and output input @ weight.T plus optional bias.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersLinear0"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @param outFeatures positive output feature width; weight rows and optional bias use this extent
     * @param policy explicit canonical-state and preferred compute policy; construction does not allocate state values
     * @param seed explicit deterministic initialization input; no mutable global random stream is consumed
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model linear(String name, TensorDescriptor input, long outFeatures,
                               PrecisionPolicy policy, long seed) {
        return linear(name, input, outFeatures, true, policy, Options.defaults(seed));
    }

    /**
     * Appends or creates a feature-last affine map with weight [out,in] and output input @ weight.T plus optional bias.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersLinear1"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @param outFeatures positive output feature width; weight rows and optional bias use this extent
     * @param bias whether to declare and add trainable affine biases; false omits their state entries
     * @param policy explicit canonical-state and preferred compute policy; construction does not allocate state values
     * @param options immutable geometry, mode-independent configuration and cold initialization choices for this layer family
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model linear(String name, TensorDescriptor input, long outFeatures, boolean bias,
                               PrecisionPolicy policy, Options options) {
        return builder(name, input, policy, options).linear(outFeatures, bias).build();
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
     * Declares a vocabulary table lookup for integer IDs; output appends the table feature dimension.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersEmbedding1"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @param vocabularySize positive table row count; rows must already match tokenizer IDs including special tokens
     * @param embeddingSize positive number of floating features stored per vocabulary row
     * @param policy explicit canonical-state and preferred compute policy; construction does not allocate state values
     * @param seed explicit deterministic initialization input; no mutable global random stream is consumed
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model embedding(String name, TensorDescriptor input, long vocabularySize, long embeddingSize,
                                  PrecisionPolicy policy, long seed) {
        return embedding(name, input, vocabularySize, embeddingSize, policy, Options.defaults(seed));
    }

    /**
     * Declares a vocabulary table lookup for integer IDs; output appends the table feature dimension.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersEmbedding2"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @param vocabularySize positive table row count; rows must already match tokenizer IDs including special tokens
     * @param embeddingSize positive number of floating features stored per vocabulary row
     * @param policy explicit canonical-state and preferred compute policy; construction does not allocate state values
     * @param options immutable geometry, mode-independent configuration and cold initialization choices for this layer family
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model embedding(String name, TensorDescriptor input, long vocabularySize, long embeddingSize,
                                  PrecisionPolicy policy, Options options) {
        return builder(name, input, policy, options).embedding(vocabularySize, embeddingSize).build();
    }

    /**
     * Returns immutable declared neural-network metadata without executing tensor expressions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersConv1d0"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @param outChannels positive output-channel count, divisible by the convolution group count
     * @param kernelWidth positive spatial window extent along width; kernel-only pooling uses this as its stride
     * @param attrs explicit channel-first spatial kernel/stride/padding/dilation configuration; convolution attributes also specify groups
     * @param bias whether to declare and add trainable affine biases; false omits their state entries
     * @param policy explicit canonical-state and preferred compute policy; construction does not allocate state values
     * @param seed explicit deterministic initialization input; no mutable global random stream is consumed
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model conv1d(String name, TensorDescriptor input, long outChannels, long kernelWidth,
                               Conv1dAttrs attrs, boolean bias, PrecisionPolicy policy, long seed) {
        return conv1d(name, input, outChannels, kernelWidth, attrs, bias, policy, Options.defaults(seed));
    }

    /**
     * Returns immutable declared neural-network metadata without executing tensor expressions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersConv1d1"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @param outChannels positive output-channel count, divisible by the convolution group count
     * @param kernelWidth positive spatial window extent along width; kernel-only pooling uses this as its stride
     * @param attrs explicit channel-first spatial kernel/stride/padding/dilation configuration; convolution attributes also specify groups
     * @param bias whether to declare and add trainable affine biases; false omits their state entries
     * @param policy explicit canonical-state and preferred compute policy; construction does not allocate state values
     * @param options immutable geometry, mode-independent configuration and cold initialization choices for this layer family
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model conv1d(String name, TensorDescriptor input, long outChannels, long kernelWidth,
                               Conv1dAttrs attrs, boolean bias, PrecisionPolicy policy, Options options) {
        return builder(name, input, policy, options).conv1d(outChannels, kernelWidth, attrs, bias).build();
    }

    /**
     * Returns immutable declared neural-network metadata without executing tensor expressions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersConv2d0"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @param outChannels positive output-channel count, divisible by the convolution group count
     * @param kernelHeight positive spatial window extent along height; kernel-only pooling uses this as its stride
     * @param kernelWidth positive spatial window extent along width; kernel-only pooling uses this as its stride
     * @param attrs explicit channel-first spatial kernel/stride/padding/dilation configuration; convolution attributes also specify groups
     * @param bias whether to declare and add trainable affine biases; false omits their state entries
     * @param policy explicit canonical-state and preferred compute policy; construction does not allocate state values
     * @param seed explicit deterministic initialization input; no mutable global random stream is consumed
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model conv2d(String name, TensorDescriptor input, long outChannels, long kernelHeight, long kernelWidth,
                               Conv2dAttrs attrs, boolean bias, PrecisionPolicy policy, long seed) {
        return conv2d(name, input, outChannels, kernelHeight, kernelWidth, attrs, bias, policy, Options.defaults(seed));
    }

    /**
     * Returns immutable declared neural-network metadata without executing tensor expressions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersConv2d1"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @param outChannels positive output-channel count, divisible by the convolution group count
     * @param kernelHeight positive spatial window extent along height; kernel-only pooling uses this as its stride
     * @param kernelWidth positive spatial window extent along width; kernel-only pooling uses this as its stride
     * @param attrs explicit channel-first spatial kernel/stride/padding/dilation configuration; convolution attributes also specify groups
     * @param bias whether to declare and add trainable affine biases; false omits their state entries
     * @param policy explicit canonical-state and preferred compute policy; construction does not allocate state values
     * @param options immutable geometry, mode-independent configuration and cold initialization choices for this layer family
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model conv2d(String name, TensorDescriptor input, long outChannels, long kernelHeight, long kernelWidth,
                               Conv2dAttrs attrs, boolean bias, PrecisionPolicy policy, Options options) {
        return builder(name, input, policy, options).conv2d(outChannels, kernelHeight, kernelWidth, attrs, bias).build();
    }

    /**
     * Returns immutable declared neural-network metadata without executing tensor expressions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersConv3d0"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @param outChannels positive output-channel count, divisible by the convolution group count
     * @param kernelDepth positive spatial window extent along depth; kernel-only pooling uses this as its stride
     * @param kernelHeight positive spatial window extent along height; kernel-only pooling uses this as its stride
     * @param kernelWidth positive spatial window extent along width; kernel-only pooling uses this as its stride
     * @param attrs explicit channel-first spatial kernel/stride/padding/dilation configuration; convolution attributes also specify groups
     * @param bias whether to declare and add trainable affine biases; false omits their state entries
     * @param policy explicit canonical-state and preferred compute policy; construction does not allocate state values
     * @param seed explicit deterministic initialization input; no mutable global random stream is consumed
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model conv3d(String name, TensorDescriptor input, long outChannels,
                               long kernelDepth, long kernelHeight, long kernelWidth,
                               Conv3dAttrs attrs, boolean bias, PrecisionPolicy policy, long seed) {
        return conv3d(name, input, outChannels, kernelDepth, kernelHeight, kernelWidth,
                attrs, bias, policy, Options.defaults(seed));
    }

    /**
     * Returns immutable declared neural-network metadata without executing tensor expressions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersConv3d1"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @param outChannels positive output-channel count, divisible by the convolution group count
     * @param kernelDepth positive spatial window extent along depth; kernel-only pooling uses this as its stride
     * @param kernelHeight positive spatial window extent along height; kernel-only pooling uses this as its stride
     * @param kernelWidth positive spatial window extent along width; kernel-only pooling uses this as its stride
     * @param attrs explicit channel-first spatial kernel/stride/padding/dilation configuration; convolution attributes also specify groups
     * @param bias whether to declare and add trainable affine biases; false omits their state entries
     * @param policy explicit canonical-state and preferred compute policy; construction does not allocate state values
     * @param options immutable geometry, mode-independent configuration and cold initialization choices for this layer family
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model conv3d(String name, TensorDescriptor input, long outChannels,
                               long kernelDepth, long kernelHeight, long kernelWidth,
                               Conv3dAttrs attrs, boolean bias, PrecisionPolicy policy, Options options) {
        return builder(name, input, policy, options)
                .conv3d(outChannels, kernelDepth, kernelHeight, kernelWidth, attrs, bias).build();
    }

    /**
     * Creates channel-first transposed convolution with automatic weights and optional zero bias.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="transposedConvolution"}
     * @param name stable layer and state path
     * @param input floating descriptor {@code [N,Cin,...]} with positive static {@code Cin} divisible by groups
     * @param outChannels positive output-channel count divisible by groups
     * @param geometry one descriptor per spatial axis, with explicit positive kernel extents and optional bias
     * @param policy canonical-state and forward precision policy
     * @return symbolic model with declared state but no allocated parameter values
     */
    public static Model convTranspose(String name, TensorDescriptor input, long outChannels,
                                      TransposedConvolution geometry, PrecisionPolicy policy) {
        return builder(name, input, policy).convTranspose(outChannels, geometry).build();
    }

    /**
     * Creates channel-first transposed convolution with configurable parameter initialization.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="transposedConvolution"}
     * @param name stable layer and state path
     * @param input floating descriptor {@code [N,Cin,...]} with positive static {@code Cin} divisible by groups
     * @param outChannels positive output-channel count divisible by groups
     * @param geometry one descriptor per spatial axis, with explicit positive kernel extents and optional bias
     * @param policy canonical-state and forward precision policy
     * @param options weight and bias initializers and their seed
     * @return symbolic model with declared state but no allocated parameter values
     */
    public static Model convTranspose(String name, TensorDescriptor input, long outChannels,
                                      TransposedConvolution geometry, PrecisionPolicy policy, Options options) {
        return builder(name, input, policy, options).convTranspose(outChannels, geometry).build();
    }

    /**
     * Returns immutable declared neural-network metadata without executing tensor expressions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersMaxPool1d0"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @param attrs explicit channel-first spatial kernel/stride/padding/dilation configuration; convolution attributes also specify groups
     * @param policy explicit canonical-state and preferred compute policy; construction does not allocate state values
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model maxPool1d(String name, TensorDescriptor input, MaxPool1dAttrs attrs, PrecisionPolicy policy) {
        return builder(name, input, policy).maxPool1d(attrs).build();
    }
    /**
     * Returns immutable declared neural-network metadata without executing tensor expressions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersMaxPool2d0"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @param attrs explicit channel-first spatial kernel/stride/padding/dilation configuration; convolution attributes also specify groups
     * @param policy explicit canonical-state and preferred compute policy; construction does not allocate state values
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model maxPool2d(String name, TensorDescriptor input, MaxPool2dAttrs attrs, PrecisionPolicy policy) {
        return builder(name, input, policy).maxPool2d(attrs).build();
    }
    /**
     * Returns immutable declared neural-network metadata without executing tensor expressions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersMaxPool3d0"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @param attrs explicit channel-first spatial kernel/stride/padding/dilation configuration; convolution attributes also specify groups
     * @param policy explicit canonical-state and preferred compute policy; construction does not allocate state values
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model maxPool3d(String name, TensorDescriptor input, MaxPool3dAttrs attrs, PrecisionPolicy policy) {
        return builder(name, input, policy).maxPool3d(attrs).build();
    }
    /**
     * Returns immutable declared neural-network metadata without executing tensor expressions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersAveragePool1d0"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @param attrs explicit channel-first spatial kernel/stride/padding/dilation configuration; convolution attributes also specify groups
     * @param policy explicit canonical-state and preferred compute policy; construction does not allocate state values
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model averagePool1d(String name, TensorDescriptor input, AveragePool1dAttrs attrs, PrecisionPolicy policy) {
        return builder(name, input, policy).averagePool1d(attrs).build();
    }
    /**
     * Returns immutable declared neural-network metadata without executing tensor expressions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersAveragePool2d0"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @param attrs explicit channel-first spatial kernel/stride/padding/dilation configuration; convolution attributes also specify groups
     * @param policy explicit canonical-state and preferred compute policy; construction does not allocate state values
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model averagePool2d(String name, TensorDescriptor input, AveragePool2dAttrs attrs, PrecisionPolicy policy) {
        return builder(name, input, policy).averagePool2d(attrs).build();
    }
    /**
     * Returns immutable declared neural-network metadata without executing tensor expressions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersAveragePool3d0"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @param attrs explicit channel-first spatial kernel/stride/padding/dilation configuration; convolution attributes also specify groups
     * @param policy explicit canonical-state and preferred compute policy; construction does not allocate state values
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model averagePool3d(String name, TensorDescriptor input, AveragePool3dAttrs attrs, PrecisionPolicy policy) {
        return builder(name, input, policy).averagePool3d(attrs).build();
    }

    /**
     * Normalizes the complete trailing domain with trainable unit-initialized scale and configured bias.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersLayerNorm0"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @param normalizedShape positive static trailing domain to normalize jointly; it must match the activation trailing extents
     * @param epsilon finite positive denominator stabilizer added to variance or mean-square before taking its square root
     * @param policy explicit canonical-state and preferred compute policy; construction does not allocate state values
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model layerNorm(String name, TensorDescriptor input, Shape normalizedShape,
                                  double epsilon, PrecisionPolicy policy) {
        return layerNorm(name, input, normalizedShape, epsilon, policy, Options.defaults(0));
    }
    /**
     * Normalizes the complete trailing domain with trainable unit-initialized scale and configured bias.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersLayerNorm1"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @param normalizedShape positive static trailing domain to normalize jointly; it must match the activation trailing extents
     * @param epsilon finite positive denominator stabilizer added to variance or mean-square before taking its square root
     * @param policy explicit canonical-state and preferred compute policy; construction does not allocate state values
     * @param options immutable geometry, mode-independent configuration and cold initialization choices for this layer family
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model layerNorm(String name, TensorDescriptor input, Shape normalizedShape,
                                  double epsilon, PrecisionPolicy policy, Options options) {
        return builder(name, input, policy, options).layerNorm(normalizedShape, epsilon).build();
    }
    /**
     * Normalizes by trailing-domain root mean square with trainable unit scale and no bias/running statistics.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersRmsNorm0"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @param normalizedShape positive static trailing domain to normalize jointly; it must match the activation trailing extents
     * @param epsilon finite positive denominator stabilizer added to variance or mean-square before taking its square root
     * @param policy explicit canonical-state and preferred compute policy; construction does not allocate state values
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model rmsNorm(String name, TensorDescriptor input, Shape normalizedShape,
                                double epsilon, PrecisionPolicy policy) {
        return builder(name, input, policy).rmsNorm(normalizedShape, epsilon).build();
    }
    /**
     * Normalizes each channel with batch statistics in training or explicit running statistics in inference.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersBatchNorm0"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @param channelAxis channel dimension, allowing negative indexing; every other axis contributes to batch statistics
     * @param momentum finite new-batch weight in [0,1] for running statistics, not the retained old-statistic fraction
     * @param epsilon finite positive denominator stabilizer added to variance or mean-square before taking its square root
     * @param policy explicit canonical-state and preferred compute policy; construction does not allocate state values
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model batchNorm(String name, TensorDescriptor input, int channelAxis,
                                  double momentum, double epsilon, PrecisionPolicy policy) {
        return batchNorm(name, input, channelAxis, momentum, epsilon, policy, Options.defaults(0));
    }
    /**
     * Normalizes each channel with batch statistics in training or explicit running statistics in inference.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callLayersBatchNorm1"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @param channelAxis channel dimension, allowing negative indexing; every other axis contributes to batch statistics
     * @param momentum finite new-batch weight in [0,1] for running statistics, not the retained old-statistic fraction
     * @param epsilon finite positive denominator stabilizer added to variance or mean-square before taking its square root
     * @param policy explicit canonical-state and preferred compute policy; construction does not allocate state values
     * @param options immutable geometry, mode-independent configuration and cold initialization choices for this layer family
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model batchNorm(String name, TensorDescriptor input, int channelAxis,
                                  double momentum, double epsilon, PrecisionPolicy policy, Options options) {
        return builder(name, input, policy, options).batchNorm(channelAxis, momentum, epsilon).build();
    }

    /**
     * Creates channel-first GroupNorm with trainable per-channel unit scale and zero bias.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="channelNormalization"}
     * @param name stable layer and state path
     * @param input floating descriptor {@code [N,C,...]} with positive static {@code C}
     * @param groups positive divisor of {@code C}
     * @param epsilon variance stabilizer whose FLOAT32 conversion must be finite and positive
     * @param policy canonical-state and forward precision policy
     * @return symbolic model without running statistics
     */
    public static Model groupNorm(String name, TensorDescriptor input, long groups, double epsilon, PrecisionPolicy policy) {
        return builder(name, input, policy).groupNorm(groups, epsilon).build();
    }

    /**
     * Creates channel-first GroupNorm with trainable per-channel unit scale and configurable bias.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="channelNormalization"}
     * @param name stable layer and state path
     * @param input floating descriptor {@code [N,C,...]} with positive static {@code C}
     * @param groups positive divisor of {@code C}
     * @param epsilon variance stabilizer whose FLOAT32 conversion must be finite and positive
     * @param policy canonical-state and forward precision policy
     * @param options bias initializer and its seed; scale always initializes to one
     * @return symbolic model without running statistics
     */
    public static Model groupNorm(String name, TensorDescriptor input, long groups, double epsilon,
                                  PrecisionPolicy policy, Options options) {
        return builder(name, input, policy, options).groupNorm(groups, epsilon).build();
    }

    /**
     * Creates channel-first InstanceNorm with trainable per-channel unit scale and zero bias.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="channelNormalization"}
     * @param name stable layer and state path
     * @param input floating descriptor {@code [N,C,...]} with positive static {@code C} and at least one spatial axis
     * @param epsilon variance stabilizer whose FLOAT32 conversion must be finite and positive
     * @param policy canonical-state and forward precision policy
     * @return symbolic model without running statistics
     */
    public static Model instanceNorm(String name, TensorDescriptor input, double epsilon, PrecisionPolicy policy) {
        return builder(name, input, policy).instanceNorm(epsilon).build();
    }

    /**
     * Creates channel-first InstanceNorm with trainable per-channel unit scale and configurable bias.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="channelNormalization"}
     * @param name stable layer and state path
     * @param input floating descriptor {@code [N,C,...]} with positive static {@code C} and at least one spatial axis
     * @param epsilon variance stabilizer whose FLOAT32 conversion must be finite and positive
     * @param policy canonical-state and forward precision policy
     * @param options bias initializer and its seed; scale always initializes to one
     * @return symbolic model without running statistics
     */
    public static Model instanceNorm(String name, TensorDescriptor input, double epsilon,
                                     PrecisionPolicy policy, Options options) {
        return builder(name, input, policy, options).instanceNorm(epsilon).build();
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
        return builder(name, input, policy, Options.defaults(seed)).dropout(probability).build();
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
        return builder(name, input, policy).then(transform).build();
    }
}
