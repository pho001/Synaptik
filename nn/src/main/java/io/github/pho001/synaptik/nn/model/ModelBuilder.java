package io.github.pho001.synaptik.nn.model;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.initialization.StateInitializer;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.initialization.Initializer;
import io.github.pho001.synaptik.nn.initialization.WeightInitializer;
import io.github.pho001.synaptik.nn.internal.ActivationStep;
import io.github.pho001.synaptik.nn.internal.AxisReduction;
import io.github.pho001.synaptik.nn.internal.ConvolutionWeights;
import io.github.pho001.synaptik.nn.internal.EmptyRepeat;
import io.github.pho001.synaptik.nn.internal.LayerState;
import io.github.pho001.synaptik.nn.internal.LegacyModelTrace;
import io.github.pho001.synaptik.nn.internal.GlobalPooling;
import io.github.pho001.synaptik.nn.internal.NamedSeed;
import io.github.pho001.synaptik.nn.internal.NormalizationState;
import io.github.pho001.synaptik.nn.internal.WindowPooling;
import io.github.pho001.synaptik.nn.layers.control.ControlFlow;
import io.github.pho001.synaptik.nn.layers.control.Merging;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentInitialState;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentOptions;
import io.github.pho001.synaptik.nn.layers.recurrent.SequenceLengths;
import io.github.pho001.synaptik.nn.layers.recurrent.internal.RecurrentWeights;
import io.github.pho001.synaptik.nn.layers.transformer.Attention;
import io.github.pho001.synaptik.nn.layers.transformer.FeedForward;
import io.github.pho001.synaptik.nn.layers.transformer.Positions;
import io.github.pho001.synaptik.nn.layers.transformer.TransformerDecoder;
import io.github.pho001.synaptik.nn.layers.transformer.TransformerEncoder;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.GraphRngState;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorExpressions;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.internal.CallbackProvenance;
import io.github.pho001.synaptik.tensor.operation.AveragePool1dAttrs;
import io.github.pho001.synaptik.tensor.operation.AveragePool2dAttrs;
import io.github.pho001.synaptik.tensor.operation.AveragePool3dAttrs;
import io.github.pho001.synaptik.tensor.operation.Conv1dAttrs;
import io.github.pho001.synaptik.tensor.operation.Conv2dAttrs;
import io.github.pho001.synaptik.tensor.operation.Conv3dAttrs;
import io.github.pho001.synaptik.tensor.operation.MaxPool1dAttrs;
import io.github.pho001.synaptik.tensor.operation.MaxPool2dAttrs;
import io.github.pho001.synaptik.tensor.operation.MaxPool3dAttrs;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.TransposedConvolution;
import io.github.pho001.synaptik.tensor.ops.CreationOps;
import io.github.pho001.synaptik.tensor.ops.TransformOps;
import io.github.pho001.synaptik.tensor.ops.TransposedConvolutionOps;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.LinkedHashSet;
import java.util.Set;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.UUID;
import java.util.function.BiConsumer;
import java.util.function.BiFunction;
import java.util.function.BinaryOperator;
import java.util.function.Function;
import java.util.function.IntFunction;
import java.util.function.UnaryOperator;

/**
 * Mutable, caller-coordinated recipe builder; each build snapshots all recipes/configuration.
 * Precision and seed are global: their last values apply even to earlier appended recipes.
 * Build declares fresh automatic state leaves but allocates no state data and creates no backend.
 * Automatic names are {@code layers/<step>/weight}, {@code .../bias}, or recurrent
 * {@code .../inputWeight}, {@code .../hiddenWeight}. Every appended step counts, including transforms.
 *
 * <p>Weights use seeded Glorot uniform, biases zero, when {@link Model#initialState()} is requested.
 * A supplied Tensor is only a symbolic state declaration. Its identity is shared canonically across
 * recipes; supply its bytes explicitly with {@link Model#initialState(Map)} or
 * {@link #initialState(StateSnapshot)}. There is no inferred/fabricated Tensor data.</p>
 *
 * <p>See the initialized, shape-annotated consumer fragment:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="modelLifecycle"}
 */
public final class ModelBuilder {
    private static final long STEP_SEED = 0x9E3779B97F4A7C15L;
    private final List<Recipe> recipes = new ArrayList<>();
    private TensorDescriptor input;
    private final Map<String, TensorDescriptor> auxiliaryInputs = new LinkedHashMap<>();
    private PrecisionPolicy precision;
    private long seed;
    private StateSnapshot suppliedInitialState;
    private WeightInitializer weights = Initializers.glorotUniform();
    private Initializer biases = Initializers.zeros();
    private final Map<String, WeightInitializer> layerWeights = new LinkedHashMap<>();
    private final Map<String, Initializer> layerBiases = new LinkedHashMap<>();
    private final Set<String> recipeNames = new HashSet<>();
    private String pendingName;
    private boolean exactInput;
    private BranchBuilder openFork;

    ModelBuilder() {}

    private ModelBuilder(TensorDescriptor activation, PrecisionPolicy policy, InitializationOptions options) {
        inputExact(activation);
        precision = policy;
        seed = options.seed();
        weights = options.weights();
        biases = options.biases();
    }

    /**
     * Declares data dtype, independently of parameter precision; INT32/INT64 default to F32 parameters.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderInput0"}
     * @param type logical runtime input dtype, separate from the model parameter dtype
     * @param shape ordered logical input extents, each positive; axis order is preserved
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder input(DataType type, long... shape) {
        if (input != null) throw new IllegalStateException("input is already declared");
        return input(new TensorDescriptor(type, Shape.of(shape)));
    }

    /**
     * Declares a logical input shape; each recipe still enforces its own static geometry needs.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderInput1"}
     * @param descriptor logical dtype and shape of the runtime input; static geometry is required where the recipe needs it
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder input(TensorDescriptor descriptor) {
        if (input != null) throw new IllegalStateException("input is already declared");
        Objects.requireNonNull(descriptor, "descriptor");
        switch (descriptor.dataType()) {
            case BOOL, FLOAT8_E4M3, FLOAT8_E5M2 ->
                    throw new IllegalArgumentException("Model input must be F32/F64/F16/BF16 or INT32/INT64");
            default -> {}
        }
        Shape shape = descriptor.shape();
        if (shape.rank() == 0) throw new IllegalArgumentException("input rank must be at least one");
        for (int axis = 0; axis < shape.rank(); axis++) {
            if (shape.dimension(axis) instanceof StaticDimension dimension) {
                positive(dimension.size(), "input extent");
            }
        }
        if (shape.isFullyStatic()) shape.elementCount();
        input = descriptor;
        return this;
    }

    /**
     * Passes the primary input directly to the first step, preserving its full descriptor.
     * Each operation applies its own shape, dtype and autocast rules. The default model policy
     * matches F64, F32, F16 and BF16 inputs and is FLOAT32 for all other input types.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="activationRelu"}
     * @param descriptor exact runtime descriptor, including scalar, empty or symbolic shapes
     * @return this builder
     */
    public ModelBuilder inputExact(TensorDescriptor descriptor) {
        if (input != null) throw new IllegalStateException("input is already declared");
        input = Objects.requireNonNull(descriptor, "descriptor");
        exactInput = true;
        return this;
    }

    /**
     * Adds an exact named runtime boundary after the primary input and optional scan lengths.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderInput2"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param descriptor logical dtype and shape of the runtime input; static geometry is required where the recipe needs it
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder input(String name, TensorDescriptor descriptor) {
        StateEntry.validateName(Objects.requireNonNull(name, "name"));
        Objects.requireNonNull(descriptor, "descriptor");
        if (auxiliaryInputs.putIfAbsent(name, descriptor) != null)
            throw new IllegalArgumentException("Duplicate runtime input name: " + name);
        return this;
    }

    /**
     * Selects the canonical-state and forward autocast policy; the final builder setting applies globally.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderPrecision0"}
     * @param precision canonical-state and forward autocast policy, independent of the exact runtime input dtype
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder precision(PrecisionPolicy precision) {
        this.precision = Objects.requireNonNull(precision, "precision");
        return this;
    }

    /**
     * Selects the root initialization seed used when cold state values are requested.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderSeed0"}
     * @param seed explicit deterministic initialization input; no mutable global random stream is consumed
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder seed(long seed) { this.seed = seed; return this; }

    /**
     * Sets the stable name of the next step; unnamed steps retain legacy layers/index paths.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderNamed0"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder named(String name) {
        requireClosedFork();
        StateEntry.validateName(Objects.requireNonNull(name, "name"));
        if (pendingName != null) throw new IllegalStateException("A step name is already pending");
        pendingName = name;
        return this;
    }

    /**
     * Global defaults apply at build time, independently of setter order.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderWeights0"}
     * @param initializer cold initialization recipe; values are produced only through an explicit initialization call
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder weights(WeightInitializer initializer) {
        weights = Objects.requireNonNull(initializer, "initializer");
        return this;
    }

    /**
     * Selects a cold bias-initialization recipe, globally or for one named built-in step.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderBiases0"}
     * @param initializer cold initialization recipe; values are produced only through an explicit initialization call
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder biases(Initializer initializer) {
        biases = Objects.requireNonNull(initializer, "initializer");
        return this;
    }

    /**
     * Selects a fan-aware cold weight-initialization policy, globally or for one named built-in step.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderWeights1"}
     * @param layerName exact stable name of the built-in parameterized step whose initialization is overridden
     * @param initializer cold initialization recipe; values are produced only through an explicit initialization call
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder weights(String layerName, WeightInitializer initializer) {
        StateEntry.validateName(Objects.requireNonNull(layerName, "layerName"));
        layerWeights.put(layerName, Objects.requireNonNull(initializer, "initializer"));
        return this;
    }

    /**
     * Selects a cold bias-initialization recipe, globally or for one named built-in step.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderBiases1"}
     * @param layerName exact stable name of the built-in parameterized step whose initialization is overridden
     * @param initializer cold initialization recipe; values are produced only through an explicit initialization call
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder biases(String layerName, Initializer initializer) {
        StateEntry.validateName(Objects.requireNonNull(layerName, "layerName"));
        layerBiases.put(layerName, Objects.requireNonNull(initializer, "initializer"));
        return this;
    }

    /**
     * Supplies detached initial values for all or a subset of the eventual canonical schema.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderInitialState0"}
     * @param values explicit detached initial values or ordered host table elements; no data is inferred from symbolic input leaves
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder initialState(StateSnapshot values) {
        this.suppliedInitialState = Objects.requireNonNull(values, "values");
        return this;
    }

    /**
     * Declares a canonical [vocabularySize, embeddingSize] table for INT32/INT64 input indices.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderEmbedding0"}
     * @param vocabularySize positive table row count; rows must already match tokenizer IDs including special tokens
     * @param embeddingSize positive number of floating features stored per vocabulary row
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder embedding(long vocabularySize, long embeddingSize) {
        positive(vocabularySize, "vocabularySize");
        positive(embeddingSize, "embeddingSize");
        return append((context, value, index) -> {
            context.attributes.put("vocabularySize", Long.toString(vocabularySize));
            context.attributes.put("embeddingSize", Long.toString(embeddingSize));
            var options = context.options(index, false);
            Tensor weight = context.parameter(context.name(index) + "/weight", Shape.of(vocabularySize, embeddingSize),
                    Objects.requireNonNull(options.weights().forFans(embeddingSize, vocabularySize), "weight initializer"),
                    options.seed());
            var attributes = new LinkedHashMap<>(context.attributes);
            attributes.putAll(AuthoredLinear.recipes(options, false));
            return bindParameters(context, weight, null, attributes, true, true, (ids, table, ignored) -> table.embedding(ids));
        }, "Embedding");
    }

    /**
     * Borrows only a symbolic table declaration; detached initial bytes must be supplied separately.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderEmbedding1"}
     * @param weight floating symbolic parameter input leaf, not initialized storage; affine layout is [out,in] and embedding layout [vocabulary,width]
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder embedding(Tensor weight) {
        validateLeaf(weight, 2, "weight");
        return append((context, value, index) -> {
            context.attributes.put("vocabularySize", Long.toString(extent(weight, 0)));
            context.attributes.put("embeddingSize", Long.toString(extent(weight, 1)));
            context.supplied(context.name(index) + "/weight", weight);
            return bindParameters(context, weight, null, context.attributes, false, true, (ids, table, ignored) -> table.embedding(ids));
        }, "Embedding");
    }

    /**
     * Appends or creates a feature-last affine map with weight [out,in] and output input @ weight.T plus optional bias.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderLinear0"}
     * @param outFeatures positive output feature width; weight rows and optional bias use this extent
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder linear(long outFeatures) { return linear(outFeatures, true); }

    /**
     * Appends or creates a feature-last affine map with weight [out,in] and output input @ weight.T plus optional bias.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderLinear1"}
     * @param outFeatures positive output feature width; weight rows and optional bias use this extent
     * @param bias whether to declare and add trainable affine biases; false omits their state entries
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder linear(long outFeatures, boolean bias) {
        positive(outFeatures, "outFeatures");
        return append((context, value, index) -> {
            context.attributes.put("outFeatures", Long.toString(outFeatures));
            context.attributes.put("bias", Boolean.toString(bias));
            int rank = value.descriptor().shape().rank();
            if (rank < 1) throw new IllegalArgumentException("linear requires rank at least one");
            long inFeatures = extent(value, rank - 1);
            String name = context.name(index);
            var options = context.options(index, bias);
            Tensor weight = context.parameter(name + "/weight", Shape.of(outFeatures, inFeatures),
                    Objects.requireNonNull(options.weights().forFans(inFeatures, outFeatures), "weight initializer"),
                    index, 0);
            Tensor offset = bias ? context.parameter(name + "/bias", Shape.of(outFeatures), options.biases(), index, 2) : null;
            return bindParameters(context, weight, offset, AuthoredLinear.recipes(options, bias), true, false, ModelBuilder::affine);
        }, "Linear");
    }

    /**
     * Declares caller state [outFeatures,inFeatures]; no Tensor values are stored or copied.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderLinear2"}
     * @param weight floating symbolic parameter input leaf, not initialized storage; affine layout is [out,in] and embedding layout [vocabulary,width]
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder linear(Tensor weight) { return suppliedLinear(weight, null); }

    /**
     * Declares caller state; both leaves require explicit initial values, not a fake initializer.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderLinear3"}
     * @param weight floating symbolic parameter input leaf, not initialized storage; affine layout is [out,in] and embedding layout [vocabulary,width]
     * @param bias symbolic rank-one floating bias leaf [outFeatures], with the weight dtype; detached values must be supplied separately
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder linear(Tensor weight, Tensor bias) {
        return suppliedLinear(weight, Objects.requireNonNull(bias, "bias"));
    }

    private ModelBuilder suppliedLinear(Tensor weight, Tensor bias) {
        validateLeaf(weight, 2, "weight");
        if (bias != null) {
            validateLeaf(bias, 1, "bias");
            if (extent(weight, 0) != extent(bias, 0)
                    || weight.descriptor().dataType() != bias.descriptor().dataType()) {
                throw new IllegalArgumentException("Supplied linear bias must match weight output/type");
            }
        }
        return append((context, value, index) -> {
            context.attributes.put("outFeatures", Long.toString(extent(weight, 0)));
            context.attributes.put("bias", Boolean.toString(bias != null));
            context.supplied(context.name(index) + "/weight", weight);
            if (bias != null) context.supplied(context.name(index) + "/bias", bias);
            return bindParameters(context, weight, bias, Map.of(), false, false, ModelBuilder::affine);
        }, "Linear");
    }

    /**
     * Appends elementwise max(input,0), preserving shape and adding no state.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderRelu0"}
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder relu() { return activation(ActivationStep.RELU, null); }
    /**
     * Appends elementwise hyperbolic tangent, preserving shape and adding no state.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderTanh0"}
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder tanh() { return activation(ActivationStep.TANH, null); }
    /**
     * Appends elementwise logistic sigmoid, preserving shape and adding no state.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderSigmoid0"}
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder sigmoid() { return activation(ActivationStep.SIGMOID, null); }

    /**
     * Preserves the activation exactly, including dtype, without declaring state.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentIdentity"}
     * @return this caller-coordinated builder
     */
    public ModelBuilder identity() {
        return transform("identity", UnaryOperator.identity(), Map.of("input/0", "previous"));
    }

    /**
     * Applies exact erf-based Gaussian error linear activation elementwise.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentGelu"}
     * @return this caller-coordinated builder
     */
    public ModelBuilder gelu() {
        return activation(ActivationStep.GELU, null);
    }

    /**
     * Applies the tanh approximation of GELU, differentiating that approximation.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentGeluTanhApproximation"}
     * @return this caller-coordinated builder
     */
    public ModelBuilder geluTanhApproximation() {
        return activation(ActivationStep.GELU_TANH, null);
    }

    /**
     * Applies x times sigmoid(x) elementwise.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentSilu"}
     * @return this caller-coordinated builder
     */
    public ModelBuilder silu() {
        return activation(ActivationStep.SILU, null);
    }

    /**
     * Applies numerically stable log(1 + exp(x)) elementwise.
     * Preserves the floating input dtype. The first and second derivatives at zero are one half and one quarter.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentSoftplus"}
     * @return this caller-coordinated builder
     */
    public ModelBuilder softplus() {
        return activation(ActivationStep.SOFTPLUS, null);
    }

    /**
     * Applies negativeSlope times x for strictly negative values and returns x otherwise.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentLeakyRelu"}
     * @param negativeSlope finite coefficient rounded to the activation's floating format
     * @return this caller-coordinated builder
     */
    public ModelBuilder leakyRelu(double negativeSlope) {
        return activation(ActivationStep.LEAKY_RELU, Double.toString(negativeSlope));
    }

    /**
     * Applies alpha times expm1(x) for strictly negative values and returns x otherwise.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentElu"}
     * @param alpha finite coefficient rounded to the activation's floating format
     * @return this caller-coordinated builder
     */
    public ModelBuilder elu(double alpha) {
        return activation(ActivationStep.ELU, Double.toString(alpha));
    }

    /**
     * Normalizes floating activations into probabilities along one axis.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentSoftmax"}
     * @param axis normalization axis; negative values count from the end
     * @return this caller-coordinated builder
     */
    public ModelBuilder softmax(int axis) {
        return activation(ActivationStep.SOFTMAX, Integer.toString(axis));
    }

    /**
     * Computes stable log probabilities directly, not log of a rounded softmax.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentLogSoftmax"}
     * @param axis normalization axis; negative values count from the end
     * @return this caller-coordinated builder
     */
    public ModelBuilder logSoftmax(int axis) {
        return activation(ActivationStep.LOG_SOFTMAX, Integer.toString(axis));
    }

    /**
     * Changes logical shape without prescribing physical device storage.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentReshape"}
     * @param shape complete target logical shape, including any batch axes; element counts must agree
     * @return this caller-coordinated builder
     */
    public ModelBuilder reshape(Shape shape) {
        Objects.requireNonNull(shape, "shape");
        return authoredTransform("reshape", input -> input.reshape(shape), Map.of(), true);
    }

    /**
     * Changes logical shape using explicit static target extents.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentReshapeExtents"}
     * @param dimensions complete nonnegative target extents, including any batch axes
     * @return this caller-coordinated builder
     */
    public ModelBuilder reshape(long... dimensions) {
        return reshape(Shape.of(Objects.requireNonNull(dimensions, "dimensions")));
    }

    /**
     * Combines an inclusive range of logical axes, preserving all other dimensions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentFlatten"}
     * @param startAxis first flattened axis, inclusive; negative values count from the end
     * @param endAxis last flattened axis, inclusive; must not precede startAxis
     * @return this caller-coordinated builder
     */
    public ModelBuilder flatten(int startAxis, int endAxis) {
        return authoredTransform("Flatten", input -> TransformOps.flattenRange(input, startAxis, endAxis),
                flattenAxes(startAxis, endAxis), true);
    }

    /**
     * Reorders logical axes; this is not a physical contiguity promise.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentPermute"}
     * @param axes complete duplicate-free permutation of input axes, copied immediately
     * @return this caller-coordinated builder
     */
    public ModelBuilder permute(int... axes) {
        var order = Objects.requireNonNull(axes, "axes").clone();
        return authoredTransform("permute", input -> input.permute(order), Map.of("axes", Arrays.toString(order)), true);
    }

    /**
     * Removes one statically singleton axis.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentSqueeze"}
     * @param axis statically singleton axis to remove; negative values count from the end
     * @return this caller-coordinated builder
     */
    public ModelBuilder squeeze(int axis) {
        return authoredTransform("squeeze", input -> input.squeeze(axis), Map.of("axis", Integer.toString(axis)), true);
    }

    /**
     * Inserts one singleton axis without changing logical values.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentExpandDims"}
     * @param axis new singleton axis position in the output rank, with negative indexing allowed
     * @return this caller-coordinated builder
     */
    public ModelBuilder expandDims(int axis) {
        return authoredTransform("expandDims", input -> input.expandDims(axis), Map.of("axis", Integer.toString(axis)), true);
    }

    /**
     * Broadcasts activations to a target logical shape; gradients sum repeated contributions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentExpand"}
     * @param shape exact target shape; only singleton or leading axes may broadcast
     * @return this caller-coordinated builder
     */
    public ModelBuilder expand(Shape shape) {
        Objects.requireNonNull(shape, "shape");
        return authoredTransform("expand", input -> input.expand(shape), Map.of(), true);
    }

    /**
     * Repeats the activation along each axis.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentTile"}
     * @param repeats one nonnegative repeat count per input axis, copied immediately
     * @return this caller-coordinated builder
     */
    public ModelBuilder tile(long... repeats) {
        var counts = Objects.requireNonNull(repeats, "repeats").clone();
        return authoredTransform("tile", input -> input.tile(counts), Map.of("repeats", Arrays.toString(counts)), true);
    }

    /**
     * Selects an end-exclusive strided slice along one axis.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentSliceAxis"}
     * @param axis axis to slice, with negative indexing allowed
     * @param start inclusive slice start under frontend index normalization
     * @param end exclusive slice end under frontend index normalization
     * @param step nonzero strided traversal increment
     * @return this caller-coordinated builder
     */
    public ModelBuilder sliceAxis(int axis, long start, long end, long step) {
        return authoredTransform("sliceAxis", input -> input.sliceAxis(axis, start, end, step),
                Map.of("axis", Integer.toString(axis), "start", Long.toString(start),
                        "end", Long.toString(end), "step", Long.toString(step)), true);
    }

    /**
     * Adds explicit constant padding around every axis.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentPad"}
     * @param before nonnegative padding before each axis, copied immediately
     * @param after nonnegative padding after each axis, copied immediately
     * @param value exact typed padding scalar; its dtype must match the activation
     * @return this caller-coordinated builder
     */
    public ModelBuilder pad(long[] before, long[] after, ScalarValue value) {
        var low = Objects.requireNonNull(before, "before").clone();
        var high = Objects.requireNonNull(after, "after").clone();
        Objects.requireNonNull(value, "value");
        return authoredTransform("pad", input -> input.pad(low, high, value),
                Map.of("before", Arrays.toString(low), "after", Arrays.toString(high), "value", value.toString()), true);
    }

    /**
     * Converts this activation only; it does not change parameter precision or global policy.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentCast"}
     * @param targetType explicit output dtype; conversion and gradient rules are those of Tensor.cast
     * @return this caller-coordinated builder
     */
    public ModelBuilder cast(DataType targetType) {
        Objects.requireNonNull(targetType, "targetType");
        var attributes = Map.of("targetType", targetType.name(), "input/0", "previous");
        return append((context, value, index) -> {
            context.attributes.putAll(attributes);
            context.authoredStep = (author, input, layer, prototype) -> {
                var output = input.cast(targetType);
                return new ModelAuthoring.Applied(output,
                        new ModelAuthoring.Use(layer, UUID.randomUUID(), output, List.of(), List.of(), attributes));
            };
            return unary(input -> input.cast(targetType));
        }, "cast");
    }

    /**
     * Sums values over explicit axes.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentSum"}
     * @param axes reduction axes, copied immediately; negative axes follow frontend normalization
     * @param keepDimensions whether reduced axes remain as singleton dimensions
     * @return this caller-coordinated builder
     */
    public ModelBuilder sum(int[] axes, boolean keepDimensions) {
        return reduction(AxisReduction.SUM.bind(axes, keepDimensions));
    }

    /**
     * Sums values over explicit axes.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentSumAxis"}
     * @param axis single reduction axis; negative values count from the end
     * @param keepDimensions whether the reduced axis remains a singleton dimension
     * @return this caller-coordinated builder
     */
    public ModelBuilder sum(int axis, boolean keepDimensions) {
        return sum(new int[]{axis}, keepDimensions);
    }

    /**
     * Averages floating values over explicit axes.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentMean"}
     * @param axes reduction axes, copied immediately; negative axes follow frontend normalization
     * @param keepDimensions whether reduced axes remain as singleton dimensions
     * @return this caller-coordinated builder
     */
    public ModelBuilder mean(int[] axes, boolean keepDimensions) {
        return reduction(AxisReduction.MEAN.bind(axes, keepDimensions));
    }

    /**
     * Averages floating values over explicit axes.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentMeanAxis"}
     * @param axis single reduction axis; negative values count from the end
     * @param keepDimensions whether the reduced axis remains a singleton dimension
     * @return this caller-coordinated builder
     */
    public ModelBuilder mean(int axis, boolean keepDimensions) {
        return mean(new int[]{axis}, keepDimensions);
    }

    /**
     * Reduces minima; floating tied extrema share gradient contributions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentMin"}
     * @param axes reduction axes, copied immediately; negative axes follow frontend normalization
     * @param keepDimensions whether reduced axes remain as singleton dimensions
     * @return this caller-coordinated builder
     */
    public ModelBuilder min(int[] axes, boolean keepDimensions) {
        return reduction(AxisReduction.MIN.bind(axes, keepDimensions));
    }

    /**
     * Reduces minima; floating tied extrema share gradient contributions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentMinAxis"}
     * @param axis single reduction axis; negative values count from the end
     * @param keepDimensions whether the reduced axis remains a singleton dimension
     * @return this caller-coordinated builder
     */
    public ModelBuilder min(int axis, boolean keepDimensions) {
        return min(new int[]{axis}, keepDimensions);
    }

    /**
     * Reduces maxima; floating tied extrema share gradient contributions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentMax"}
     * @param axes reduction axes, copied immediately; negative axes follow frontend normalization
     * @param keepDimensions whether reduced axes remain as singleton dimensions
     * @return this caller-coordinated builder
     */
    public ModelBuilder max(int[] axes, boolean keepDimensions) {
        return reduction(AxisReduction.MAX.bind(axes, keepDimensions));
    }

    /**
     * Reduces maxima; floating tied extrema share gradient contributions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentMaxAxis"}
     * @param axis single reduction axis; negative values count from the end
     * @param keepDimensions whether the reduced axis remains a singleton dimension
     * @return this caller-coordinated builder
     */
    public ModelBuilder max(int axis, boolean keepDimensions) {
        return max(new int[]{axis}, keepDimensions);
    }

    /**
     * Multiplies values over explicit axes.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentProd"}
     * @param axes reduction axes, copied immediately; negative axes follow frontend normalization
     * @param keepDimensions whether reduced axes remain as singleton dimensions
     * @return this caller-coordinated builder
     */
    public ModelBuilder prod(int[] axes, boolean keepDimensions) {
        return reduction(AxisReduction.PROD.bind(axes, keepDimensions));
    }

    /**
     * Multiplies values over explicit axes.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentProdAxis"}
     * @param axis single reduction axis; negative values count from the end
     * @param keepDimensions whether the reduced axis remains a singleton dimension
     * @return this caller-coordinated builder
     */
    public ModelBuilder prod(int axis, boolean keepDimensions) {
        return prod(new int[]{axis}, keepDimensions);
    }

    /**
     * Computes a stable log of summed exponentials over explicit axes.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentLogSumExp"}
     * @param axes reduction axes, copied immediately; negative axes follow frontend normalization
     * @param keepDimensions whether reduced axes remain as singleton dimensions
     * @return this caller-coordinated builder
     */
    public ModelBuilder logSumExp(int[] axes, boolean keepDimensions) {
        return reduction(AxisReduction.LOG_SUM_EXP.bind(axes, keepDimensions));
    }

    /**
     * Computes a stable log of summed exponentials over explicit axes.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentLogSumExpAxis"}
     * @param axis single reduction axis; negative values count from the end
     * @param keepDimensions whether the reduced axis remains a singleton dimension
     * @return this caller-coordinated builder
     */
    public ModelBuilder logSumExp(int axis, boolean keepDimensions) {
        return logSumExp(new int[]{axis}, keepDimensions);
    }

    /**
     * Computes population variance over explicit axes, with correction zero.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentVariance"}
     * @param axes reduction axes, copied immediately; negative axes follow frontend normalization
     * @param keepDimensions whether reduced axes remain as singleton dimensions
     * @return this caller-coordinated builder
     */
    public ModelBuilder variance(int[] axes, boolean keepDimensions) {
        return reduction(AxisReduction.VARIANCE.bind(axes, keepDimensions));
    }

    /**
     * Computes population variance over explicit axes, with correction zero.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentVarianceAxis"}
     * @param axis single reduction axis; negative values count from the end
     * @param keepDimensions whether the reduced axis remains a singleton dimension
     * @return this caller-coordinated builder
     */
    public ModelBuilder variance(int axis, boolean keepDimensions) {
        return variance(new int[]{axis}, keepDimensions);
    }

    /**
     * Computes population standard deviation over explicit axes, with correction zero.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentStandardDeviation"}
     * @param axes reduction axes, copied immediately; negative axes follow frontend normalization
     * @param keepDimensions whether reduced axes remain as singleton dimensions
     * @return this caller-coordinated builder
     */
    public ModelBuilder standardDeviation(int[] axes, boolean keepDimensions) {
        return reduction(AxisReduction.STANDARD_DEVIATION.bind(axes, keepDimensions));
    }

    /**
     * Computes population standard deviation over explicit axes, with correction zero.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentStandardDeviationAxis"}
     * @param axis single reduction axis; negative values count from the end
     * @param keepDimensions whether the reduced axis remains a singleton dimension
     * @return this caller-coordinated builder
     */
    public ModelBuilder standardDeviation(int axis, boolean keepDimensions) {
        return standardDeviation(new int[]{axis}, keepDimensions);
    }

    /**
     * Sums floating absolute values over explicit axes.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentL1Norm"}
     * @param axes reduction axes, copied immediately; negative axes follow frontend normalization
     * @param keepDimensions whether reduced axes remain as singleton dimensions
     * @return this caller-coordinated builder
     */
    public ModelBuilder l1Norm(int[] axes, boolean keepDimensions) {
        return reduction(AxisReduction.L1_NORM.bind(axes, keepDimensions));
    }

    /**
     * Sums floating absolute values over explicit axes.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentL1NormAxis"}
     * @param axis single reduction axis; negative values count from the end
     * @param keepDimensions whether the reduced axis remains a singleton dimension
     * @return this caller-coordinated builder
     */
    public ModelBuilder l1Norm(int axis, boolean keepDimensions) {
        return l1Norm(new int[]{axis}, keepDimensions);
    }

    /**
     * Computes square root of summed squares over explicit axes.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentL2Norm"}
     * @param axes reduction axes, copied immediately; negative axes follow frontend normalization
     * @param keepDimensions whether reduced axes remain as singleton dimensions
     * @return this caller-coordinated builder
     */
    public ModelBuilder l2Norm(int[] axes, boolean keepDimensions) {
        return reduction(AxisReduction.L2_NORM.bind(axes, keepDimensions));
    }

    /**
     * Computes square root of summed squares over explicit axes.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentL2NormAxis"}
     * @param axis single reduction axis; negative values count from the end
     * @param keepDimensions whether the reduced axis remains a singleton dimension
     * @return this caller-coordinated builder
     */
    public ModelBuilder l2Norm(int axis, boolean keepDimensions) {
        return l2Norm(new int[]{axis}, keepDimensions);
    }

    /**
     * Averages all channel-first spatial axes, retaining batch and channel.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentGlobalAveragePool1d"}
     * @return this caller-coordinated builder
     */
    public ModelBuilder globalAveragePool1d() {
        return globalPooling(GlobalPooling.AVG_1D);
    }

    /**
     * Takes maxima over all channel-first spatial axes, retaining batch and channel.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentGlobalMaxPool1d"}
     * @return this caller-coordinated builder
     */
    public ModelBuilder globalMaxPool1d() {
        return globalPooling(GlobalPooling.MAX_1D);
    }

    /**
     * Averages all channel-first spatial axes, retaining batch and channel.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentGlobalAveragePool2d"}
     * @return this caller-coordinated builder
     */
    public ModelBuilder globalAveragePool2d() {
        return globalPooling(GlobalPooling.AVG_2D);
    }

    /**
     * Takes maxima over all channel-first spatial axes, retaining batch and channel.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentGlobalMaxPool2d"}
     * @return this caller-coordinated builder
     */
    public ModelBuilder globalMaxPool2d() {
        return globalPooling(GlobalPooling.MAX_2D);
    }

    /**
     * Averages all channel-first spatial axes, retaining batch and channel.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentGlobalAveragePool3d"}
     * @return this caller-coordinated builder
     */
    public ModelBuilder globalAveragePool3d() {
        return globalPooling(GlobalPooling.AVG_3D);
    }

    /**
     * Takes maxima over all channel-first spatial axes, retaining batch and channel.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentGlobalMaxPool3d"}
     * @return this caller-coordinated builder
     */
    public ModelBuilder globalMaxPool3d() {
        return globalPooling(GlobalPooling.MAX_3D);
    }

    /**
     * Selects one coordinate and removes its axis.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentSelect"}
     * @param axis axis whose selected coordinate is removed
     * @param index coordinate along that axis; negative normalization follows frontend rules
     * @return this caller-coordinated builder
     */
    public ModelBuilder select(int axis, long index) {
        return authoredTransform("select", input -> input.select(axis, index),
                Map.of("axis", Integer.toString(axis), "index", Long.toString(index)), true);
    }

    /**
     * Indexes activation data using an explicit named integral runtime input.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentGather"}
     * @param indicesInput name of a declared integral runtime auxiliary input
     * @param axis data axis to index, with negative indexing allowed
     * @return this caller-coordinated builder
     */
    public ModelBuilder gather(String indicesInput, int axis) {
        return gather(indicesInput, "gather", Map.of("axis", Integer.toString(axis)),
                (data, indices) -> data.gather(indices, axis));
    }

    /**
     * Indexes activation data using an explicit named integral runtime input.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentGatherElements"}
     * @param indicesInput name of a declared integral runtime auxiliary input
     * @param axis data axis to index, with negative indexing allowed
     * @return this caller-coordinated builder
     */
    public ModelBuilder gatherElements(String indicesInput, int axis) {
        return gather(indicesInput, "gatherElements", Map.of("axis", Integer.toString(axis)),
                (data, indices) -> data.gatherElements(indices, axis));
    }

    /**
     * Indexes coordinate tuples using an explicit named integral runtime input.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentGatherNd"}
     * @param indicesInput name of a declared integral runtime coordinate-tuple input
     * @param batchDimensions number of common leading batch dimensions in data and indices
     * @return this caller-coordinated builder
     */
    public ModelBuilder gatherNd(String indicesInput, int batchDimensions) {
        return gather(indicesInput, "gatherNd", Map.of("batchDimensions", Integer.toString(batchDimensions)),
                (data, indices) -> data.gatherNd(indices, batchDimensions));
    }

    private ModelBuilder gather(String indicesInput, String kind, Map<String, String> attributes,
                                BinaryOperator<Tensor> operation) {
        StateEntry.validateName(Objects.requireNonNull(indicesInput, "input name"));
        return append((context, value, index) -> {
            int port = context.namedInput(indicesInput);
            context.attributes.putAll(attributes);
            context.attributes.put("input/0", "previous");
            context.attributes.put("input/1", indicesInput);
            context.authoredStep = (author, previous, layer, prototypeOutput) -> {
                // Inference may have passed through the very same tensor as the named indices.
                // Keep the activation and named port separate even when those prototypes alias.
                Tensor output = operation.apply(previous, context.runtimeInputs.get(port));
                return new ModelAuthoring.Applied(output,
                        new ModelAuthoring.Use(layer, UUID.randomUUID(), output, List.of(), List.of(), attributes));
            };
            return (previous, lengths, inputs, mode, updates) ->
                    new Result(operation.apply(previous.value(), inputs.get(port)), null);
        }, kind);
    }

    /**
     * Appends a Boolean indicator axis to integral class IDs.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentOneHot"}
     * @param depth positive class-axis size appended to the integral activation shape
     * @return this caller-coordinated builder
     */
    public ModelBuilder oneHot(long depth) {
        return authoredTransform("oneHot", input -> input.oneHot(depth), Map.of("depth", Long.toString(depth)), true);
    }

    /**
     * Returns nondifferentiable INT64 extremum indices.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentArgMax"}
     * @param axis numeric axis along which to choose the first tied extremum
     * @param keepDimensions whether the selected axis remains as a singleton dimension
     * @return this caller-coordinated builder
     */
    public ModelBuilder argMax(int axis, boolean keepDimensions) {
        return authoredTransform("argMax", input -> input.argMax(axis, keepDimensions),
                extremumOptions(axis, keepDimensions), true);
    }

    /**
     * Returns nondifferentiable INT64 extremum indices.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentArgMin"}
     * @param axis numeric axis along which to choose the first tied extremum
     * @param keepDimensions whether the selected axis remains as a singleton dimension
     * @return this caller-coordinated builder
     */
    public ModelBuilder argMin(int axis, boolean keepDimensions) {
        return authoredTransform("argMin", input -> input.argMin(axis, keepDimensions),
                extremumOptions(axis, keepDimensions), true);
    }

    /**
     * Selects the values port of a largest, sorted TopK; gradients follow selected values.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentTopKValues"}
     * @param k number of largest elements selected along the axis
     * @param axis axis along which elements are ranked
     * @return this caller-coordinated builder
     */
    public ModelBuilder topKValues(long k, int axis) {
        return topKProjection(k, axis, false);
    }

    /**
     * Selects the nondifferentiable INT64 index port of a largest, sorted TopK.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentTopKIndices"}
     * @param k number of largest elements selected along the axis
     * @param axis axis along which elements are ranked
     * @return this caller-coordinated builder
     */
    public ModelBuilder topKIndices(long k, int axis) {
        return topKProjection(k, axis, true);
    }

    /**
     * Returns typed zeros matching the activation descriptor, not its values.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentZerosLike"}
     * @return this caller-coordinated builder
     */
    public ModelBuilder zerosLike() {
        return authoredTransform("zerosLike", CreationOps::zerosLike, Map.of(), true);
    }

    /**
     * Returns typed ones matching the activation descriptor, not its values.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentOnesLike"}
     * @return this caller-coordinated builder
     */
    public ModelBuilder onesLike() {
        return authoredTransform("onesLike", CreationOps::onesLike, Map.of(), true);
    }

    /**
     * Replaces the activation with an explicitly shaped constant fill.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentFull"}
     * @param shape complete constant output shape, independent of activation values
     * @param value typed constant fill whose dtype becomes the output dtype
     * @return this caller-coordinated builder
     */
    public ModelBuilder full(Shape shape, ScalarValue value) {
        Objects.requireNonNull(shape, "shape");
        Objects.requireNonNull(value, "value");
        return authoredTransform("full", ignored -> Tensor.full(shape, value),
                Map.of("value", value.toString(), "valueType", value.dataType().name()), false);
    }

    /**
     * Replaces the activation with an integer coordinate grid.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentIota"}
     * @param shape complete constant output shape
     * @param axis axis along which zero-based integer coordinates vary
     * @param type coordinate dtype, INT32 or INT64
     * @return this caller-coordinated builder
     */
    public ModelBuilder iota(Shape shape, int axis, DataType type) {
        Objects.requireNonNull(shape, "shape");
        Objects.requireNonNull(type, "type");
        return authoredTransform("iota", ignored -> Tensor.iota(shape, axis, type),
                Map.of("axis", Integer.toString(axis), "type", type.name()), false);
    }



    /**
     * Declares an independent checkpointable RNG stream, consumed only by training forwards.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderDropout0"}
     * @param probability finite element drop probability in [0,1); training rescales kept values, inference is identity
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder dropout(double probability) {
        if (!Double.isFinite(probability) || probability < 0 || probability >= 1) {
            throw new IllegalArgumentException("dropout probability must be finite and in [0, 1)");
        }
        return append((context, value, index) -> {
            context.attributes.put("probability", Double.toString(probability));
            String rngName = context.name(index) + "/rng";
            long rngSeed = context.stepSeed(index);
            Tensor rng = context.state(rngName, StateRole.RNG, DataType.INT64, Shape.of(2), Initializers.rng(), rngSeed);
            GraphRngState stream = GraphRngState.fromTensor(rng);
            context.authoredStep = (author, previous, layer, prototypeOutput) ->
                    author.dropout(previous, layer, rngName, probability, rngSeed);
            return (previous, lengths, inputs, mode, updates) -> {
                if (mode == ForwardMode.INFERENCE) return new Result(previous.value(), null);
                var result = previous.value().dropout(probability, stream);
                updates.put(rngName, result.nextState().tensor());
                return new Result(result.output(), null);
            };
        }, "Dropout");
    }

    /**
     * Normalizes each channel with batch statistics in training or explicit running statistics in inference.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderBatchNorm0"}
     * @param channelAxis channel dimension, allowing negative indexing; every other axis contributes to batch statistics
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder batchNorm(int channelAxis) { return batchNorm(channelAxis, .1, 1e-5); }

    /**
     * Momentum is the new-batch weight; running variance uses the unbiased sample estimate.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderBatchNorm1"}
     * @param channelAxis channel dimension, allowing negative indexing; every other axis contributes to batch statistics
     * @param momentum finite new-batch weight in [0,1] for running statistics, not the retained old-statistic fraction
     * @param epsilon finite positive denominator stabilizer added to variance or mean-square before taking its square root
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder batchNorm(int channelAxis, double momentum, double epsilon) {
        if (!Double.isFinite(momentum) || momentum < 0 || momentum > 1) {
            throw new IllegalArgumentException("momentum must be finite and in [0, 1]");
        }
        if (!Double.isFinite(epsilon) || epsilon <= 0) {
            throw new IllegalArgumentException("epsilon must be finite and positive");
        }
        return append((context, value, index) -> {
            Shape shape = value.descriptor().shape();
            if (shape.rank() < 2) throw new IllegalArgumentException("batchNorm requires rank at least two");
            int axis = shape.normalizeAxis(channelAxis);
            context.attributes.put("channelAxis", Integer.toString(axis));
            context.attributes.put("momentum", Double.toString(momentum));
            context.attributes.put("epsilon", Double.toString(epsilon));
            Shape channels = Shape.of(extent(value, axis));
            String prefix = context.name(index);
            long seed = context.stepSeed(index);
            var bias = context.bias(index);
            var affine = NormalizationState.parameters(prefix, channels, bias, seed, context::parameter);
            var running = NormalizationState.runningStatistics(prefix, channels, seed, context::buffer);
            var options = new NormalizationState.BatchOptions(axis, momentum, epsilon);
            var attributes = normalizationOptions(context, prefix, seed, true, bias);
            var precision = context.policy;
            context.authoredStep = (author, previous, layer, prototypeOutput) ->
                    author.batchNorm(layer, previous, prefix, attributes, precision, options);
            return (previous, lengths, inputs, mode, updates) -> {
                var operands = List.of(previous.value(), affine.scale(), affine.bias(),
                        updates.getOrDefault(running.meanName(), running.mean()), updates.getOrDefault(running.varianceName(), running.variance()));
                boolean training = mode == ForwardMode.TRAINING;
                var output = options.apply(operands, training);
                if (training) {
                    updates.put(running.meanName(), output.get(1));
                    updates.put(running.varianceName(), output.get(2));
                }
                return new Result(output.getFirst(), null);
            };
        }, "BatchNorm");
    }

    /**
     * Appends channel-first GroupNorm with per-channel scale and bias and epsilon {@code 1e-5}.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="channelNormalization"}
     * @param groups positive divisor of the static channel count
     * @return this builder
     */
    public ModelBuilder groupNorm(long groups) { return groupNorm(groups, 1e-5); }

    /**
     * Normalizes each example over equal channel groups and all spatial axes.
     * Uses trainable per-channel scale and bias without running statistics.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="channelNormalization"}
     * @param groups positive divisor of the static channel count at axis one
     * @param epsilon variance stabilizer whose FLOAT32 conversion must be finite and positive
     * @return this builder
     */
    public ModelBuilder groupNorm(long groups, double epsilon) {
        positive(groups, "groups");
        return channelNormalization(groups, epsilon);
    }

    /**
     * Appends channel-first InstanceNorm with per-channel scale and bias and epsilon {@code 1e-5}.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="channelNormalization"}
     * @return this builder
     */
    public ModelBuilder instanceNorm() { return instanceNorm(1e-5); }

    /**
     * Normalizes each example and channel independently over one or more trailing spatial axes.
     * Uses trainable per-channel scale and bias without running statistics.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="channelNormalization"}
     * @param epsilon variance stabilizer whose FLOAT32 conversion must be finite and positive
     * @return this builder
     */
    public ModelBuilder instanceNorm(double epsilon) { return channelNormalization(0, epsilon); }

    private ModelBuilder channelNormalization(long groups, double epsilon) {
        float stabilizer = (float) epsilon;
        if (!Float.isFinite(stabilizer) || stabilizer <= 0) {
            throw new IllegalArgumentException("epsilon must be finite and positive in FLOAT32");
        }
        boolean grouped = groups != 0;
        String kind = grouped ? "GroupNorm" : "InstanceNorm";
        return append((context, value, index) -> {
            if (value.descriptor().shape().rank() < (grouped ? 2 : 3)) {
                throw new IllegalArgumentException(grouped ? "GroupNorm requires batch and channel axes"
                        : "InstanceNorm requires batch, channel and at least one spatial axis");
            }
            long channels = extent(value, 1);
            if (grouped) {
                if (channels % groups != 0) {
                    throw new IllegalArgumentException("Channel count must be divisible by groups");
                }
                context.attributes.put("groups", Long.toString(groups));
            }
            context.attributes.put("channelAxis", "1");
            context.attributes.put("epsilon", Double.toString(epsilon));
            var prefix = context.name(index);
            long seed = context.stepSeed(index);
            var biasInitializer = context.bias(index);
            var affine = NormalizationState.parameters(prefix, Shape.of(channels), biasInitializer, seed, context::parameter);
            return bindNormalization(context, prefix, affine, normalizationOptions(context, prefix, seed, false, biasInitializer),
                    (input, scale, bias) -> NormalizationState.channel(input, scale, bias, groups, stabilizer));
        }, kind);
    }

    /**
     * Normalizes the complete trailing domain with trainable unit-initialized scale and configured bias.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderLayerNorm0"}
     * @param normalizedShape positive static trailing domain to normalize jointly; it must match the activation trailing extents
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder layerNorm(long... normalizedShape) { return layerNorm(Shape.of(normalizedShape)); }
    /**
     * Normalizes the complete trailing domain with trainable unit-initialized scale and configured bias.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderLayerNorm1"}
     * @param normalizedShape positive static trailing domain to normalize jointly; it must match the activation trailing extents
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder layerNorm(Shape normalizedShape) { return layerNorm(normalizedShape, 1e-5); }

    /**
     * Affine trailing-domain LayerNorm with canonical scale=1 and bias=0 initialization.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderLayerNorm2"}
     * @param normalizedShape positive static trailing domain to normalize jointly; it must match the activation trailing extents
     * @param epsilon finite positive denominator stabilizer added to variance or mean-square before taking its square root
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder layerNorm(Shape normalizedShape, double epsilon) {
        return normalization(normalizedShape, epsilon, false);
    }

    /**
     * Normalizes by trailing-domain root mean square with trainable unit scale and no bias/running statistics.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderRmsNorm0"}
     * @param normalizedShape positive static trailing domain to normalize jointly; it must match the activation trailing extents
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder rmsNorm(long... normalizedShape) { return rmsNorm(Shape.of(normalizedShape)); }
    /**
     * Normalizes by trailing-domain root mean square with trainable unit scale and no bias/running statistics.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderRmsNorm1"}
     * @param normalizedShape positive static trailing domain to normalize jointly; it must match the activation trailing extents
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder rmsNorm(Shape normalizedShape) { return rmsNorm(normalizedShape, 1e-5); }

    /**
     * Trailing-domain RMSNorm with canonical scale=1 initialization, without bias or running state.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderRmsNorm2"}
     * @param normalizedShape positive static trailing domain to normalize jointly; it must match the activation trailing extents
     * @param epsilon finite positive denominator stabilizer added to variance or mean-square before taking its square root
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder rmsNorm(Shape normalizedShape, double epsilon) {
        return normalization(normalizedShape, epsilon, true);
    }

    private ModelBuilder normalization(Shape normalizedShape, double epsilon, boolean rms) {
        Objects.requireNonNull(normalizedShape, "normalizedShape");
        if (normalizedShape.rank() == 0 || !normalizedShape.isFullyStatic()) {
            throw new IllegalArgumentException("normalizedShape must have positive rank and fully static extents");
        }
        for (int axis = 0; axis < normalizedShape.rank(); axis++) {
            positive(((StaticDimension) normalizedShape.dimension(axis)).size(), "normalized extent");
        }
        if (!Double.isFinite(epsilon) || epsilon <= 0) {
            throw new IllegalArgumentException("epsilon must be finite and positive");
        }
        return append((context, value, index) -> {
            context.attributes.put("normalizedShape", normalizedShape.toString());
            context.attributes.put("epsilon", Double.toString(epsilon));
            var prefix = context.name(index);
            long seed = context.stepSeed(index);
            var biasInitializer = rms ? null : context.bias(index);
            var affine = NormalizationState.parameters(prefix, normalizedShape, biasInitializer, seed, context::parameter);
            return bindNormalization(context, prefix, affine, normalizationOptions(context, prefix, seed, false, biasInitializer),
                    (input, scale, bias) -> NormalizationState.trailing(input, scale, bias, normalizedShape, epsilon));
        }, rms ? "RMSNorm" : "LayerNorm");
    }

    /**
     * Pure stateless transform; branches may freely reuse the current symbolic value.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderThen0"}
     * @param transform explicit {@code UnaryOperator<Tensor>} configuration for this declared boundary
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder then(UnaryOperator<Tensor> transform) {
        Objects.requireNonNull(transform, "transform");
        return append((context, value, index) -> {
            context.authoredStep = (author, previous, layer, prototypeOutput) -> {
                author.retainClosed(List.of(value), List.of(prototypeOutput));
                Tensor formal = Tensor.input(value.descriptor());
                var formals = List.of(formal);
                Tensor trial = ModelAuthoring.traceCallback(layer.name(),
                        () -> CallbackProvenance.requireUnobserved(formals, List.of(), () -> transform.apply(formal)));
                ModelAuthoring.verifyTrace(layer.name(), List.of(value), List.of(prototypeOutput), formals, List.of(trial));
                Tensor output = author.alias(
                        TensorExpressions.substitute(List.of(trial), Map.of(formal, previous)).getFirst());
                return new ModelAuthoring.Applied(output, author.opaque(layer, output, Map.of()));
            };
            return unary(transform);
        }, "Transform");
    }

    private ModelBuilder activation(ActivationStep activation, String option) {
        var operation = activation.bind(option);
        return append((context, value, index) -> {
            var precision = context.policy;
            context.attributes.put("input/0", "previous");
            if (activation.option() != null) context.attributes.put(activation.option(), option);
            context.authoredStep = (author, input, layer, prototype) ->
                    author.activation(layer, input, activation, option, precision, operation);
            return unary(operation);
        }, activation.kind());
    }

    private ModelBuilder reduction(AxisReduction.Bound reduction) {
        var operation = reduction.operation();
        var attributes = reduction.attributes();
        return append((context, value, index) -> {
            var precision = context.policy;
            context.attributes.putAll(attributes);
            context.attributes.put("input/0", "previous");
            context.authoredStep = (author, input, layer, prototype) ->
                    author.axisReduction(layer, input, attributes, precision, operation);
            return unary(operation);
        }, reduction.kind());
    }

    private ModelBuilder topKProjection(long k, int axis, boolean indices) {
        String role = indices ? "indices" : "values";
        var options = Map.of("k", Long.toString(k), "axis", Integer.toString(axis));
        return append((context, value, index) -> {
            context.attributes.putAll(options);
            context.attributes.put("input/0", "previous");
            context.authoredStep = (author, input, layer, prototype) ->
                    author.topKProjection(layer, input, value, prototype, options, context.policy, role, indices ? 1 : 0);
            return unary(input -> {
                var ports = input.topK(k, axis);
                return indices ? ports.indices() : ports.values();
            });
        }, indices ? "topKIndices" : "topKValues");
    }

    private ModelBuilder authoredTransform(String kind, UnaryOperator<Tensor> operation, Map<String, String> options,
                                          boolean hasReference) {
        return append((context, value, index) -> {
            var precision = context.policy;
            context.attributes.putAll(options);
            context.attributes.put("input/0", "previous");
            context.authoredStep = (author, input, layer, prototype) ->
                    author.transform(layer, input, value, prototype, options, precision, hasReference);
            return unary(operation);
        }, kind);
    }

    private static Map<String, String> extremumOptions(int axis, boolean keepDimensions) {
        return Map.of("axis", Integer.toString(axis), "keepDimensions", Boolean.toString(keepDimensions));
    }

    private static Map<String, String> flattenAxes(int startAxis, int endAxis) {
        return Map.of("startAxis", Integer.toString(startAxis), "endAxis", Integer.toString(endAxis));
    }

    private ModelBuilder windowPooling(WindowPooling pooling) {
        return authoredPooling(pooling.kind(), pooling.attributes(), pooling.operation());
    }

    private ModelBuilder globalPooling(GlobalPooling pooling) {
        return authoredPooling(pooling.kind(), pooling.attributes(), pooling.operation());
    }

    private ModelBuilder authoredPooling(String kind, Map<String, String> attributes, UnaryOperator<Tensor> operation) {
        return append((context, prototype, index) -> {
            var precision = context.policy;
            context.attributes.putAll(attributes);
            context.authoredStep = (author, input, layer, output) ->
                    author.pooling(layer, input, prototype, output, attributes, precision);
            return unary(operation);
        }, kind);
    }

    private ModelBuilder transform(String kind, UnaryOperator<Tensor> transform) {
        return transform(kind, transform, Map.of());
    }

    private ModelBuilder transform(String kind, UnaryOperator<Tensor> transform, Map<String, String> attributes) {
        Objects.requireNonNull(transform, "transform");
        return append((context, value, index) -> {
            context.attributes.putAll(attributes);
            return unary(transform);
        }, kind);
    }

    /**
     * Opens a named group of branches over the current activation; merge before appending/building.
     * Configured branches receive the final outer defaults and preserve the activation's exact dtype.
     * @param name stable scope for branch state and inspection, distinct from other step names
     * @return an open fork; concat/add/multiply/stack close it and return this builder
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FluentLayerExamples" region="fluentFork"}
     */
    public BranchBuilder fork(String name) {
        requireInput();
        requireClosedFork();
        StateEntry.validateName(Objects.requireNonNull(name, "name"));
        if (pendingName != null) throw new IllegalStateException("Use the fork name instead of a pending step name");
        if (recipeNames.contains(name)) throw new IllegalArgumentException("Duplicate layer name: " + name);
        openFork = new BranchBuilder(this, name);
        return openFork;
    }

    private static boolean implicitModelRoot(LayerInfo layer) {
        return layer.name().equals("model")
                && (layer.kind().equals("Custom") || layer.kind().equals("Sequential"));
    }

    ModelBuilder finishFork(BranchBuilder fork, String name, List<BranchBuilder.Branch> branches,
                            BranchBuilder.Merge merge, int axis) {
        if (openFork != fork) throw new IllegalStateException("Fork does not belong to this open builder");
        openFork = null;
        named(name);
        return append((context, value, index) -> {
            var children = new ArrayList<Merging.Branch>(branches.size());
            for (BranchBuilder.Branch branch : branches) {
                Model child = switch (branch) {
                    case BranchBuilder.Existing existing -> existing.model();
                    case BranchBuilder.Configured configured -> {
                        InitializationOptions defaults = context.options(index);
                        var options = new InitializationOptions(NamedSeed.derive(configured.name(), defaults.seed()),
                                defaults.weights(), defaults.biases());
                        var builder = new ModelBuilder(value.descriptor(), context.policy, options);
                        inheritInitializers(context, builder, context.name(index) + "/" + configured.name());
                        configured.configure().accept(builder);
                        if (builder.precision != context.policy)
                            throw new IllegalArgumentException("Branch precision must match final outer precision");
                        yield builder.build();
                    }
                };
                children.add(new Merging.Branch(branch.name(), child));
            }
            Model child = switch (merge) {
                case CONCAT -> Merging.concat(context.name(index), axis, children);
                case STACK -> Merging.stack(context.name(index), axis, children);
                case ADD -> Merging.add(context.name(index), children);
                case MULTIPLY -> Merging.multiply(context.name(index), children);
            };
            return bindChild(context, value, index, child, false, new String[0], "");
        }, "Fork");
    }

    private static void inheritInitializers(Context context, ModelBuilder builder, String scope) {
        WeightInitializer weight = context.layerWeights.get(scope);
        if (weight != null) {
            builder.weights(weight);
            context.usedWeightOverrides.add(scope);
        }
        Initializer bias = context.layerBiases.get(scope);
        if (bias != null) {
            builder.biases(bias);
            context.usedBiasOverrides.add(scope);
        }
        inheritOverrides(context.layerWeights, scope + "/", builder::weights, context.usedWeightOverrides);
        inheritOverrides(context.layerBiases, scope + "/", builder::biases, context.usedBiasOverrides);
    }

    private static <T> void inheritOverrides(Map<String, T> source, String prefix,
                                             BiConsumer<String, T> apply, Set<String> used) {
        source.forEach((name, value) -> {
            if (name.startsWith(prefix)) {
                apply.accept(name.substring(prefix.length()), value);
                used.add(name);
            }
        });
    }

    private void requireClosedFork() {
        if (openFork != null) throw new IllegalStateException("Merge the open fork before continuing this builder");
    }

    /**
     * Imports a reusable single-output Model, with the current activation as its first input.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderThen1"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param child reusable symbolic child model with matching precision and input boundary; reuse shares its parameter identities
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder then(String name, Model child) { return compose(name, child, false, new String[0]); }

    /**
     * Appends pure symbolic composition or imports a child with explicit state/auxiliary boundaries.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderThen2"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param child reusable symbolic child model with matching precision and input boundary; reuse shares its parameter identities
     * @param auxiliaryInputs names of declared runtime side inputs, in the child input order after the current activation
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder then(String name, Model child, String... auxiliaryInputs) {
        return compose(name, child, false, inputNames(auxiliaryInputs));
    }

    /**
     * Explicitly selects a tuple block output as the next activation; all state updates are retained.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderThen3"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param child reusable symbolic child model with matching precision and input boundary; reuse shares its parameter identities
     * @param outputIndex zero-based child output selected for the fluent activation; every named state update is still retained
     * @param auxiliaryInputs names of declared runtime side inputs, in the child input order after the current activation
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder then(String name, Model child, int outputIndex, String... auxiliaryInputs) {
        return compose(name, child, false, inputNames(auxiliaryInputs), outputIndex, true);
    }

    /**
     * Constructs a lazy scalar-BOOL branch with identical branch tuple descriptors and explicitly threaded state.
     *
     * <p>Structured bodies treat parameters as read-only. Capturing a body that publishes
     * a PARAMETER update is rejected; BUFFER/RNG updates are explicitly threaded.</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderConditional0"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param predicate read-only scalar BOOL condition with the branch input signature; it must not publish state updates
     * @param whenTrue model executed when the scalar predicate is true; its full output signature must match the false branch
     * @param whenFalse model executed when the scalar predicate is false; its full output signature must match the true branch
     * @param auxiliaryInputs names of declared runtime side inputs, in the child input order after the current activation
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder conditional(String name, Model predicate, Model whenTrue, Model whenFalse,
                                    String... auxiliaryInputs) {
        return control(name, ControlFlow.conditional(name, predicate, whenTrue, whenFalse), auxiliaryInputs);
    }

    /**
     * Constructs a lazy scalar-BOOL branch with identical branch tuple descriptors and explicitly threaded state.
     *
     * <p>Structured bodies treat parameters as read-only. Capturing a body that publishes
     * a PARAMETER update is rejected; BUFFER/RNG updates are explicitly threaded.</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderConditional1"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param predicate read-only scalar BOOL condition with the branch input signature; it must not publish state updates
     * @param whenTrue model executed when the scalar predicate is true; its full output signature must match the false branch
     * @param whenFalse model executed when the scalar predicate is false; its full output signature must match the true branch
     * @param auxiliaryInputs names of declared runtime side inputs, in the child input order after the current activation
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder conditional(String name, Function<List<Tensor>, Tensor> predicate,
                                    Model whenTrue, Model whenFalse, String... auxiliaryInputs) {
        return control(name, ControlFlow.conditional(name, predicate, whenTrue, whenFalse), auxiliaryInputs);
    }

    /**
     * Constructs a lazy scalar-BOOL branch with identical branch tuple descriptors and explicitly threaded state.
     *
     * <p>Structured bodies treat parameters as read-only. Capturing a body that publishes
     * a PARAMETER update is rejected; BUFFER/RNG updates are explicitly threaded.</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderConditional2"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param predicate read-only scalar BOOL condition with the branch input signature; it must not publish state updates
     * @param whenTrue model executed when the scalar predicate is true; its full output signature must match the false branch
     * @param whenFalse model executed when the scalar predicate is false; its full output signature must match the true branch
     * @param outputIndex zero-based child output selected for the fluent activation; every named state update is still retained
     * @param auxiliaryInputs names of declared runtime side inputs, in the child input order after the current activation
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder conditional(String name, Model predicate, Model whenTrue, Model whenFalse,
                                    int outputIndex, String... auxiliaryInputs) {
        return compose(name, ControlFlow.conditional(name, predicate, whenTrue, whenFalse), false,
                inputNames(auxiliaryInputs), outputIndex, false);
    }

    /**
     * Statically composes a tuple-preserving block count times, threading shared state updates between uses.
     *
     * <p>Structured bodies treat parameters as read-only. Capturing a body that publishes
     * a PARAMETER update is rejected; BUFFER/RNG updates are explicitly threaded.</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderRepeat0"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param count number of static repetitions; a shared block permits zero, while a factory requires a positive count
     * @param block tuple-preserving model reused at each repetition; shared state is threaded between invocations
     * @param auxiliaryInputs names of declared runtime side inputs, in the child input order after the current activation
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder repeat(String name, int count, Model block, String... auxiliaryInputs) {
        return control(name, ControlFlow.repeat(name, count, block), auxiliaryInputs);
    }

    /**
     * Repeats a shared block over its full input tuple, then selects the next fluent activation.
     * A zero count selects from the original inputs. All state updates from the repeat are retained.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="repeatOutputPort"}
     * @param name repeat layer name
     * @param count nonnegative number of repetitions
     * @param block tuple-preserving model shared across repetitions
     * @param outputIndex zero-based port of the final tuple
     * @param auxiliaryInputs names of the initial tuple inputs following the current activation
     * @return this builder
     */
    public ModelBuilder repeat(String name, int count, Model block, int outputIndex, String... auxiliaryInputs) {
        return compose(name, ControlFlow.repeat(name, count, block), false, inputNames(auxiliaryInputs), outputIndex, false);
    }

    /**
     * Statically composes a tuple-preserving block count times, threading shared state updates between uses.
     *
     * <p>Structured bodies treat parameters as read-only. Capturing a body that publishes
     * a PARAMETER update is rejected; BUFFER/RNG updates are explicitly threaded.</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderRepeat1"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param count number of static repetitions; a shared block permits zero, while a factory requires a positive count
     * @param factory construction-time callback invoked once per zero-based repetition index; fresh models give independent state
     * @param auxiliaryInputs names of declared runtime side inputs, in the child input order after the current activation
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder repeat(String name, int count, IntFunction<Model> factory, String... auxiliaryInputs) {
        return control(name, ControlFlow.repeat(name, count, factory), auxiliaryInputs);
    }

    /**
     * Builds a block for each repetition and selects one port after the last block returns.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="repeatOutputPort"}
     * @param name repeat layer name
     * @param count positive number of repetitions
     * @param factory constructs the tuple-preserving model for each zero-based iteration
     * @param outputIndex zero-based port of the final tuple
     * @param auxiliaryInputs names of the initial tuple inputs following the current activation
     * @return this builder
     */
    public ModelBuilder repeat(String name, int count, IntFunction<Model> factory, int outputIndex,
                               String... auxiliaryInputs) {
        return compose(name, ControlFlow.repeat(name, count, factory), false, inputNames(auxiliaryInputs), outputIndex, false);
    }

    /**
     * Builds a repeated block from the current activation and side-input descriptors.
     * The factory is called during symbolic model construction.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderRepeat1"}
     * @param name stable layer and state scope
     * @param count number of repetitions
     * @param shareWeights whether to construct one shared block
     * @param factory receives the ordered input descriptors and repetition index
     * @param auxiliaryInputs names of the side inputs after the activation
     * @return this builder
     */
    public ModelBuilder repeat(String name, int count, boolean shareWeights,
                               BiFunction<List<TensorDescriptor>, Integer, Model> factory, String... auxiliaryInputs) {
        return repeatRecipe(name, count, shareWeights, factory, -1, auxiliaryInputs);
    }

    /**
     * Builds the repeated block from the connected input descriptors and selects a final output port.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="repeatOutputPort"}
     * @param name repeat layer name
     * @param count number of repetitions, which may be zero for a shared block
     * @param shareWeights whether to construct one shared block or one block per iteration
     * @param factory constructs a tuple-preserving model from the input descriptors and iteration index
     * @param outputIndex zero-based port of the final tuple
     * @param auxiliaryInputs names of the initial tuple inputs following the current activation
     * @return this builder
     */
    public ModelBuilder repeat(String name, int count, boolean shareWeights,
                               BiFunction<List<TensorDescriptor>, Integer, Model> factory, int outputIndex,
                               String... auxiliaryInputs) {
        if (outputIndex < 0) throw new IllegalArgumentException("Output index must be nonnegative");
        return repeatRecipe(name, count, shareWeights, factory, outputIndex, auxiliaryInputs);
    }

    private ModelBuilder repeatRecipe(String name, int count, boolean shareWeights,
                                      BiFunction<List<TensorDescriptor>, Integer, Model> factory,
                                      int outputIndex, String[] auxiliaryInputs) {
        Objects.requireNonNull(factory, "factory");
        String[] references = inputNames(auxiliaryInputs);
        named(name);
        return append((context, value, index) -> {
            var inputs = new ArrayList<TensorDescriptor>();
            inputs.add(value.descriptor());
            for (String reference : references) inputs.add(context.namedDescriptor(reference));
            var boundary = List.copyOf(inputs);
            Model child = shareWeights && count == 0 ? EmptyRepeat.model(name, context.policy, boundary)
                    : shareWeights ? ControlFlow.repeat(name, count, factory.apply(boundary, 0))
                    : ControlFlow.repeat(name, count, copy -> factory.apply(boundary, copy));
            int selected = outputIndex == -1 ? onlyOutput(child) : outputIndex;
            return bindChild(context, value, index, child, false, references, "", selected);
        }, "Repeat");
    }

    /**
     * Constructs a closed loop over leading carry ports and read-only invariants, with explicit mutable-state carry.
     *
     * <p>Structured bodies treat parameters as read-only. Capturing a body that publishes
     * a PARAMETER update is rejected; BUFFER/RNG updates are explicitly threaded.</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderWhileLoop0"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param carryCount number of leading public carry ports; while requires at least one, scan permits zero
     * @param condition read-only scalar BOOL loop condition over carry followed by invariants; it must not publish updates
     * @param body closed loop body taking carry then invariants and returning exactly descriptor-matching next carry
     * @param auxiliaryInputs names of declared runtime side inputs, in the child input order after the current activation
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder whileLoop(String name, int carryCount, Model condition, Model body,
                                  String... auxiliaryInputs) {
        return control(name, ControlFlow.whileLoop(name, carryCount, condition, body), auxiliaryInputs);
    }

    /**
     * Constructs a closed loop over leading carry ports and read-only invariants, with explicit mutable-state carry.
     *
     * <p>Structured bodies treat parameters as read-only. Capturing a body that publishes
     * a PARAMETER update is rejected; BUFFER/RNG updates are explicitly threaded.</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderWhileLoop1"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param carryCount number of leading public carry ports; while requires at least one, scan permits zero
     * @param condition read-only scalar BOOL loop condition over carry followed by invariants; it must not publish updates
     * @param body closed loop body taking carry then invariants and returning exactly descriptor-matching next carry
     * @param auxiliaryInputs names of declared runtime side inputs, in the child input order after the current activation
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder whileLoop(String name, int carryCount, Function<List<Tensor>, Tensor> condition,
                                  Model body, String... auxiliaryInputs) {
        return control(name, ControlFlow.whileLoop(name, carryCount, condition, body), auxiliaryInputs);
    }

    /**
     * Constructs a closed loop over leading carry ports and read-only invariants, with explicit mutable-state carry.
     *
     * <p>Structured bodies treat parameters as read-only. Capturing a body that publishes
     * a PARAMETER update is rejected; BUFFER/RNG updates are explicitly threaded.</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderWhileLoop2"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param carryCount number of leading public carry ports; while requires at least one, scan permits zero
     * @param condition read-only scalar BOOL loop condition over carry followed by invariants; it must not publish updates
     * @param body closed loop body taking carry then invariants and returning exactly descriptor-matching next carry
     * @param outputIndex zero-based child output selected for the fluent activation; every named state update is still retained
     * @param auxiliaryInputs names of declared runtime side inputs, in the child input order after the current activation
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder whileLoop(String name, int carryCount, Model condition, Model body,
                                  int outputIndex, String... auxiliaryInputs) {
        return compose(name, ControlFlow.whileLoop(name, carryCount, condition, body), false,
                inputNames(auxiliaryInputs), outputIndex, false);
    }

    /**
     * Maps a one-sequence, zero-carry step over time axis zero; remaining inputs are named invariants.
     *
     * <p>Structured bodies treat parameters as read-only. Capturing a body that publishes
     * a PARAMETER update is rejected; BUFFER/RNG updates are explicitly threaded.</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderScan0"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param step scan body taking carry, sequence slices and invariants, returning next carry followed by emissions
     * @param invariants names of read-only runtime step inputs following the single sequence slice
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder scan(String name, Model step, String... invariants) {
        return scanRecipe(name, step, 0, 1, 0, false, -1, inputNames(invariants));
    }

    /**
     * Binds carry, full sequences and invariants in step-input order. Only the explicitly selected
     * output continues the fluent stream; use {@link ControlFlow#scan} for the complete output tuple.
     *
     * <p>Structured bodies treat parameters as read-only. Capturing a body that publishes
     * a PARAMETER update is rejected; BUFFER/RNG updates are explicitly threaded.</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderScan1"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param step scan body taking carry, sequence slices and invariants, returning next carry followed by emissions
     * @param carryCount number of leading public carry ports; while requires at least one, scan permits zero
     * @param sequenceCount number of sequence ports immediately after public carry, before invariant ports
     * @param sequenceAxis time axis of each full sequence, with negative axes normalized per rank; emissions are always time-major
     * @param reverse whether to traverse time backward while preserving original time positions in emitted sequences
     * @param outputIndex zero-based child output selected for the fluent activation; every named state update is still retained
     * @param auxiliaryInputs names of declared runtime side inputs, in the child input order after the current activation
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder scan(String name, Model step, int carryCount, int sequenceCount,
                             int sequenceAxis, boolean reverse, int outputIndex, String... auxiliaryInputs) {
        if (outputIndex < 0) throw new IllegalArgumentException("Output index must be nonnegative");
        return scanRecipe(name, step, carryCount, sequenceCount, sequenceAxis, reverse,
                outputIndex, inputNames(auxiliaryInputs));
    }

    private ModelBuilder scanRecipe(String name, Model step, int carryCount, int sequenceCount,
                                    int sequenceAxis, boolean reverse, int outputIndex, String[] references) {
        Objects.requireNonNull(step, "step");
        if (carryCount < 0 || sequenceCount <= 0 || carryCount > step.inputDescriptors().size() - sequenceCount)
            throw new IllegalArgumentException("Invalid scan carry/sequence counts");
        if (step.inputDescriptors().size() != references.length + 1)
            throw new IllegalArgumentException("Scan requires one auxiliary name per side input");
        named(name);
        return append((context, value, index) -> {
            var boundary = new ArrayList<TensorDescriptor>();
            boundary.add(value.descriptor());
            for (String reference : references) boundary.add(context.namedDescriptor(reference));
            Model child = ControlFlow.scan(context.name(index), step, carryCount,
                    List.copyOf(boundary.subList(carryCount, carryCount + sequenceCount)), sequenceAxis, reverse);
            int selected = outputIndex == -1 ? onlyOutput(child) : outputIndex;
            return bindChild(context, value, index, child, false, references, "", selected);
        }, "Scan");
    }

    private ModelBuilder control(String name, Model child, String[] auxiliaryInputs) {
        return compose(name, child, false, inputNames(auxiliaryInputs), onlyOutput(child), false);
    }

    /**
     * Imports a descriptor-preserving child and adds its output to the current activation.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderResidual0"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param child reusable symbolic child model with matching precision and input boundary; reuse shares its parameter identities
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder residual(String name, Model child) { return compose(name, child, true, new String[0]); }

    private ModelBuilder compose(String name, Model child, boolean residual, String[] references) {
        return compose(name, child, residual, references, onlyOutput(child), true);
    }

    private ModelBuilder compose(String name, Model child, boolean residual, String[] references,
                                  int outputIndex, boolean scoped) {
        Objects.requireNonNull(child, "child");
        if (outputIndex < 0 || outputIndex >= child.outputDescriptors().size())
            throw new IllegalArgumentException("Block output index out of range: " + outputIndex);
        if (child.inputDescriptors().size() != references.length + 1)
            throw new IllegalArgumentException("Block composition requires one auxiliary name per side input");
        named(name);
        return append((context, value, index) ->
                bindChild(context, value, index, child, residual, references,
                        scoped ? context.name(index) + "/" : "", outputIndex),
                residual ? "Residual" : scoped ? "Model" : child.structure().layer().kind());
    }

    private static int onlyOutput(Model child) {
        Objects.requireNonNull(child, "child");
        if (child.outputDescriptors().size() != 1)
            throw new IllegalArgumentException("Tuple blocks require explicit output-index selection or direct Model.forward");
        return 0;
    }

    private static Step bindChild(Context context, Tensor value, int index, Model child,
                                  boolean residual, String[] references, String prefix) {
        return bindChild(context, value, index, child, residual, references, prefix, onlyOutput(child));
    }

    private static Step bindChild(Context context, Tensor value, int index, Model child,
                                  boolean residual, String[] references, String prefix, int outputIndex) {
        if (outputIndex < 0 || outputIndex >= child.outputDescriptors().size())
            throw new IllegalArgumentException("Block output index out of range: " + outputIndex);
        if (child.inputDescriptors().size() != references.length + 1)
            throw new IllegalArgumentException("Block auxiliary input count mismatch: " + context.name(index));
        if (context.policy != child.precision() || !value.descriptor().equals(child.inputDescriptors().getFirst()))
            throw new IllegalArgumentException("Block input/precision mismatch: " + context.name(index));
        int[] sideInputs = new int[references.length];
        for (int side = 0; side < references.length; side++) {
            int runtimeIndex = context.namedInput(references[side]);
            if (!child.inputDescriptors().get(side + 1).equals(context.runtimeInputs.get(runtimeIndex).descriptor()))
                throw new IllegalArgumentException("Block auxiliary input descriptor mismatch: " + references[side]);
            sideInputs[side] = runtimeIndex;
        }
        TensorDescriptor selected = child.outputDescriptors().get(outputIndex);
        if (residual && !value.descriptor().equals(selected))
            throw new IllegalArgumentException("Residual requires identical input/output descriptors");
        var names = context.state.bindChild(prefix, child);
        context.layerStates.addAll(names.values());
        for (LayerInfo row : child.layers()) {
            boolean generatedRoot = prefix.isEmpty() && implicitModelRoot(row);
            context.nestedLayers.add(new LayerInfo(generatedRoot ? context.name(index) : prefix + row.name(),
                    generatedRoot ? context.recipes.get(index).kind() : row.kind(), row.inputs(), row.outputs(),
                    row.stateNames().stream().map(names::get).toList()));
        }
        var residualAdd = residual ? new LayerInfo(context.name(index) + "/add", "ResidualAdd",
                List.of(value.descriptor(), selected), List.of(value.descriptor()), List.of()) : null;
        if (residual) context.nestedLayers.add(residualAdd);
        ModelStructure structure = child.structure().rebase(prefix, names);
        if (prefix.isEmpty() && implicitModelRoot(structure.layer())) {
            LayerInfo root = structure.layer();
            structure = new ModelStructure(new LayerInfo(context.name(index), context.recipes.get(index).kind(),
                    root.inputs(), root.outputs(), root.stateNames()), structure.children(), structure.attributes());
        }
        var attributes = new LinkedHashMap<>(structure.attributes());
        attributes.put("input/0", "previous");
        for (int side = 0; side < references.length; side++) attributes.put("input/" + (side + 1), references[side]);
        structure = new ModelStructure(structure.layer(), structure.children(), attributes);
        if (child.outputDescriptors().size() != 1) {
            LayerInfo projection = new LayerInfo(context.name(index) + "/output", "Select",
                    child.outputDescriptors(), List.of(selected), List.of());
            context.nestedLayers.add(projection);
            structure = new ModelStructure(new LayerInfo(context.name(index), "Projection",
                    child.inputDescriptors(), List.of(selected), structure.layer().stateNames()),
                    List.of(structure, new ModelStructure(projection, List.of(), Map.of("index", "" + outputIndex))),
                    Map.of("outputIndex", "" + outputIndex));
        }
        if (residual) {
            structure = new ModelStructure(new LayerInfo(context.name(index), "Residual",
                    child.inputDescriptors(), List.of(selected), structure.layer().stateNames()),
                    List.of(structure, new ModelStructure(residualAdd, List.of(), Map.of())), Map.of("skipInput", "0"));
        }
        context.nestedStructure = structure;
        context.authoredStep = (author, previous, layer, prototypeOutput) -> {
            var actual = new ArrayList<Tensor>(sideInputs.length + 1);
            actual.add(previous);
            for (int runtimeIndex : sideInputs) actual.add(context.runtimeInputs.get(runtimeIndex));
            var selectedLayer = new LayerInfo(context.name(index), layer.kind(), child.inputDescriptors(),
                    List.of(selected), List.copyOf(names.values()));
            var applied = author.child(child, selectedLayer, actual, value, names, prefix, outputIndex);
            if (child.outputDescriptors().size() > 1 && switch (applied.use().layer().kind()) {
                case "Repeat", "Conditional", "While", "Scan" -> true;
                default -> applied.use().attributes().containsKey("blockBoundary");
            }) {
                var out = author.alias(applied.output());
                var projection = new LayerInfo(layer.name(), "Projection", List.of(out.descriptor()),
                        List.of(out.descriptor()), layer.stateNames());
                var selector = new ModelAuthoring.Use(projection, UUID.randomUUID(), out, List.of(), List.of(applied.use()),
                        Map.of("outputIndex", Integer.toString(outputIndex)));
                return new ModelAuthoring.Applied(out, selector);
            }
            if (!residual) return applied;
            Tensor result = previous.add(applied.output());
            var sum = ModelAuthoring.Use.leaf(residualAdd, result, List.of());
            return new ModelAuthoring.Applied(result,
                    new ModelAuthoring.Use(layer, UUID.randomUUID(), null, List.of(), List.of(applied.use(), sum),
                            Map.of("skipInput", "0")));
        };
        return (previous, lengths, inputs, mode, updates) -> {
            var actual = new ArrayList<Tensor>(sideInputs.length + 1);
            actual.add(previous.value());
            for (int runtimeIndex : sideInputs) actual.add(inputs.get(runtimeIndex));
            ForwardResult result = context.state.forward(child, names, actual, mode, updates);
            Tensor selectedOutput = result.outputs().get(outputIndex);
            Tensor output = residual ? previous.value().add(selectedOutput) : selectedOutput;
            return new Result(output, null);
        };
    }

    /**
     * Appends batch/time/features self attention with independent Q/K/V/output projections.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderSelfAttention0"}
     * @param heads positive attention-head count; the query feature width must divide evenly by this count
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder selfAttention(int heads) { return selfAttention(heads, UnaryOperator.identity()); }

    /**
     * Appends batch/time/features self attention with independent Q/K/V/output projections.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderSelfAttention1"}
     * @param heads positive attention-head count; the query feature width must divide evenly by this count
     * @param configure immutable-options transformation applied to defaults seeded from the enclosing builder; precision must remain unchanged
     * @param masks declared BOOL runtime input names in the configured block mask order; true means valid or allowed
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder selfAttention(int heads, UnaryOperator<Attention.Options> configure, String... masks) {
        Objects.requireNonNull(configure, "configure");
        String[] references = inputNames(masks);
        return append((context, value, index) -> {
            Attention.Options options = Objects.requireNonNull(configure.apply(Attention.Options.defaults(
                    heads, context.policy, context.stepSeed(index)).initialization(context.options(index))), "attention options");
            context.requirePrecision(options.precision());
            if (options.returnWeights()) throw new IllegalArgumentException("Single-stream attention cannot return weights");
            context.checkBiasOverride(index, options.bias());
            return bindChild(context, value, index, Attention.self(context.name(index), value.descriptor(), options),
                    false, references, "");
        }, "SelfAttention");
    }

    /**
     * Appends attention from the current query activation to named key/value runtime inputs.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderCrossAttention0"}
     * @param heads positive attention-head count; the query feature width must divide evenly by this count
     * @param key cross-attention key descriptor or declared runtime key-input name; key/value time and batch must agree
     * @param value replacement option field; the method description specifies its shape, range and effect
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder crossAttention(int heads, String key, String value) {
        return crossAttention(heads, key, value, UnaryOperator.identity());
    }

    /**
     * Appends attention from the current query activation to named key/value runtime inputs.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderCrossAttention1"}
     * @param heads positive attention-head count; the query feature width must divide evenly by this count
     * @param key cross-attention key descriptor or declared runtime key-input name; key/value time and batch must agree
     * @param value replacement option field; the method description specifies its shape, range and effect
     * @param configure immutable-options transformation applied to defaults seeded from the enclosing builder; precision must remain unchanged
     * @param masks declared BOOL runtime input names in the configured block mask order; true means valid or allowed
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder crossAttention(int heads, String key, String value,
                                       UnaryOperator<Attention.Options> configure, String... masks) {
        Objects.requireNonNull(configure, "configure");
        String[] references = prependInputs(new String[]{key, value}, masks);
        return append((context, current, index) -> {
            Attention.Options options = Objects.requireNonNull(configure.apply(Attention.Options.defaults(
                    heads, context.policy, context.stepSeed(index)).initialization(context.options(index))), "attention options");
            context.requirePrecision(options.precision());
            if (options.returnWeights()) throw new IllegalArgumentException("Single-stream attention cannot return weights");
            context.checkBiasOverride(index, options.bias());
            Model child = Attention.cross(context.name(index), current.descriptor(),
                    context.namedDescriptor(references[0]), context.namedDescriptor(references[1]), options);
            return bindChild(context, current, index, child, false, references, "");
        }, "CrossAttention");
    }

    /**
     * Selects or constructs a position-wise GELU/SwiGLU MLP returning to the original feature width.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderFeedForward0"}
     * @param hiddenSize positive recurrent/MLP hidden width, distinct from input or output sequence length
     * @param activation hidden nonlinearity: GELU uses one projection, SWIGLU adds an independent SiLU gate projection
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder feedForward(long hiddenSize, FeedForward.Activation activation) {
        Objects.requireNonNull(activation, "activation");
        return feedForward(hiddenSize, options -> options.activation(activation));
    }

    /**
     * Selects or constructs a position-wise GELU/SwiGLU MLP returning to the original feature width.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderFeedForward1"}
     * @param hiddenSize positive recurrent/MLP hidden width, distinct from input or output sequence length
     * @param configure immutable-options transformation applied to defaults seeded from the enclosing builder; precision must remain unchanged
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder feedForward(long hiddenSize, UnaryOperator<FeedForward.Options> configure) {
        Objects.requireNonNull(configure, "configure");
        return append((context, value, index) -> {
            FeedForward.Options options = Objects.requireNonNull(configure.apply(FeedForward.Options.defaults(
                    hiddenSize, context.policy, context.stepSeed(index)).initialization(context.options(index))), "feed-forward options");
            context.requirePrecision(options.precision());
            context.checkBiasOverride(index, options.bias());
            return bindChild(context, value, index, FeedForward.create(context.name(index), value.descriptor(), options),
                    false, new String[0], "");
        }, "FeedForward");
    }

    /**
     * Constructs a pre-normalized self-attention and MLP residual encoder with optional causal/padding masks.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderTransformerEncoder0"}
     * @param heads positive attention-head count; the query feature width must divide evenly by this count
     * @param ff explicit long configuration for this declared boundary
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder transformerEncoder(int heads, long ff) {
        return transformerEncoder(heads, ff, UnaryOperator.identity());
    }

    /**
     * Constructs a pre-normalized self-attention and MLP residual encoder with optional causal/padding masks.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderTransformerEncoder1"}
     * @param heads positive attention-head count; the query feature width must divide evenly by this count
     * @param ff explicit long configuration for this declared boundary
     * @param configure immutable-options transformation applied to defaults seeded from the enclosing builder; precision must remain unchanged
     * @param masks declared BOOL runtime input names in the configured block mask order; true means valid or allowed
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder transformerEncoder(int heads, long ff,
                                           UnaryOperator<TransformerEncoder.Options> configure, String... masks) {
        Objects.requireNonNull(configure, "configure");
        String[] references = inputNames(masks);
        return append((context, value, index) -> {
            TransformerEncoder.Options options = Objects.requireNonNull(configure.apply(TransformerEncoder.Options.defaults(
                    heads, ff, context.policy, context.stepSeed(index)).initialization(context.options(index))), "encoder options");
            context.requirePrecision(options.precision());
            return bindChild(context, value, index, TransformerEncoder.create(context.name(index), value.descriptor(), options),
                    false, references, "");
        }, "TransformerEncoder");
    }

    /**
     * Constructs an always-causal pre-normalized decoder, optionally with a separate noncausal memory cross-attention branch.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderTransformerDecoder0"}
     * @param heads positive attention-head count; the query feature width must divide evenly by this count
     * @param ff explicit long configuration for this declared boundary
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder transformerDecoder(int heads, long ff) {
        return transformerDecoder(heads, ff, UnaryOperator.identity());
    }

    /**
     * Constructs an always-causal pre-normalized decoder, optionally with a separate noncausal memory cross-attention branch.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderTransformerDecoder1"}
     * @param heads positive attention-head count; the query feature width must divide evenly by this count
     * @param ff explicit long configuration for this declared boundary
     * @param configure immutable-options transformation applied to defaults seeded from the enclosing builder; precision must remain unchanged
     * @param masks declared BOOL runtime input names in the configured block mask order; true means valid or allowed
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder transformerDecoder(int heads, long ff,
                                           UnaryOperator<TransformerDecoder.Options> configure, String... masks) {
        return decoder(heads, ff, null, configure, inputNames(masks));
    }

    /**
     * Constructs an always-causal pre-normalized decoder, optionally with a separate noncausal memory cross-attention branch.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderTransformerDecoder2"}
     * @param heads positive attention-head count; the query feature width must divide evenly by this count
     * @param ff explicit long configuration for this declared boundary
     * @param memory encoder-memory descriptor or runtime input name, with the same batch and independent memory time/feature widths
     * @param configure immutable-options transformation applied to defaults seeded from the enclosing builder; precision must remain unchanged
     * @param masks declared BOOL runtime input names in the configured block mask order; true means valid or allowed
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder transformerDecoder(int heads, long ff, String memory,
                                           UnaryOperator<TransformerDecoder.Options> configure, String... masks) {
        return decoder(heads, ff, Objects.requireNonNull(memory, "memory"), configure, inputNames(masks));
    }

    private ModelBuilder decoder(int heads, long ff, String memory,
                                  UnaryOperator<TransformerDecoder.Options> configure, String[] masks) {
        Objects.requireNonNull(configure, "configure");
        String[] references = memory == null ? masks : prependInputs(new String[]{memory}, masks);
        return append((context, value, index) -> {
            TransformerDecoder.Options options = Objects.requireNonNull(configure.apply(TransformerDecoder.Options.defaults(
                    heads, ff, context.policy, context.stepSeed(index)).initialization(context.options(index))), "decoder options");
            context.requirePrecision(options.precision());
            Model child = memory == null ? TransformerDecoder.create(context.name(index), value.descriptor(), options)
                    : TransformerDecoder.create(context.name(index), value.descriptor(), context.namedDescriptor(memory), options);
            return bindChild(context, value, index, child, false, references, "");
        }, "TransformerDecoder");
    }

    /**
     * Adds a learned [maxLength,features] table lookup to feature-last sequence activations.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderLearnedPositions0"}
     * @param maxLength positive learned-position table row capacity; positions are checked against it rather than clipped
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder learnedPositions(long maxLength) { return learnedPositions(maxLength, null, null); }

    /**
     * Adds a learned [maxLength,features] table lookup to feature-last sequence activations.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderLearnedPositions1"}
     * @param maxLength positive learned-position table row capacity; positions are checked against it rather than clipped
     * @param mask mask convention or declared validity input name; true entries mean allowed attention or valid rows
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder learnedPositions(long maxLength, String mask) { return learnedPositions(maxLength, null, mask); }

    /**
     * Adds a learned [maxLength,features] table lookup to feature-last sequence activations.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderLearnedPositions2"}
     * @param maxLength positive learned-position table row capacity; positions are checked against it rather than clipped
     * @param positions explicit integer [batch,time] rotary positions, or declared optional position-input name; offsets may be negative for rotation
     * @param mask mask convention or declared validity input name; true entries mean allowed attention or valid rows
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder learnedPositions(long maxLength, String positions, String mask) {
        String[] references = optionalInputs(positions, mask);
        return append((context, value, index) -> {
            String name = context.name(index);
            context.checkBiasOverride(index, false);
            return bindChild(context, value, index,
                    Positions.learned(name, value.descriptor(), maxLength, positions != null, mask != null,
                            context.policy, context.options(index)), false, references, "");
        }, "LearnedPositions");
    }

    /**
     * Creates parameter-free adjacent-pair rotation for [batch,heads,time,depth] activations.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderRotaryPositions0"}
     * @param base finite positive adjacent-pair rotary frequency base; positions multiply inverse frequencies derived from it
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder rotaryPositions(double base) { return rotaryPositions(base, null, null); }

    /**
     * Creates parameter-free adjacent-pair rotation for [batch,heads,time,depth] activations.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderRotaryPositions1"}
     * @param base finite positive adjacent-pair rotary frequency base; positions multiply inverse frequencies derived from it
     * @param positions explicit integer [batch,time] rotary positions, or declared optional position-input name; offsets may be negative for rotation
     * @param mask mask convention or declared validity input name; true entries mean allowed attention or valid rows
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder rotaryPositions(double base, String positions, String mask) {
        String[] references = optionalInputs(positions, mask);
        return append((context, value, index) -> bindChild(context, value, index,
                Positions.rotaryModel(context.name(index), value.descriptor(), positions != null, mask != null,
                        base, context.policy), false, references, ""), "RotaryPositions");
    }

    private static String[] optionalInputs(String positions, String mask) {
        return inputNames(positions == null ? mask == null ? new String[0] : new String[]{mask}
                : mask == null ? new String[]{positions} : new String[]{positions, mask});
    }

    private static String[] prependInputs(String[] leading, String[] trailing) {
        Objects.requireNonNull(trailing, "auxiliaryInputs");
        String[] names = new String[leading.length + trailing.length];
        System.arraycopy(leading, 0, names, 0, leading.length);
        System.arraycopy(trailing, 0, names, leading.length, trailing.length);
        return inputNames(names);
    }

    private static String[] inputNames(String[] inputs) {
        String[] names = Objects.requireNonNull(inputs, "auxiliaryInputs").clone();
        for (String name : names) StateEntry.validateName(Objects.requireNonNull(name, "input name"));
        return names;
    }

    /**
     * Appends custom/branched composition with explicit named state. Reusing a canonical binding
     * shares its one identity; conflicting names/identities fail. The callback receives only this
     * step's immutable bindings. Values remain explicit: call initialState with supplied bytes.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderThen4"}
     * @param schema complete canonical state declarations with role, logical dtype and shape for each entry
     * @param stateInputs canonical name to distinct matching symbolic input-leaf identities; aliases and undeclared captures are rejected
     * @param transform pure {@code BiFunction<Tensor, Map<String, Tensor>, Tensor>} receiving the current activation and this step's immutable declared bindings; captured input leaves must be declared
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder then(StateSchema schema, Map<String, Tensor> stateInputs,
                             BiFunction<Tensor, Map<String, Tensor>, Tensor> transform) {
        return custom(schema, stateInputs, Map.of(), transform);
    }

    /**
     * Appends pure symbolic composition or imports a child with explicit state/auxiliary boundaries.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderThen5"}
     * @param schema complete canonical state declarations with role, logical dtype and shape for each entry
     * @param stateInputs canonical name to distinct matching symbolic input-leaf identities; aliases and undeclared captures are rejected
     * @param initialState explicit initial hidden-state source or exact-schema detached snapshot, as selected by the overload
     * @param transform pure {@code BiFunction<Tensor, Map<String, Tensor>, Tensor>} receiving the current activation and this step's immutable declared bindings; captured input leaves must be declared
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder then(StateSchema schema, Map<String, Tensor> stateInputs,
                             StateSnapshot initialState,
                             BiFunction<Tensor, Map<String, Tensor>, Tensor> transform) {
        if (!schema.equals(initialState.schema())) throw new IllegalArgumentException("Initial schema mismatch");
        return custom(schema, stateInputs, Model.snapshotInitializers(initialState), transform);
    }

    private ModelBuilder custom(StateSchema schema, Map<String, Tensor> stateInputs,
                                 Map<String, Model.Initialization> initializers,
                                 BiFunction<Tensor, Map<String, Tensor>, Tensor> transform) {
        Map<String, Tensor> bindings = Model.canonicalBindings(schema, stateInputs);
        Objects.requireNonNull(transform, "transform");
        return append((context, value, index) -> {
            var roles = new LinkedHashMap<String, String>();
            for (StateEntry entry : schema.entries()) {
                var local = entry.name();
                roles.put(local, context.bind(entry, bindings.get(local), initializers.get(local)));
            }
            context.authoredStep = (author, previous, layer, prototypeOutput) -> {
                var prototypeInputs = new ArrayList<Tensor>(bindings.size() + 1);
                prototypeInputs.add(value);
                prototypeInputs.addAll(bindings.values());
                author.retainClosed(prototypeInputs, List.of(prototypeOutput));
                var trialInputs = prototypeInputs.stream().map(port -> Tensor.input(port.descriptor())).toList();
                Function<List<Tensor>, Tensor> trace = ports -> traceStatefulCallback(transform, bindings, ports);
                Tensor trial = ModelAuthoring.traceCallback(layer.name(), () -> trace.apply(trialInputs));
                ModelAuthoring.verifyTrace(layer.name(), prototypeInputs, List.of(prototypeOutput), trialInputs, List.of(trial));
                CallbackAliases.verify(trialInputs, List.of(),
                        aliased -> ModelAuthoring.traceCallback(layer.name(), () -> trace.apply(aliased)));
                var actuals = new IdentityHashMap<Tensor, Tensor>();
                actuals.put(trialInputs.getFirst(), previous);
                int port = 1;
                for (String slot : roles.values()) actuals.put(trialInputs.get(port++), author.state(slot));
                Tensor output = author.alias(TensorExpressions.substitute(List.of(trial), actuals).getFirst());
                return new ModelAuthoring.Applied(output, author.opaque(layer, output, roles));
            };
            return (previous, lengths, inputs, mode, updates) -> {
                Map<String, Tensor> state = bindings;
                if (!bindings.isEmpty() && !updates.isEmpty()) {
                    var current = new LinkedHashMap<>(bindings);
                    current.replaceAll((name, original) -> updates.getOrDefault(roles.get(name), original));
                    state = Collections.unmodifiableMap(current);
                }
                Tensor output = transform.apply(previous.value(), state);
                return new Result(Objects.requireNonNull(output, "step output"), null);
            };
        }, "Transform");
    }

    private static Tensor traceStatefulCallback(BiFunction<Tensor, Map<String, Tensor>, Tensor> transform,
                                                Map<String, Tensor> bindings, List<Tensor> ports) {
        if (bindings.isEmpty())
            return CallbackProvenance.requireUnobserved(ports, List.of(), () -> transform.apply(ports.getFirst(), Map.of()));
        var formals = new LinkedHashMap<String, Tensor>();
        var closedState = new IdentityHashMap<Tensor, Tensor>();
        int port = 1;
        for (var entry : bindings.entrySet()) {
            var formal = ports.get(port++);
            formals.put(entry.getKey(), formal);
            closedState.put(entry.getValue(), formal);
        }
        Tensor result = CallbackProvenance.requireUnobserved(ports, List.of(),
                () -> transform.apply(ports.getFirst(), Collections.unmodifiableMap(formals)));
        return TensorExpressions.substitute(List.of(result), closedState).getFirst();
    }

    /**
     * NCW, unit stride/dilation/groups, no padding, zero bias.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderConv1d0"}
     * @param outChannels positive output-channel count, divisible by the convolution group count
     * @param kernelWidth positive spatial window extent along width; kernel-only pooling uses this as its stride
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder conv1d(long outChannels, long kernelWidth) {
        return conv1d(outChannels, kernelWidth, Conv1dAttrs.defaults());
    }

    /**
     * Returns immutable declared neural-network metadata without executing tensor expressions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderConv1d1"}
     * @param outChannels positive output-channel count, divisible by the convolution group count
     * @param kernelWidth positive spatial window extent along width; kernel-only pooling uses this as its stride
     * @param attrs explicit channel-first spatial kernel/stride/padding/dilation configuration; convolution attributes also specify groups
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder conv1d(long outChannels, long kernelWidth, Conv1dAttrs attrs) {
        return conv1d(outChannels, kernelWidth, attrs, true);
    }

    /**
     * Returns immutable declared neural-network metadata without executing tensor expressions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderConv1d2"}
     * @param outChannels positive output-channel count, divisible by the convolution group count
     * @param kernelWidth positive spatial window extent along width; kernel-only pooling uses this as its stride
     * @param attrs explicit channel-first spatial kernel/stride/padding/dilation configuration; convolution attributes also specify groups
     * @param bias whether to declare and add trainable affine biases; false omits their state entries
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder conv1d(long outChannels, long kernelWidth, Conv1dAttrs attrs, boolean bias) {
        Objects.requireNonNull(attrs, "attrs");
        var geometry = new LinkedHashMap<String, String>();
        convolutionAxis(geometry, "", attrs.stride(), attrs.padding(), attrs.dilation());
        return convolution(outChannels, new long[]{kernelWidth}, attrs.groups(), bias, false,
                geometry, (current, weight, offset) -> offset == null
                        ? current.conv1d(weight, attrs) : current.conv1d(weight, offset, attrs));
    }

    /**
     * NCHW, unit stride/dilation/groups, no padding, zero bias.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderConv2d0"}
     * @param outChannels positive output-channel count, divisible by the convolution group count
     * @param kernelHeight positive spatial window extent along height; kernel-only pooling uses this as its stride
     * @param kernelWidth positive spatial window extent along width; kernel-only pooling uses this as its stride
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder conv2d(long outChannels, long kernelHeight, long kernelWidth) {
        return conv2d(outChannels, kernelHeight, kernelWidth, Conv2dAttrs.defaults());
    }

    /**
     * Returns immutable declared neural-network metadata without executing tensor expressions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderConv2d1"}
     * @param outChannels positive output-channel count, divisible by the convolution group count
     * @param kernelHeight positive spatial window extent along height; kernel-only pooling uses this as its stride
     * @param kernelWidth positive spatial window extent along width; kernel-only pooling uses this as its stride
     * @param attrs explicit channel-first spatial kernel/stride/padding/dilation configuration; convolution attributes also specify groups
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder conv2d(long outChannels, long kernelHeight, long kernelWidth, Conv2dAttrs attrs) {
        return conv2d(outChannels, kernelHeight, kernelWidth, attrs, true);
    }

    /**
     * Returns immutable declared neural-network metadata without executing tensor expressions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderConv2d2"}
     * @param outChannels positive output-channel count, divisible by the convolution group count
     * @param kernelHeight positive spatial window extent along height; kernel-only pooling uses this as its stride
     * @param kernelWidth positive spatial window extent along width; kernel-only pooling uses this as its stride
     * @param attrs explicit channel-first spatial kernel/stride/padding/dilation configuration; convolution attributes also specify groups
     * @param bias whether to declare and add trainable affine biases; false omits their state entries
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder conv2d(long outChannels, long kernelHeight, long kernelWidth,
                               Conv2dAttrs attrs, boolean bias) {
        Objects.requireNonNull(attrs, "attrs");
        var geometry = new LinkedHashMap<String, String>();
        convolutionAxis(geometry, "Height", attrs.strideHeight(), attrs.paddingHeight(), attrs.dilationHeight());
        convolutionAxis(geometry, "Width", attrs.strideWidth(), attrs.paddingWidth(), attrs.dilationWidth());
        return convolution(outChannels, new long[]{kernelHeight, kernelWidth}, attrs.groups(), bias, false,
                geometry, (current, weight, offset) -> offset == null
                        ? current.conv2d(weight, attrs) : current.conv2d(weight, offset, attrs));
    }

    /**
     * NCDHW, unit stride/dilation/groups, no padding, zero bias.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderConv3d0"}
     * @param outChannels positive output-channel count, divisible by the convolution group count
     * @param kernelDepth positive spatial window extent along depth; kernel-only pooling uses this as its stride
     * @param kernelHeight positive spatial window extent along height; kernel-only pooling uses this as its stride
     * @param kernelWidth positive spatial window extent along width; kernel-only pooling uses this as its stride
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder conv3d(long outChannels, long kernelDepth, long kernelHeight, long kernelWidth) {
        return conv3d(outChannels, kernelDepth, kernelHeight, kernelWidth, Conv3dAttrs.defaults());
    }

    /**
     * Returns immutable declared neural-network metadata without executing tensor expressions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderConv3d1"}
     * @param outChannels positive output-channel count, divisible by the convolution group count
     * @param kernelDepth positive spatial window extent along depth; kernel-only pooling uses this as its stride
     * @param kernelHeight positive spatial window extent along height; kernel-only pooling uses this as its stride
     * @param kernelWidth positive spatial window extent along width; kernel-only pooling uses this as its stride
     * @param attrs explicit channel-first spatial kernel/stride/padding/dilation configuration; convolution attributes also specify groups
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder conv3d(long outChannels, long kernelDepth, long kernelHeight, long kernelWidth,
                               Conv3dAttrs attrs) {
        return conv3d(outChannels, kernelDepth, kernelHeight, kernelWidth, attrs, true);
    }

    /**
     * Returns immutable declared neural-network metadata without executing tensor expressions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderConv3d2"}
     * @param outChannels positive output-channel count, divisible by the convolution group count
     * @param kernelDepth positive spatial window extent along depth; kernel-only pooling uses this as its stride
     * @param kernelHeight positive spatial window extent along height; kernel-only pooling uses this as its stride
     * @param kernelWidth positive spatial window extent along width; kernel-only pooling uses this as its stride
     * @param attrs explicit channel-first spatial kernel/stride/padding/dilation configuration; convolution attributes also specify groups
     * @param bias whether to declare and add trainable affine biases; false omits their state entries
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder conv3d(long outChannels, long kernelDepth, long kernelHeight, long kernelWidth,
                               Conv3dAttrs attrs, boolean bias) {
        Objects.requireNonNull(attrs, "attrs");
        var geometry = new LinkedHashMap<String, String>();
        convolutionAxis(geometry, "Depth", attrs.strideDepth(), attrs.paddingDepth(), attrs.dilationDepth());
        convolutionAxis(geometry, "Height", attrs.strideHeight(), attrs.paddingHeight(), attrs.dilationHeight());
        convolutionAxis(geometry, "Width", attrs.strideWidth(), attrs.paddingWidth(), attrs.dilationWidth());
        return convolution(outChannels, new long[]{kernelDepth, kernelHeight, kernelWidth}, attrs.groups(), bias, false,
                geometry, (current, weight, offset) -> offset == null
                        ? current.conv3d(weight, attrs) : current.conv3d(weight, offset, attrs));
    }

    /**
     * Appends channel-first transposed convolution with automatic weights
     * {@code [Cin, Cout/groups, kernel...]}, and bias of shape {@code [Cout]} if enabled.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="transposedConvolution"}
     * @param outChannels positive output-channel count divisible by the number of groups
     * @param geometry one axis descriptor per spatial dimension, with positive kernel extents,
     *                 stride, dilation, padding, groups and the optional bias flag
     * @return this builder
     * @throws IllegalArgumentException if channels or kernels cannot define the parameter shape
     */
    public ModelBuilder convTranspose(long outChannels, TransposedConvolution geometry) {
        Objects.requireNonNull(geometry, "geometry");
        var axes = geometry.axes();
        long[] kernel = new long[axes.size()];
        var attributes = new LinkedHashMap<String, String>();
        attributes.put("padding", geometry.padding().name());
        for (int index = 0; index < axes.size(); index++) {
            var axis = axes.get(index);
            kernel[index] = axis.kernel();
            String prefix = "axis." + index + ".";
            attributes.put(prefix + "kernel", Long.toString(axis.kernel()));
            attributes.put(prefix + "stride", Long.toString(axis.stride()));
            attributes.put(prefix + "dilation", Long.toString(axis.dilation()));
            attributes.put(prefix + "before", Long.toString(axis.before()));
            attributes.put(prefix + "after", Long.toString(axis.after()));
            attributes.put(prefix + "outputPadding", Long.toString(axis.outputPadding()));
            attributes.put(prefix + "outputSize", Long.toString(axis.outputSize()));
        }
        return convolution(outChannels, kernel, geometry.groups(), geometry.bias(), true, attributes,
                (current, weight, offset) -> offset == null
                        ? TransposedConvolutionOps.convTranspose(current, weight, geometry)
                        : TransposedConvolutionOps.convTranspose(current, weight, offset, geometry));
    }

    private static void convolutionAxis(Map<String, String> geometry, String suffix,
                                        long stride, long padding, long dilation) {
        geometry.put("stride" + suffix, Long.toString(stride));
        geometry.put("padding" + suffix, Long.toString(padding));
        geometry.put("dilation" + suffix, Long.toString(dilation));
    }

    private ModelBuilder convolution(long outChannels, long[] kernel, long groups, boolean bias, boolean transposed,
                                     Map<String, String> geometry, ParameterOperation operation) {
        positive(outChannels, "outChannels");
        for (long size : kernel) positive(size, "kernel extent");
        if (outChannels % groups != 0) throw new IllegalArgumentException("outChannels must be divisible by groups");
        return append((context, value, index) -> {
            context.attributes.putAll(geometry);
            context.attributes.put("groups", Long.toString(groups));
            context.attributes.put("outChannels", Long.toString(outChannels));
            context.attributes.put("bias", Boolean.toString(bias));
            if (!transposed) {
                var axes = List.of("kernelDepth", "kernelHeight", "kernelWidth");
                for (int axis = 0; axis < kernel.length; axis++)
                    context.attributes.put(axes.get(axes.size() - kernel.length + axis), Long.toString(kernel[axis]));
            }
            if (value.descriptor().shape().rank() != kernel.length + 2) {
                throw new IllegalArgumentException("convolution input rank mismatch");
            }
            long inChannels = extent(value, 1);
            var options = context.options(index, bias);
            var weights = ConvolutionWeights.declare(context.name(index), inChannels, outChannels, kernel,
                    groups, transposed, bias, options, context::parameter);
            var attributes = new LinkedHashMap<>(context.attributes);
            attributes.putAll(AuthoredLinear.convolutionRecipes(options, bias, weights.fanIn(), weights.fanOut()));
            return bindParameters(context, weights.weight(), weights.bias(), attributes, true, true, operation);
        }, transposed ? "ConvTranspose" : "Conv" + kernel.length + "d");
    }

    /**
     * Returns immutable declared neural-network metadata without executing tensor expressions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderMaxPool1d0"}
     * @param kernelWidth positive spatial window extent along width; kernel-only pooling uses this as its stride
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder maxPool1d(long kernelWidth) {
        return maxPool1d(new MaxPool1dAttrs(kernelWidth, kernelWidth, 0, 1, false));
    }

    /**
     * Returns immutable declared neural-network metadata without executing tensor expressions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderMaxPool1d1"}
     * @param attrs explicit channel-first spatial kernel/stride/padding/dilation configuration; convolution attributes also specify groups
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder maxPool1d(MaxPool1dAttrs attrs) {
        Objects.requireNonNull(attrs, "attrs");
        return windowPooling(WindowPooling.of(attrs));
    }

    /**
     * Returns immutable declared neural-network metadata without executing tensor expressions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderMaxPool2d0"}
     * @param kernelHeight positive spatial window extent along height; kernel-only pooling uses this as its stride
     * @param kernelWidth positive spatial window extent along width; kernel-only pooling uses this as its stride
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder maxPool2d(long kernelHeight, long kernelWidth) {
        return maxPool2d(new MaxPool2dAttrs(kernelHeight, kernelWidth,
                kernelHeight, kernelWidth, 0, 0, 1, 1, false));
    }

    /**
     * Returns immutable declared neural-network metadata without executing tensor expressions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderMaxPool2d1"}
     * @param attrs explicit channel-first spatial kernel/stride/padding/dilation configuration; convolution attributes also specify groups
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder maxPool2d(MaxPool2dAttrs attrs) {
        Objects.requireNonNull(attrs, "attrs");
        return windowPooling(WindowPooling.of(attrs));
    }

    /**
     * Returns immutable declared neural-network metadata without executing tensor expressions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderMaxPool3d0"}
     * @param kernelDepth positive spatial window extent along depth; kernel-only pooling uses this as its stride
     * @param kernelHeight positive spatial window extent along height; kernel-only pooling uses this as its stride
     * @param kernelWidth positive spatial window extent along width; kernel-only pooling uses this as its stride
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder maxPool3d(long kernelDepth, long kernelHeight, long kernelWidth) {
        return maxPool3d(new MaxPool3dAttrs(kernelDepth, kernelHeight, kernelWidth,
                kernelDepth, kernelHeight, kernelWidth, 0, 0, 0, 1, 1, 1, false));
    }

    /**
     * Returns immutable declared neural-network metadata without executing tensor expressions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderMaxPool3d1"}
     * @param attrs explicit channel-first spatial kernel/stride/padding/dilation configuration; convolution attributes also specify groups
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder maxPool3d(MaxPool3dAttrs attrs) {
        Objects.requireNonNull(attrs, "attrs");
        return windowPooling(WindowPooling.of(attrs));
    }

    /**
     * Returns immutable declared neural-network metadata without executing tensor expressions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderAveragePool1d0"}
     * @param kernelWidth positive spatial window extent along width; kernel-only pooling uses this as its stride
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder averagePool1d(long kernelWidth) {
        return averagePool1d(new AveragePool1dAttrs(kernelWidth, kernelWidth, 0, 1, false));
    }

    /**
     * Returns immutable declared neural-network metadata without executing tensor expressions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderAveragePool1d1"}
     * @param attrs explicit channel-first spatial kernel/stride/padding/dilation configuration; convolution attributes also specify groups
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder averagePool1d(AveragePool1dAttrs attrs) {
        Objects.requireNonNull(attrs, "attrs");
        return windowPooling(WindowPooling.of(attrs));
    }

    /**
     * Returns immutable declared neural-network metadata without executing tensor expressions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderAveragePool2d0"}
     * @param kernelHeight positive spatial window extent along height; kernel-only pooling uses this as its stride
     * @param kernelWidth positive spatial window extent along width; kernel-only pooling uses this as its stride
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder averagePool2d(long kernelHeight, long kernelWidth) {
        return averagePool2d(new AveragePool2dAttrs(kernelHeight, kernelWidth,
                kernelHeight, kernelWidth, 0, 0, 1, 1, false));
    }

    /**
     * Returns immutable declared neural-network metadata without executing tensor expressions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderAveragePool2d1"}
     * @param attrs explicit channel-first spatial kernel/stride/padding/dilation configuration; convolution attributes also specify groups
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder averagePool2d(AveragePool2dAttrs attrs) {
        Objects.requireNonNull(attrs, "attrs");
        return windowPooling(WindowPooling.of(attrs));
    }

    /**
     * Returns immutable declared neural-network metadata without executing tensor expressions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderAveragePool3d0"}
     * @param kernelDepth positive spatial window extent along depth; kernel-only pooling uses this as its stride
     * @param kernelHeight positive spatial window extent along height; kernel-only pooling uses this as its stride
     * @param kernelWidth positive spatial window extent along width; kernel-only pooling uses this as its stride
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder averagePool3d(long kernelDepth, long kernelHeight, long kernelWidth) {
        return averagePool3d(new AveragePool3dAttrs(kernelDepth, kernelHeight, kernelWidth,
                kernelDepth, kernelHeight, kernelWidth, 0, 0, 0, 1, 1, 1, false));
    }

    /**
     * Returns immutable declared neural-network metadata without executing tensor expressions.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderAveragePool3d1"}
     * @param attrs explicit channel-first spatial kernel/stride/padding/dilation configuration; convolution attributes also specify groups
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder averagePool3d(AveragePool3dAttrs attrs) {
        Objects.requireNonNull(attrs, "attrs");
        return windowPooling(WindowPooling.of(attrs));
    }

    /**
     * Preserves axis zero; [T,B,H] becomes [T,B*H], not [B,T*H].
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderFlatten0"}
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder flatten() {
        return authoredTransform("Flatten", input -> {
            if (input.descriptor().shape().rank() < 2) throw new IllegalArgumentException("flatten requires rank >= 2");
            return TransformOps.flattenRange(input, 1, -1);
        }, flattenAxes(1, -1), true);
    }

    /**
     * All-valid zero-state forward tanh RNN, dense [T,B,H] output.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderRnn0"}
     * @param hiddenSize positive recurrent/MLP hidden width, distinct from input or output sequence length
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder rnn(long hiddenSize) { return rnn(new RecurrentOptions(hiddenSize, SequenceLengths.FULL)); }
    /**
     * All-valid zero-state forward reset-after GRU, dense [T,B,H] output.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderGru0"}
     * @param hiddenSize positive recurrent/MLP hidden width, distinct from input or output sequence length
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder gru(long hiddenSize) { return gru(new RecurrentOptions(hiddenSize, SequenceLengths.FULL)); }
    /**
     * All-valid zero-hidden/zero-cell forward LSTM, dense [T,B,H] output.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderLstm0"}
     * @param hiddenSize positive recurrent/MLP hidden width, distinct from input or output sequence length
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder lstm(long hiddenSize) { return lstm(new RecurrentOptions(hiddenSize, SequenceLengths.FULL)); }
    /**
     * Constructs tanh RNN over time-major [time,batch,features] inputs; the default hidden-size overload starts from zeros.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderRnn1"}
     * @param options hidden width, traversal direction, initial state and source of valid prefix lengths; INPUT appends a hidden [B,H] runtime argument in parameter dtype
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder rnn(RecurrentOptions options) { return recurrent(1, options); }
    /**
     * Constructs reset-after GRU with packed reset/update/candidate gates over time-major [time,batch,features] inputs; the default hidden-size overload starts from zeros.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderGru1"}
     * @param options hidden width, traversal direction, initial state and source of valid prefix lengths; INPUT appends a hidden [B,H] runtime argument in parameter dtype
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder gru(RecurrentOptions options) { return recurrent(3, options); }
    /**
     * Constructs LSTM with packed input/forget/candidate/output gates over time-major [time,batch,features] inputs; the default hidden-size overload starts from zeros.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderLstm1"}
     * @param options hidden width, traversal direction, initial state and source of valid prefix lengths; INPUT appends hidden then cell [B,H] runtime arguments in parameter dtype
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder lstm(RecurrentOptions options) { return recurrent(4, options); }

    private ModelBuilder recurrent(int gates, RecurrentOptions options) {
        Objects.requireNonNull(options, "options");
        long hiddenSize = options.hiddenSize();
        boolean lengthAware = options.lengths() == SequenceLengths.SHARED_INPUT;
        return append((context, value, index) -> {
            context.attributes.put("hiddenSize", Long.toString(hiddenSize));
            context.attributes.put("direction", options.direction().name());
            context.attributes.put("initialState", options.initialState().name());
            context.attributes.put("lengthAware", Boolean.toString(lengthAware));
            if (value.descriptor().shape().rank() != 3) throw new IllegalArgumentException("recurrent requires TBF rank three");
            long time = extent(value, 0), batch = extent(value, 1), features = extent(value, 2);
            if (lengthAware) context.scanGeometry(time, batch);
            DataType stateType = context.policy.parameterType();
            String name = context.name(index);
            var initialization = context.options(index);
            var weights = RecurrentWeights.declare(name, features, hiddenSize, gates, initialization, context::parameter);
            AuthoredLinear.exportRecurrentRecipes(name, initialization, context.attributes);
            TensorDescriptor initialDescriptor = new TensorDescriptor(stateType, Shape.of(batch, hiddenSize));
            int hiddenInput = options.initialState() == RecurrentInitialState.INPUT
                    ? context.recurrentInput(initialDescriptor, context.name(index) + "/initialHidden") : -1;
            int cellInput = hiddenInput >= 0 && gates == 4
                    ? context.recurrentInput(initialDescriptor, context.name(index) + "/initialCell") : -1;
            return (previous, lengths, inputs, mode, updates) -> {
                Tensor actualLengths = lengthAware ? Objects.requireNonNull(lengths, "lengths")
                        : Tensor.full(Shape.of(batch), ScalarValue.int64(time));
                Tensor hidden = hiddenInput >= 0 ? inputs.get(hiddenInput)
                        : Tensor.full(initialDescriptor.shape(), ScalarValue.zero(stateType));
                Tensor cell = null;
                if (gates == 4) {
                    cell = cellInput >= 0 ? inputs.get(cellInput)
                            : Tensor.full(initialDescriptor.shape(), ScalarValue.zero(stateType));
                }
                var result = weights.scan(previous.value(), actualLengths, hidden, cell, options.direction());
                return new Result(result.getFirst(), result.get(1), gates == 4 ? result.get(2) : null);
            };
        }, (gates == 1 ? "RNN" : gates == 3 ? "GRU" : "LSTM") + (lengthAware ? "Scan" : ""), options.lengths());
    }

    /**
     * Selects the final hidden state [B,H] of the immediately preceding RNN, GRU or LSTM in either length mode.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderFinalHidden0"}
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder finalHidden() {
        requireInput();
        if (recipes.isEmpty() || recipes.getLast().recurrentLengths() == null) {
            throw new IllegalStateException("finalHidden must immediately follow an RNN, GRU or LSTM");
        }
        return append((context, value, index) -> (previous, lengths, inputs, mode, updates) ->
                new Result(Objects.requireNonNull(previous.finalHidden(), "finalHidden"), null), "FinalHidden");
    }

    /**
     * Dense time selection [T,B,H] -> [B,H]; deliberately ignores runtime lengths.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderLastTimeStep0"}
     * @return this caller-coordinated builder for subsequent configuration
     */
    public ModelBuilder lastTimeStep() {
        return transform("LastTimeStep", value -> {
            if (value.descriptor().shape().rank() != 3) throw new IllegalArgumentException("lastTimeStep requires TBF rank three");
            extent(value, 0);
            return value.select(0, -1);
        });
    }

    /**
     * Snapshots the current recipe into a fresh symbolic model. Length-aware recurrent steps share one
     * INT64[batch] input after the features. Initialization and device execution remain explicit.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilderBuild0"}
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public Model build() {
        requireInput();
        requireClosedFork();
        if (pendingName != null) throw new IllegalStateException("Named step has not been appended: " + pendingName);
        List<Recipe> snapshot = List.copyOf(recipes);
        if (snapshot.isEmpty()) throw new IllegalStateException("at least one step is required");
        boolean withLengths = snapshot.stream().anyMatch(Recipe::usesSharedLengths);
        PrecisionPolicy policy = precision == null ? defaultPrecision(input.dataType()) : precision;
        boolean prepare = !exactInput;
        if (prepare && input.dataType() == DataType.FLOAT64 && policy.parameterType() != DataType.FLOAT64) {
            throw new IllegalArgumentException("Model will not implicitly narrow FLOAT64 input");
        }
        TensorDescriptor descriptor = input;
        Autocast scope = switch (policy) {
            case MIXED_FLOAT16, MIXED_BFLOAT16 -> Autocast.to(policy.computeType());
            default -> Autocast.disabled();
        };
        Tensor prototype = Tensor.input(descriptor);
        Context context = new Context(policy, seed, prototype, withLengths, snapshot, weights, biases,
                Map.copyOf(layerWeights), Map.copyOf(layerBiases), new LinkedHashMap<>(auxiliaryInputs));
        BoundComposition composition = scope.call(() -> {
            var bound = new ArrayList<Step>();
            var trace = new ArrayList<AuthoredTrace>();
            Tensor prepared = prepare ? prepareInput(prototype, policy) : prototype;
            Result current = new Result(prepared, null);
            for (int index = 0; index < snapshot.size(); index++) {
                Recipe recipe = snapshot.get(index);
                context.layerStates.clear();
                context.attributes.clear();
                context.nestedLayers.clear();
                context.nestedStructure = null;
                context.authoredStep = null;
                Result previous = current;
                TensorDescriptor stepInput = current.value().descriptor();
                int previousInputs = context.runtimeInputs.size();
                Step step = recipe.factory().bind(context, current.value(), index);
                bound.add(step);
                current = step.apply(current, context.lengths, context.runtimeInputs, ForwardMode.INFERENCE, Map.of());
                List<Tensor> separateInputs = List.of();
                if (context.nestedLayers.isEmpty()) {
                    var descriptors = new ArrayList<TensorDescriptor>();
                    descriptors.add(stepInput);
                    if (recipe.usesSharedLengths() || context.attributes.containsKey("input/1")
                            || previousInputs < context.runtimeInputs.size()) {
                        var sides = new ArrayList<Tensor>();
                        if (recipe.usesSharedLengths()) sides.add(context.lengths);
                        for (int port = 1; context.attributes.containsKey("input/" + port); port++)
                            sides.add(context.runtimeInputs.get(context.namedInput(context.attributes.get("input/" + port))));
                        sides.addAll(context.runtimeInputs.subList(previousInputs, context.runtimeInputs.size()));
                        for (Tensor side : sides) descriptors.add(side.descriptor());
                        separateInputs = sides;
                    }
                    LayerInfo layer = new LayerInfo(context.name(index), recipe.kind(), descriptors,
                            List.of(current.value().descriptor()), List.copyOf(context.layerStates));
                    context.layers.add(layer);
                    context.structures.add(new ModelStructure(layer, List.of(), context.attributes));
                } else {
                    context.layers.addAll(context.nestedLayers);
                    context.structures.add(Objects.requireNonNull(context.nestedStructure, "Missing block structure"));
                }
                var structure = context.structures.getLast();
                trace.add(new AuthoredTrace(previous, current, structure.layer(), recipe.kind(), structure.attributes(),
                        context.authoredStep, separateInputs));
            }
            return new BoundComposition(List.copyOf(bound), current.value(), prepared, trace);
        });
        List<Step> steps = composition.steps();
        if (!context.usedWeightOverrides.containsAll(layerWeights.keySet())
                || !context.usedBiasOverrides.containsAll(layerBiases.keySet()))
            throw new IllegalArgumentException("Named initializer overrides require a matching built-in parameterized layer");
        StateSchema schema = new StateSchema(context.state.entries());
        if (suppliedInitialState != null) {
            for (StateEntry entry : suppliedInitialState.schema().entries()) {
                if (!schema.entry(entry.name()).equals(entry)) throw new IllegalArgumentException("Initial state declaration mismatch: " + entry.name());
            }
            context.state.overrideInitializations(Model.snapshotInitializers(suppliedInitialState));
        }
        List<Tensor> prototypes = List.copyOf(context.runtimeInputs);
        List<TensorDescriptor> boundary = prototypes.stream().map(Tensor::descriptor).toList();
        Model model = new Model(policy, boundary, schema, context.state.bindings(), context.state.initializations(), (values, state, mode) -> {
            Result current = new Result(prepare ? prepareInput(values.getFirst(), policy) : values.getFirst(), null);
            Tensor lengths = withLengths ? values.get(1) : null;
            Map<String, Tensor> updates = mode == ForwardMode.TRAINING ? new LinkedHashMap<>() : Map.of();
            for (Step step : steps) current = step.apply(current, lengths, values, mode, updates);
            return new ForwardResult(List.of(current.value()), updates);
        }, prototypes, ForwardResult.of(composition.output()), context.layers, context.state.trainableParameters(schema));
        LayerInfo root = new LayerInfo("model", "Sequential", boundary, model.outputDescriptors(),
                schema.entries().stream().map(StateEntry::name).toList());
        var attributes = new LinkedHashMap<String, String>();
        attributes.put("precision", policy.name());
        if (exactInput) attributes.put("exactInput", "true");
        context.namedInputs.forEach((name, port) -> attributes.put("inputName/" + port, name));
        Model inspected = model.withInspection(context.layers, new ModelStructure(root, context.structures, attributes));
        if (LegacyModelTrace.javaOnly()) return inspected;
        var supplied = new HashSet<String>();
        if (suppliedInitialState != null)
            for (var entry : suppliedInitialState.schema().entries()) supplied.add(entry.name());
        try {
            return scope.call(() -> withAuthoredSource(inspected, composition, prototypes, context, root, prepare, supplied));
        } catch (IllegalArgumentException | UnsupportedOperationException unsupported) {
            // The ordinary Java composition above is already valid for its declared boundary.
            // A callback or legacy operation that cannot be replayed is not an authored source.
            return inspected;
        }
    }

    private static Model withAuthoredSource(Model model, BoundComposition composition, List<Tensor> inputs,
                                            Context context, LayerInfo root, boolean prepare, Set<String> supplied) {
        var author = new ModelAuthoring(model.stateInputs());
        var uses = new ArrayList<ModelAuthoring.Use>();
        Result previous = new Result(composition.prepared(), null);
        for (var step : composition.trace()) {
            if (step.kind().equals("FinalHidden")) {
                Tensor hidden = Objects.requireNonNull(previous.finalHidden(), "finalHidden");
                Tensor output = author.alias(hidden);
                var layer = step.layer();
                var selection = new LayerInfo(layer.name(), layer.kind(), List.of(hidden.descriptor()), layer.outputs(), List.of());
                uses.add(ModelAuthoring.Use.leaf(selection, output, List.of()));
                previous = new Result(output, null);
                continue;
            }
            if (step.authored() != null) {
                var applied = step.authored().apply(author, previous.value(), step.layer(), step.after().value());
                previous = new Result(applied.output(), null);
                uses.add(applied.use());
                continue;
            }
            var replacements = new IdentityHashMap<Tensor, Tensor>();
            bindTemplateOperand(replacements, step.layer(), step.before().value(), previous.value());
            if (step.before().finalHidden() != null)
                bindTemplateOperand(replacements, step.layer(), step.before().finalHidden(), previous.finalHidden());
            for (Tensor side : step.separateInputs())
                bindTemplateOperand(replacements, step.layer(), side, side);
            for (String name : step.layer().stateNames())
                bindTemplateOperand(replacements, step.layer(), model.stateInputs().get(name), author.state(name));
            var result = step.after();
            var template = result.finalCell() != null ? List.of(result.value(), result.finalHidden(), result.finalCell())
                    : result.finalHidden() != null ? List.of(result.value(), result.finalHidden()) : List.of(result.value());
            var outputs = TensorExpressions.substitute(template, replacements);
            Tensor output = outputs.getFirst();
            if (outputs.size() > 1) {
                uses.add(author.recurrentUse(step.layer(), step.attributes(), outputs));
            } else if (step.kind().equals("identity")) {
                output = author.alias(output);
                uses.add(new ModelAuthoring.Use(step.layer(), UUID.randomUUID(), output, List.of(), List.of(), step.attributes()));
            } else if (step.kind().equals("LastTimeStep")) {
                uses.add(ModelAuthoring.Use.leaf(step.layer(), output, List.of()));
            } else {
                uses.add(new ModelAuthoring.Use(step.layer(), null, null, List.of(), List.of()));
            }
            previous = new Result(output, outputs.size() > 1 ? outputs.get(1) : null);
        }
        var ports = new ArrayList<Model.DataInput>(inputs.size());
        var reserved = new HashSet<>(context.namedInputs.keySet());
        var names = new String[inputs.size()];
        context.namedInputs.forEach((name, port) -> names[port] = name);
        for (int i = 0; i < inputs.size(); i++) {
            String name = names[i];
            if (name == null) {
                String base = i == 0 ? "input" : inputs.get(i) == context.lengths ? "lengths" : context.recurrentInputs.get(i);
                if (base == null) base = "input/" + i;
                name = base;
                for (int suffix = 1; !reserved.add(name); suffix++) name = base + "/" + suffix;
            }
            ports.add(new Model.DataInput(name, i, i == 0 && prepare
                    ? Model.InputPolicy.MODEL_PRECISION : Model.InputPolicy.EXACT));
        }
        var hierarchy = new ModelAuthoring.Use(root, UUID.randomUUID(), null, List.of(), uses);
        return author.capture(model, inputs, ports, previous.value(), hierarchy, supplied);
    }

    private static void bindTemplateOperand(Map<Tensor, Tensor> bindings, LayerInfo layer, Tensor prototype, Tensor actual) {
        Tensor prior = bindings.putIfAbsent(prototype, actual);
        if (prior != null && prior != actual)
            throw new IllegalArgumentException("Aliased prototype operands need independent bindings at " + layer.name());
    }

    private ModelBuilder append(Factory factory, String kind) {
        return append(factory, kind, null);
    }

    private ModelBuilder append(Factory factory, String kind, SequenceLengths recurrentLengths) {
        requireInput();
        requireClosedFork();
        String name = pendingName == null ? "layers/" + recipes.size() : pendingName;
        if (!recipeNames.add(name)) throw new IllegalArgumentException("Duplicate layer name: " + name);
        recipes.add(new Recipe(factory, pendingName, kind, recurrentLengths));
        pendingName = null;
        return this;
    }

    private void requireInput() {
        if (input == null) throw new IllegalStateException("declare input before steps/build");
    }

    private static Map<String, String> normalizationOptions(Context context, String prefix, long seed,
                                                            boolean batch, Initializer bias) {
        var options = new LinkedHashMap<>(context.attributes);
        options.putAll(AuthoredLinear.normalizationRecipes(prefix, batch, bias, seed));
        return options;
    }

    private static Step bindNormalization(Context context, String prefix, NormalizationState.Parameters affine,
                                          Map<String, String> options, ParameterOperation operation) {
        var precision = context.policy;
        context.authoredStep = (author, input, layer, prototypeOutput) -> {
            var inlet = author.dataInlet(layer, input);
            var output = operation.apply(inlet.result(), author.state(prefix + "/scale"),
                    affine.bias() == null ? null : author.state(prefix + "/bias"));
            return new ModelAuthoring.Applied(output,
                    author.normalizationUse(layer, inlet, output, prefix, affine.bias() == null, false, options, precision));
        };
        return unary(input -> operation.apply(input, affine.scale(), affine.bias()));
    }

    private static Step bindParameters(Context context, Tensor weight, Tensor bias, Map<String, String> options,
                                       boolean owns, boolean explicitInlet, ParameterOperation operation) {
        String weightSlot = context.state.canonicalName(weight);
        String biasSlot = bias == null ? null : context.state.canonicalName(bias);
        var attributes = Map.copyOf(options);
        context.authoredStep = (author, previous, layer, prototypeOutput) -> {
            var inlet = explicitInlet ? author.dataInlet(layer, previous) : null;
            var input = inlet == null ? previous : inlet.result();
            var output = operation.apply(input, author.state(weightSlot), biasSlot == null ? null : author.state(biasSlot));
            var use = author.parameterUse(layer, output, weightSlot, biasSlot, attributes, owns, inlet);
            return new ModelAuthoring.Applied(output, use);
        };
        return (previous, lengths, inputs, mode, updates) -> {
            if (updates.isEmpty()) return new Result(operation.apply(previous.value(), weight, bias), null);
            return new Result(operation.apply(previous.value(), updates.getOrDefault(weightSlot, weight),
                    biasSlot == null ? null : updates.getOrDefault(biasSlot, bias)), null);
        };
    }

    @FunctionalInterface
    private interface ParameterOperation { Tensor apply(Tensor input, Tensor weight, Tensor bias); }

    private static Tensor affine(Tensor input, Tensor weight, Tensor bias) {
        return bias == null ? input.linear(weight) : input.linear(weight, bias);
    }

    private static Step unary(UnaryOperator<Tensor> operation) {
        return (previous, lengths, inputs, mode, updates) ->
                new Result(Objects.requireNonNull(operation.apply(previous.value()), "step output"), null);
    }

    private static Tensor prepareInput(Tensor value, PrecisionPolicy policy) {
        DataType type = value.descriptor().dataType();
        if (type == DataType.INT32 || type == DataType.INT64) return value;
        return switch (policy) {
            case MIXED_FLOAT16, MIXED_BFLOAT16 -> value;
            default -> cast(value, policy.parameterType());
        };
    }

    private static Tensor cast(Tensor value, DataType type) {
        return value.descriptor().dataType() == type ? value : value.cast(type);
    }

    private static PrecisionPolicy defaultPrecision(DataType type) {
        return switch (type) {
            case FLOAT32, INT32, INT64, BOOL, FLOAT8_E4M3, FLOAT8_E5M2 -> PrecisionPolicy.FLOAT32;
            case FLOAT64 -> PrecisionPolicy.FLOAT64;
            case FLOAT16 -> PrecisionPolicy.FLOAT16;
            case BFLOAT16 -> PrecisionPolicy.BFLOAT16;
        };
    }

    private static void validateLeaf(Tensor value, int rank, String name) {
        Objects.requireNonNull(value, name);
        if (value.provenance().isPresent() || value.descriptor().shape().rank() != rank
                || !value.descriptor().shape().isFullyStatic() || !value.descriptor().dataType().isFloating()) {
            throw new IllegalArgumentException(name + " must be a static floating input leaf of rank " + rank);
        }
        for (int axis = 0; axis < rank; axis++) positive(extent(value, axis), name + " extent");
    }

    private static long extent(Tensor value, int axis) {
        if (!(value.descriptor().shape().dimension(axis) instanceof StaticDimension dimension)) {
            throw new IllegalArgumentException("recipe requires static extents");
        }
        positive(dimension.size(), "recipe extent");
        return dimension.size();
    }

    private static void positive(long value, String name) {
        if (value <= 0) throw new IllegalArgumentException(name + " must be positive: " + value);
    }

    private record Result(Tensor value, Tensor finalHidden, Tensor finalCell) {
        Result(Tensor value, Tensor finalHidden) { this(value, finalHidden, null); }
    }
    private record BoundComposition(List<Step> steps, Tensor output, Tensor prepared, List<AuthoredTrace> trace) {}
    private record AuthoredTrace(Result before, Result after, LayerInfo layer, String kind, Map<String, String> attributes,
                                 AuthoredStep authored, List<Tensor> separateInputs) {}
    @FunctionalInterface private interface AuthoredStep {
        ModelAuthoring.Applied apply(ModelAuthoring author, Tensor previous, LayerInfo layer, Tensor prototypeOutput);
    }
    private record Recipe(Factory factory, String name, String kind, SequenceLengths recurrentLengths) {
        boolean usesSharedLengths() { return recurrentLengths == SequenceLengths.SHARED_INPUT; }
    }
    @FunctionalInterface private interface Factory { Step bind(Context context, Tensor value, int index); }
    @FunctionalInterface private interface Step {
        Result apply(Result previous, Tensor lengths, List<Tensor> inputs, ForwardMode mode, Map<String, Tensor> updates);
    }

    private static final class Context {
        final PrecisionPolicy policy;
        final long seed;
        final LayerState state;
        final List<Tensor> runtimeInputs = new ArrayList<>();
        final Map<String, Integer> namedInputs = new LinkedHashMap<>();
        Map<Integer, String> recurrentInputs = Map.of();
        Tensor lengths;
        long time = -1;
        long batch = -1;
        final List<Recipe> recipes;
        final WeightInitializer weights;
        final Initializer biases;
        final Map<String, WeightInitializer> layerWeights;
        final Map<String, Initializer> layerBiases;
        final Set<String> usedWeightOverrides = new HashSet<>();
        final Set<String> usedBiasOverrides = new HashSet<>();
        final Set<String> layerStates = new LinkedHashSet<>();
        final Map<String, String> attributes = new LinkedHashMap<>();
        final List<LayerInfo> layers = new ArrayList<>();
        final List<LayerInfo> nestedLayers = new ArrayList<>();
        final List<ModelStructure> structures = new ArrayList<>();
        ModelStructure nestedStructure;
        AuthoredStep authoredStep;

        Context(PrecisionPolicy policy, long seed, Tensor features, boolean withLengths,
                List<Recipe> recipes, WeightInitializer weights, Initializer biases,
                Map<String, WeightInitializer> layerWeights, Map<String, Initializer> layerBiases,
                Map<String, TensorDescriptor> auxiliaryInputs) {
            this.policy = policy;
            this.seed = seed;
            this.state = new LayerState(policy);
            this.recipes = recipes;
            this.weights = weights;
            this.biases = biases;
            this.layerWeights = layerWeights;
            this.layerBiases = layerBiases;
            runtimeInputs.add(features);
            if (withLengths) runtimeInputs.add(null); // Filled when the first scan establishes geometry.
            auxiliaryInputs.forEach((name, descriptor) -> namedInputs.put(name, runtimeInput(descriptor)));
        }

        String name(int index) {
            String name = recipes.get(index).name();
            return name == null ? "layers/" + index : name;
        }

        int namedInput(String name) {
            Integer index = namedInputs.get(name);
            if (index == null) throw new IllegalArgumentException("Unknown runtime input: " + name);
            return index;
        }

        TensorDescriptor namedDescriptor(String name) {
            return runtimeInputs.get(namedInput(name)).descriptor();
        }

        void requirePrecision(PrecisionPolicy precision) {
            if (precision != policy) throw new IllegalArgumentException("Configured layer precision must match final model precision");
        }

        void checkBiasOverride(int index, boolean hasBias) {
            if (!hasBias && layerBiases.containsKey(name(index)))
                throw new IllegalArgumentException(recipes.get(index).kind() + " layer '" + name(index)
                        + "' has no bias parameter");
        }

        InitializationOptions options(int index) {
            return options(index, true);
        }

        InitializationOptions options(int index, boolean hasBias) {
            String name = name(index);
            WeightInitializer selectedWeights = layerWeights.get(name);
            Initializer selectedBiases = hasBias ? layerBiases.get(name) : null;
            if (selectedWeights != null) usedWeightOverrides.add(name);
            if (selectedBiases != null) usedBiasOverrides.add(name);
            return new InitializationOptions(stepSeed(index), selectedWeights == null ? weights : selectedWeights,
                    selectedBiases == null ? biases : selectedBiases);
        }

        Initializer bias(int index) {
            String name = name(index);
            Initializer initializer = layerBiases.get(name);
            if (initializer != null) usedBiasOverrides.add(name);
            return initializer == null ? biases : initializer;
        }

        long stepSeed(int index) {
            String name = recipes.get(index).name();
            if (name == null) return seed + STEP_SEED * index;
            return NamedSeed.derive(name, seed);
        }

        int runtimeInput(TensorDescriptor descriptor) {
            int index = runtimeInputs.size();
            runtimeInputs.add(Tensor.input(descriptor));
            return index;
        }

        int recurrentInput(TensorDescriptor descriptor, String name) {
            int index = runtimeInput(descriptor);
            if (recurrentInputs.isEmpty()) recurrentInputs = new HashMap<>();
            recurrentInputs.put(index, name);
            return index;
        }

        Tensor parameter(String name, Shape shape, StateInitializer initializer, int step, int lane) {
            return parameter(name, shape, initializer, stepSeed(step) + lane);
        }

        Tensor parameter(String name, Shape shape, StateInitializer initializer, long seed) {
            return state(name, StateRole.PARAMETER, policy.parameterType(), shape, initializer, seed);
        }

        Tensor buffer(String name, Shape shape, StateInitializer initializer, long seed) {
            return state(name, StateRole.BUFFER, policy.parameterType(), shape, initializer, seed);
        }

        Tensor state(String name, StateRole role, DataType type, Shape shape,
                     StateInitializer initializer, long seed) {
            StateEntry entry = new StateEntry(name, role, new TensorDescriptor(type, shape));
            Tensor value = Tensor.input(entry.descriptor());
            bind(entry, value, new Model.Initialization(initializer, seed));
            return value;
        }

        void supplied(String name, Tensor value) {
            if (value.descriptor().dataType() != policy.parameterType()) {
                throw new IllegalArgumentException("Supplied state must match the final precision policy's parameter type");
            }
            bind(new StateEntry(name, StateRole.PARAMETER, value.descriptor()), value, null);
        }

        String bind(StateEntry entry, Tensor value, Model.Initialization initializer) {
            var canonical = state.bind(entry, value, initializer);
            layerStates.add(canonical);
            return canonical;
        }

        void scanGeometry(long nextTime, long nextBatch) {
            if (lengths == null) {
                time = nextTime; batch = nextBatch;
                lengths = Tensor.input(DataType.INT64, Shape.of(batch));
                runtimeInputs.set(1, lengths);
            } else if (time != nextTime || batch != nextBatch) {
                throw new IllegalArgumentException("Later scans must preserve exact time and batch extents");
            }
        }
    }
}
