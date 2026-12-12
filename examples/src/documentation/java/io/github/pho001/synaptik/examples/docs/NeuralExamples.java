package io.github.pho001.synaptik.examples.docs;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.layers.*;
import io.github.pho001.synaptik.nn.model.*;
import io.github.pho001.synaptik.state.*;
import io.github.pho001.synaptik.tensor.*;
import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.dtype.*;
import io.github.pho001.synaptik.tensor.operation.RecurrentDirection;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.operation.*;
import io.github.pho001.synaptik.tensor.ops.ChannelNormalizationOps;
import io.github.pho001.synaptik.tensor.ops.TransformerOps;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.lang.foreign.ValueLayout;
import java.util.List;
import java.util.Map;

/** Shared, backend-independent NN documentation fragments and real detached-state assertions. */
public final class NeuralExamples {
    private NeuralExamples() {}

    public static Model modelLifecycle() {
        // @start region="modelLifecycle"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3).seed(7)
                .named("dense").linear(4).relu().build();
        StateSnapshot initial = model.initialState(); // detached F32 weight[4,3], bias[4]=0
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(2, 3)); // symbolic input; no bytes
        Tensor y = model.forward(x); // symbolic F32[2,4], relu(x @ weight.T + bias)
        Tensor dWeight = Autograd.grad(y.sum(), model.stateInputs().get("dense/weight"));
        // dWeight: F32[4,3]; neither forward nor differentiation changes initial.
        // @end region="modelLifecycle"
        return model;
    }

    public static void linearDeclaration() {
        // @start region="linearDeclaration"
        Linear layer = new Linear("projection", 3, 2, true, PrecisionPolicy.FLOAT32);
        Map<String, Tensor> bindings = layer.stateInputs(); // projection/weight[2,3], projection/bias[2]
        byte[] weight = ByteBuffer.allocate(6 * Float.BYTES).order(ByteOrder.nativeOrder())
                .putFloat(1).putFloat(0).putFloat(0).putFloat(0).putFloat(1).putFloat(1).array();
        byte[] bias = ByteBuffer.allocate(2 * Float.BYTES).order(ByteOrder.nativeOrder())
                .putFloat(1).putFloat(-1).array();
        StateSnapshot initial = StateSnapshot.of(layer.schema(),
                Map.of("projection/weight", weight, "projection/bias", bias)); // actual detached values
        Tensor x = Tensor.full(Shape.of(1, 3), ScalarValue.float32(2)); // [2,2,2]
        Tensor y = layer.forward(x); // symbolic F32[1,2], still references the declared parameter leaves
        Tensor bound = TensorExpressions.substitute(List.of(y), Map.of(
                bindings.get("projection/weight"), Tensor.stack(0,
                        Tensor.stack(0, Tensor.scalar(ScalarValue.float32(1)), Tensor.scalar(ScalarValue.float32(0)), Tensor.scalar(ScalarValue.float32(0))),
                        Tensor.stack(0, Tensor.scalar(ScalarValue.float32(0)), Tensor.scalar(ScalarValue.float32(1)), Tensor.scalar(ScalarValue.float32(1)))),
                bindings.get("projection/bias"), Tensor.stack(0,
                        Tensor.scalar(ScalarValue.float32(1)), Tensor.scalar(ScalarValue.float32(-1))))).getFirst();
        // bound explicitly substitutes those same numerical values: mathematically [3,3].
        // For execution with external state feeds, bind initial.data(name) to bindings.get(name).
        // Neither forward nor substitution implicitly reads initial, uploads it, or executes the graph.
        // @end region="linearDeclaration"
    }

    public static void spatialLayers() {
        // @start region="spatialLayers"
        Model image = Model.builder().input(DataType.FLOAT32, 2, 1, 8, 8)
                .weights(Initializers.kaimingReluNormal()).conv2d(4, 3, 3).relu()
                .maxPool2d(2, 2).averagePool2d(2, 2).flatten().linear(2).build();
        StateSnapshot initial = image.initialState(); // conv weight F32[4,1,3,3], bias[4]=0
        // Shapes: [2,1,8,8] -> [2,4,6,6] -> [2,4,3,3] -> [2,4,1,1] -> [2,4] -> [2,2].
        // conv1d/3d and maxPool/averagePool1d/3d use the corresponding channel-first layouts.
        // @end region="spatialLayers"
    }

    public static void transposedConvolution() {
        // @start region="transposedConvolution"
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8, 8));
        var axis = new SpatialOperation.TransposedConvolution.Axis(2, 1, 1, 1, 1, -1, 3);
        var geometry = new SpatialOperation.TransposedConvolution(
                List.of(axis, axis), SpatialOperation.PoolPadding.EXPLICIT, 2, true);
        Model decoder = Model.builder().input(input).named("up").convTranspose(6, geometry).build();
        StateSnapshot initial = decoder.initialState(); // up/weight[4,3,3,3], up/bias[6]=0
        Tensor y = decoder.forward(Tensor.input(input)); // symbolic F32[2,6,16,16]

        var policy = PrecisionPolicy.FLOAT32;
        Model layer = Layers.convTranspose("up", input, 6, geometry, policy);
        var options = new Layers.Options(7, Initializers.kaimingReluUniform(), Initializers.zeros());
        Model initializedLayer = Layers.convTranspose("up", input, 6, geometry, policy, options);
        // @end region="transposedConvolution"
    }

    public static Model normalizationModes() {
        // @start region="normalizationModes"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .named("norm").batchNorm(-1, .1, 1e-5).named("drop").dropout(.25).seed(19).build();
        StateSnapshot initial = model.initialState(); // scale[3]=1, bias/mean[3]=0, variance[3]=1
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2)); // all values 2
        ForwardResult training = model.forward(x, ForwardMode.TRAINING); // F32[2,3]
        // Next mean=.2, next variance=.9; dropout advances drop/rng, all as expressions.
        ForwardResult inference = model.forward(x, ForwardMode.INFERENCE); // no updates
        // Inference uses supplied running state, not the uncommitted training result.
        // @end region="normalizationModes"
        return model;
    }

    public static Model embeddingTable() {
        // @start region="embeddingTable"
        EmbeddingWeights weights = EmbeddingWeights.copyOf(3, 2, new float[]{1,2,3,4,5,6});
        TensorDescriptor ids = new TensorDescriptor(DataType.INT64, Shape.of(1, 2));
        Model embedding = Layers.embedding("tokens", ids).pretrained(weights)
                .precision(PrecisionPolicy.FLOAT32).trainable(false).build();
        StateSnapshot initial = embedding.initialState(); // tokens/weight F32[3,2], rows [1,2],[3,4],[5,6]
        Tensor result = embedding.forward(Tensor.input(ids)); // F32[1,2,2]; IDs [2,0] would give [[5,6],[1,2]]
        // Frozen means omitted from default optimizer selection; state remains a parameter.
        // @end region="embeddingTable"
        return embedding;
    }

    public static void recurrentLayers() {
        // @start region="recurrentLayers"
        RecurrentOptions options = new RecurrentOptions(4, RecurrentDirection.REVERSE, RecurrentInitialState.INPUT);
        Model sequence = Model.builder().input(DataType.FLOAT32, 5, 2, 3)
                .named("sequence").gruScan(options).finalHidden().buildWithLengths();
        StateSnapshot initial = sequence.initialState(); // inputWeight[12,3], hiddenWeight[12,4], bias[12]=0
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(5, 2, 3));
        Tensor lengths = Tensor.full(Shape.of(2), ScalarValue.int64(3)); // both valid prefixes have length 3
        Tensor h0 = Tensor.full(Shape.of(2, 4), ScalarValue.float32(0));
        Tensor last = sequence.forward(List.of(x, lengths, h0)).getFirst(); // F32[2,4], after reverse traversal
        // rnn/rnnScan use one gate; lstm/lstmScan add a cell input and four packed gates.
        // @end region="recurrentLayers"
    }

    public static void attentionBlock() {
        // @start region="attentionBlock"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 5, 8));
        Attention.Options options = Attention.Options.defaults(2, PrecisionPolicy.FLOAT32, 3)
                .mask(Attention.Mask.PADDING).causal(true).returnWeights(true);
        Model attention = Attention.self("attention", input, options);
        StateSnapshot initial = attention.initialState(); // four weight[8,8] projections and bias[8]=0
        Tensor x = Tensor.input(input);
        Tensor valid = Tensor.full(Shape.of(2, 5), ScalarValue.bool(true));
        List<Tensor> outputs = attention.forward(List.of(x, valid));
        // outputs: F32[2,5,8], probabilities F32[2,2,5,5]; future keys are disallowed.
        // @end region="attentionBlock"
    }

    public static void feedForwardBlock() {
        // @start region="feedForwardBlock"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 5, 8));
        FeedForward.Options options = FeedForward.Options.defaults(16, PrecisionPolicy.FLOAT32, 3)
                .activation(FeedForward.Activation.SWIGLU).bias(false).dropout(.1);
        Model block = FeedForward.create("ff", input, options);
        StateSnapshot initial = block.initialState(); // value/gate[16,8], output[8,16], RNG[2]
        ForwardResult result = block.forward(Tensor.input(input), ForwardMode.TRAINING);
        // F32[2,5,8] -> hidden[2,5,16] -> F32[2,5,8], with explicit ffHiddenRng update.
        // @end region="feedForwardBlock"
    }

    public static void transformerBlocks() {
        // @start region="transformerBlocks"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 5, 8));
        Model encoder = TransformerEncoder.create("encoder", input,
                TransformerEncoder.Options.defaults(2, 16, PrecisionPolicy.FLOAT32, 4)
                        .normalization(TransformerNormalization.RMS_NORM).rotary(true));
        Model decoder = TransformerDecoder.create("decoder", input, input,
                TransformerDecoder.Options.defaults(2, 16, PrecisionPolicy.FLOAT32, 5));
        StateSnapshot encoderState = encoder.initialState();
        StateSnapshot decoderState = decoder.initialState(); // independent self/cross attention and MLP state
        Tensor encoded = encoder.forward(Tensor.input(input)); // F32[2,5,8]
        Tensor decoded = decoder.forward(List.of(Tensor.input(input), encoded)).getFirst(); // F32[2,5,8]
        // Decoder self attention is causal; cross attention reads the full encoder memory.
        // @end region="transformerBlocks"
    }

    public static void positionLayers() {
        // @start region="positionLayers"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 5, 8));
        Model absolute = Positions.learned("position", input, 32, PrecisionPolicy.FLOAT32, 6);
        StateSnapshot initial = absolute.initialState(); // position/weight F32[32,8]
        Tensor shifted = absolute.forward(Tensor.input(input)); // F32[2,5,8], adds table rows 0..4
        Tensor heads = Tensor.full(Shape.of(2, 2, 5, 4), ScalarValue.float32(1));
        Tensor positions = Tensor.full(Shape.of(2, 5), ScalarValue.int64(0));
        Tensor rotated = Positions.rotary(heads, positions, 10000); // F32[2,2,5,4], exactly identity mathematically
        Tensor rotatedTensor = TransformerOps.rotary(heads, positions, 10000); // same rotation through the tensor API
        // @end region="positionLayers"
    }

    public static void rotatePairs() {
        // @start region="rotatePairs"
        Tensor input = Tensor.full(Shape.of(2, 4), ScalarValue.float32(2)); // two rows, two pairs per row
        Tensor cosine = Tensor.full(Shape.of(2), ScalarValue.float32(0));
        Tensor sine = Tensor.full(Shape.of(2), ScalarValue.float32(1)); // broadcast over rows
        Tensor rotated = TransformerOps.rotatePairs(input, cosine, sine, TransformerOps.RotaryPairing.INTERLEAVED);
        // Symbolic F32[2,4]; each row represents [-2, 2, -2, 2].
        // @end region="rotatePairs"
    }

    public static void structuredBlocks() {
        // @start region="structuredBlocks"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        Model increment = Model.builder().input(input).then(x -> x.add(ScalarValue.float32(1))).build();
        Model repeated = Layers.repeat("three", 3, increment);
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2)); // all 2
        Tensor y = repeated.forward(x); // F32[2,3], mathematically all 5; static shared repetition
        Model selected = Layers.conditional("choose", values -> values.getFirst().sum()
                .greaterThan(Tensor.full(Shape.scalar(), ScalarValue.float32(0))), increment, repeated);
        Tensor chosen = selected.forward(x); // F32[2,3], mathematically all 3; only selected branch executes
        // @end region="structuredBlocks"
    }

    public static void initializationRecipes() {
        // @start region="initializationRecipes"
        Model model = Model.builder().input(DataType.FLOAT32, 1, 3).named("known")
                .weights((fanIn, fanOut) -> Initializers.constant(2)).biases(Initializers.constant(-1))
                .linear(2).seed(11).build();
        StateSnapshot initial = model.initialState(); // weight F32[2,3] all 2; bias F32[2] all -1
        Tensor symbolic = Initializers.glorotNormal(3, 2).initialize(Shape.of(2, 3), DataType.FLOAT32, 11);
        // Symbolic N(0, 2/(3+2)) samples, not host data; host and graph RNG are independently deterministic.
        // @end region="initializationRecipes"
    }

    public static void precisionPolicies() {
        // @start region="precisionPolicies"
        Model mixed = Model.builder().input(DataType.FLOAT32, 2, 3)
                .precision(PrecisionPolicy.MIXED_BFLOAT16).linear(4).build();
        StateSnapshot initial = mixed.initialState(); // canonical weight F32[4,3], bias F32[4]=0
        Tensor y = mixed.forward(Tensor.input(DataType.FLOAT32, Shape.of(2, 3))); // BF16[2,4]
        Tensor loss = y.cast(DataType.FLOAT32).sum(); // explicitly F32 scalar loss
        Tensor gradient = Autograd.grad(loss, mixed.stateInputs().get("layers/0/weight")); // F32[4,3]
        // @end region="precisionPolicies"
    }

    public static Model customLayer() {
        // @start region="customLayer"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        Tensor gain = Tensor.input(DataType.FLOAT32, Shape.of(3)); // declaration, no data
        StateEntry entry = new StateEntry("gain/scale", StateRole.PARAMETER, gain.descriptor());
        StateSchema schema = new StateSchema(List.of(entry));
        Model model = Model.define(PrecisionPolicy.FLOAT32, List.of(input), schema, Map.of(entry.name(), gain),
                Map.of(entry.name(), new Model.Initialization(Initializers.ones(), 0)),
                (values, state, mode) -> ForwardResult.of(values.getFirst().mul(state.get(entry.name()))));
        StateSnapshot initial = model.initialState(); // F32[3] = [1,1,1]
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2));
        Tensor y = model.forward(x); // F32[2,3]; with initial state, all values are 2
        Tensor dg = Autograd.grad(y.sum(), gain); // F32[3]; mathematically [4,4,4]
        // @end region="customLayer"
        return model;
    }

    public static void normalizationFamilies() {
        // @start region="normalizationFamilies"
        Model norm = Model.builder().input(DataType.FLOAT32, 2, 3, 4)
                .named("layer").layerNorm(Shape.of(4), 1e-5)
                .named("rms").rmsNorm(Shape.of(3, 4), 1e-5).build();
        StateSnapshot initial = norm.initialState(); // layer/scale[4]=1, bias[4]=0, rms/scale[3,4]=1
        Tensor x = Tensor.full(Shape.of(2, 3, 4), ScalarValue.float32(2));
        Tensor y = norm.forward(x); // F32[2,3,4]; LayerNorm of a constant group is zero
        // The next RMSNorm therefore also produces zero; no running-statistic updates exist.
        // @end region="normalizationFamilies"
    }

    public static void channelNormalization() {
        // @start region="channelNormalization"
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 3));
        var policy = PrecisionPolicy.FLOAT32;
        Model grouped = Layers.groupNorm("group", input, 2, 1e-5, policy);
        Model perChannel = Layers.instanceNorm("instance", input, 1e-5, policy);
        var biasHalf = new Layers.Options(7, Initializers.glorotUniform(), Initializers.constant(.5));
        Model shiftedGroup = Layers.groupNorm("group", input, 2, 1e-5, policy, biasHalf);
        Model shiftedInstance = Layers.instanceNorm("instance", input, 1e-5, policy, biasHalf);
        StateSnapshot initial = shiftedInstance.initialState(); // instance/scale[4]=1, instance/bias[4]=.5
        Tensor x = Tensor.full(input.shape(), ScalarValue.float32(0));
        Tensor y = shiftedInstance.forward(x); // symbolic F32[2,4,3]; all values are .5 with initial state

        Model defaultEpsilon = Model.builder().input(input).groupNorm(2).instanceNorm().build();
        Model explicitEpsilon = Model.builder().input(input).groupNorm(2, 1e-4).instanceNorm(1e-4).build();
        // @end region="channelNormalization"
    }

    public static void groupNormRawMoments() {
        // @start region="groupNormRawMoments"
        var channel = Shape.of(1, 1, 1);
        Tensor x = Tensor.concat(1, Tensor.full(channel, ScalarValue.float32(9999)),
                Tensor.full(channel, ScalarValue.float32(10001)));
        Tensor scale = Tensor.full(Shape.of(2), ScalarValue.float32(1));
        Tensor bias = Tensor.full(Shape.of(2), ScalarValue.float32(0));
        Tensor y = ChannelNormalizationOps.groupNormRawMoments(x, scale, bias, 1, 1f, DataType.FLOAT32);
        // Symbolic F32[1,2,1]: raw moments round to zero variance here, so y represents [-1, 1].
        // @end region="groupNormRawMoments"
    }

    public static void recurrentCells() {
        // @start region="recurrentCells"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        Model cell = Layers.lstmCell("cell", input, 4, PrecisionPolicy.FLOAT32, 8);
        StateSnapshot initial = cell.initialState(); // inputWeight[16,3], hiddenWeight[16,4], bias[16]=0
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(0));
        Tensor h = Tensor.full(Shape.of(2, 4), ScalarValue.float32(0));
        Tensor c = Tensor.full(Shape.of(2, 4), ScalarValue.float32(0));
        List<Tensor> next = cell.forward(List.of(x, h, c)); // (h,c), each F32[2,4], initially zero
        TensorDescriptor sequence = new TensorDescriptor(DataType.FLOAT32, Shape.of(5, 2, 3));
        Model bidirectional = Layers.bidirectionalLstm("both", sequence, 4, RecurrentInitialState.INPUT,
                true, PrecisionPolicy.FLOAT32, Layers.Options.defaults(8));
        StateSnapshot directions = bidirectional.initialState(); // independent both/forward and both/reverse
        Tensor lengths = Tensor.full(Shape.of(2), ScalarValue.int64(3));
        List<Tensor> result = bidirectional.forward(List.of(Tensor.input(sequence), lengths, h, c, h, c));
        // dense F32[5,2,8], then hForward,cForward,hReverse,cReverse, each F32[2,4].
        // @end region="recurrentCells"
    }

    public static void structuredLoops() {
        // @start region="structuredLoops"
        TensorDescriptor item = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        Model increment = Model.builder().input(item).then(x -> x.add(ScalarValue.float32(1))).build();
        Model until = Layers.whileLoop("until", 1, values -> values.getFirst().sum()
                .lessThan(Tensor.full(Shape.scalar(), ScalarValue.float32(30))), increment);
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2)); // six twos, sum 12
        Tensor finalCarry = until.forward(x); // F32[2,3], mathematically all 5 after three iterations
        TensorDescriptor full = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3));
        Model scan = Layers.scan("map", increment, 0, List.of(full), 0, true);
        Tensor emitted = scan.forward(Tensor.full(Shape.of(4, 2, 3), ScalarValue.float32(2)));
        // F32[4,2,3], mathematically all 3; reverse execution retains original-time emission positions.
        StateSnapshot empty = scan.initialState(); // empty schema: these bodies declare no state
        // @end region="structuredLoops"
    }

    public static void suppliedParameters() {
        // @start region="suppliedParameters"
        Tensor weight = Tensor.input(DataType.FLOAT32, Shape.of(3, 3));
        Model tied = Model.builder().input(DataType.FLOAT32, 2, 3)
                .named("first").linear(weight).named("second").linear(weight).build()
                .withInitialization("first/weight", Initializers.constant(1), 0);
        StateSnapshot initial = tied.initialState(); // exactly one canonical F32[3,3] weight, all ones
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2));
        ForwardResult result = tied.forward(List.of(x), tied.stateInputs(), ForwardMode.INFERENCE);
        // F32[2,3]; first map produces sixes, second produces eighteens with these state values.
        Model residual = Model.builder().input(DataType.FLOAT32, 2, 3)
                .residual("skip", Model.builder().input(DataType.FLOAT32, 2, 3).relu().build()).build();
        Tensor doubled = residual.forward(x); // F32[2,3], mathematically all 4
        // @end region="suppliedParameters"
    }

    public static void attentionCross() {
        // @start region="attentionCross"
        TensorDescriptor query = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3, 8));
        TensorDescriptor key = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 5, 6));
        TensorDescriptor value = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 5, 4));
        Model cross = Attention.cross("cross", query, key, value,
                Attention.Options.defaults(2, PrecisionPolicy.FLOAT32, 9).mask(Attention.Mask.ATTENTION));
        StateSnapshot initial = cross.initialState(); // Q[8,8], K[8,6], V[8,4], output[8,8], biases[8]
        Tensor allowed = Tensor.full(Shape.of(2, 2, 3, 5), ScalarValue.bool(true));
        Tensor output = cross.forward(List.of(Tensor.input(query), Tensor.input(key), Tensor.input(value), allowed)).getFirst();
        // output F32[2,3,8]; query width controls the result, not key or value width.
        // @end region="attentionCross"
    }

    public static void initializerFamilies() {
        // @start region="initializerFamilies"
        Tensor zero = Initializers.zeros().initialize(Shape.of(2), DataType.INT64, 0); // INT64[2]=[0,0]
        Tensor one = Initializers.ones().initialize(Shape.of(2), DataType.BOOL, 0); // BOOL[2]=[true,true]
        Tensor normal = Initializers.normal(0, .5).initialize(Shape.of(2, 3), DataType.FLOAT32, 7);
        Tensor uniform = Initializers.uniform(-1, 1).initialize(Shape.of(2, 3), DataType.FLOAT32, 7);
        Tensor kaiming = Initializers.kaimingReluUniform().forFans(3, 2)
                .initialize(Shape.of(2, 3), DataType.FLOAT32, 7); // symmetric half-width sqrt(2)
        StateEntry stream = new StateEntry("rng", StateRole.RNG, new TensorDescriptor(DataType.INT64, Shape.of(2)));
        byte[] bytes = Initializers.rng().initialize(stream, 7); // detached native-order INT64 [7,0]
        // Random tensors above are symbolic recipes with the displayed shapes, not host samples.
        // @end region="initializerFamilies"
    }

    public static void precisionVariants() {
        // @start region="precisionVariants"
        Model low = Model.builder().input(DataType.FLOAT32, 2, 3).precision(PrecisionPolicy.FLOAT16).linear(4).build();
        StateSnapshot lowState = low.initialState(); // F16 weight[4,3], bias[4]=0
        Tensor lowOutput = low.forward(Tensor.full(Shape.of(2, 3), ScalarValue.float32(1))); // F16[2,4]
        Model doubleModel = Model.builder().input(DataType.FLOAT64, 2, 3).precision(PrecisionPolicy.FLOAT64).linear(4).build();
        StateSnapshot doubleState = doubleModel.initialState(); // F64 weight[4,3], bias[4]=0
        Tensor doubleOutput = doubleModel.forward(Tensor.full(Shape.of(2, 3), ScalarValue.float64(1))); // F64[2,4]
        Model mixedHalf = Model.builder().input(DataType.FLOAT32, 2, 3).precision(PrecisionPolicy.MIXED_FLOAT16).linear(4).build();
        StateSnapshot mixedState = mixedHalf.initialState(); // F32 weight[4,3], bias[4]=0
        Tensor mixedOutput = mixedHalf.forward(Tensor.full(Shape.of(2, 3), ScalarValue.float32(1))); // F16[2,4]
        // @end region="precisionVariants"
    }

    public static void rawAutocast() {
        // @start region="rawAutocast"
        var previousScope = Autocast.currentType();
        Tensor x = Tensor.full(Shape.of(2, 2), ScalarValue.float32(1)); // F32[2,2], all ones
        Linear raw = new Linear("raw", 2, 2, false, PrecisionPolicy.FLOAT32);
        byte[] values = Initializers.ones().initialize(raw.schema().entry("raw/weight"), 0);
        StateSnapshot initial = StateSnapshot.of(raw.schema(), Map.of("raw/weight", values)); // actual F32[2,2] ones
        Model pure = Model.builder().input(DataType.FLOAT32, 2, 2).precision(PrecisionPolicy.FLOAT32)
                .weights((fanIn, fanOut) -> Initializers.ones()).linear(2, false).build();
        StateSnapshot pureInitial = pure.initialState(); // independently initialized F32[2,2] ones
        Tensor low = Autocast.to(DataType.FLOAT16).call(() -> raw.forward(x)); // F16[2,2]
        Autocast.to(DataType.BFLOAT16).run(() -> {
            Tensor scoped = raw.forward(x); // BF16[2,2]; explicit raw layer follows this scope
            Tensor ordinary = Autocast.disabled().call(() -> raw.forward(x)); // F32[2,2]
            Tensor fixed = pure.forward(x); // F32[2,2]: a Model binds its own disabled-autocast policy
            if (scoped.descriptor().dataType() != DataType.BFLOAT16
                    || ordinary.descriptor().dataType() != DataType.FLOAT32
                    || fixed.descriptor().dataType() != DataType.FLOAT32)
                throw new AssertionError("Raw layer and Model scope contracts differ");
            if (Autocast.currentType().orElseThrow() != DataType.BFLOAT16)
                throw new AssertionError("Outer scope was not restored");
        });
        if (!Autocast.currentType().equals(previousScope)) throw new AssertionError("Scope was not restored");
        // Mathematical products are twos when executed with initial supplied as explicit state feeds.
        // @end region="rawAutocast"
    }

    public static void callLayersConditional0() {
        // @start region="callLayersConditional0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model child = Model.builder().input(input).then(x -> x.add(ScalarValue.float32(1))).build();
        Model predicate = Model.define(policy, List.of(input), new StateSchema(List.of()), Map.of(),
                (xs, state, mode) -> ForwardResult.of(xs.getFirst().sum().lessThan(Tensor.scalar(ScalarValue.float32(30)))));
        Model model = Layers.conditional("block", predicate, child, child);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersConditional0"
    }

    public static void callLayersConditional1() {
        // @start region="callLayersConditional1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model child = Model.builder().input(input).then(x -> x.add(ScalarValue.float32(1))).build();
        Model predicate = Model.define(policy, List.of(input), new StateSchema(List.of()), Map.of(),
                (xs, state, mode) -> ForwardResult.of(xs.getFirst().sum().lessThan(Tensor.scalar(ScalarValue.float32(30)))));
        Model model = Layers.conditional("block", xs -> xs.getFirst().sum().lessThan(Tensor.scalar(ScalarValue.float32(30))), child, child);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersConditional1"
    }

    public static void callLayersRepeat0() {
        // @start region="callLayersRepeat0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model child = Model.builder().input(input).then(x -> x.add(ScalarValue.float32(1))).build();
        Model predicate = Model.define(policy, List.of(input), new StateSchema(List.of()), Map.of(),
                (xs, state, mode) -> ForwardResult.of(xs.getFirst().sum().lessThan(Tensor.scalar(ScalarValue.float32(30)))));
        Model model = Layers.repeat("block", 3, child);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersRepeat0"
    }

    public static void callLayersRepeat1() {
        // @start region="callLayersRepeat1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model child = Model.builder().input(input).then(x -> x.add(ScalarValue.float32(1))).build();
        Model predicate = Model.define(policy, List.of(input), new StateSchema(List.of()), Map.of(),
                (xs, state, mode) -> ForwardResult.of(xs.getFirst().sum().lessThan(Tensor.scalar(ScalarValue.float32(30)))));
        Model model = Layers.repeat("block", 3, i -> Model.builder().input(input).relu().build());
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersRepeat1"
    }

    public static void callLayersWhileLoop0() {
        // @start region="callLayersWhileLoop0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model child = Model.builder().input(input).then(x -> x.add(ScalarValue.float32(1))).build();
        Model predicate = Model.define(policy, List.of(input), new StateSchema(List.of()), Map.of(),
                (xs, state, mode) -> ForwardResult.of(xs.getFirst().sum().lessThan(Tensor.scalar(ScalarValue.float32(30)))));
        Model model = Layers.whileLoop("block", 1, predicate, child);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersWhileLoop0"
    }

    public static void callLayersWhileLoop1() {
        // @start region="callLayersWhileLoop1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model child = Model.builder().input(input).then(x -> x.add(ScalarValue.float32(1))).build();
        Model predicate = Model.define(policy, List.of(input), new StateSchema(List.of()), Map.of(),
                (xs, state, mode) -> ForwardResult.of(xs.getFirst().sum().lessThan(Tensor.scalar(ScalarValue.float32(30)))));
        Model model = Layers.whileLoop("block", 1, xs -> xs.getFirst().sum().lessThan(Tensor.scalar(ScalarValue.float32(30))), child);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersWhileLoop1"
    }

    public static void callLayersScan0() {
        // @start region="callLayersScan0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        TensorDescriptor item = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        Model step = Model.builder().input(item).then(x -> x.add(ScalarValue.float32(1))).build();
        Model model = Layers.scan("block", step, 0, List.of(input), 0, true);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4, 2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersScan0"
    }

    public static void callLayersMultiHeadSelfAttention0() {
        // @start region="callLayersMultiHeadSelfAttention0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8)); // before: FLOAT32[2, 4, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Layers.multiHeadSelfAttention("block", input, Attention.Options.defaults(2, policy, 7));
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 4, 8] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersMultiHeadSelfAttention0"
    }

    public static void callLayersMultiHeadCrossAttention0() {
        // @start region="callLayersMultiHeadCrossAttention0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8)); // before: FLOAT32[2, 4, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Layers.multiHeadCrossAttention("block", input, input, input, Attention.Options.defaults(2, policy, 7));
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 4, 8] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersMultiHeadCrossAttention0"
    }

    public static void callLayersTransformerEncoder0() {
        // @start region="callLayersTransformerEncoder0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8)); // before: FLOAT32[2, 4, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Layers.transformerEncoder("block", input, TransformerEncoder.Options.defaults(2, 16, policy, 7));
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 4, 8] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersTransformerEncoder0"
    }

    public static void callLayersFeedForward0() {
        // @start region="callLayersFeedForward0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8)); // before: FLOAT32[2, 4, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Layers.feedForward("block", input, FeedForward.Options.defaults(16, policy, 7));
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 4, 8] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersFeedForward0"
    }

    public static void callLayersTransformerDecoder0() {
        // @start region="callLayersTransformerDecoder0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8)); // before: FLOAT32[2, 4, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Layers.transformerDecoder("block", input, TransformerDecoder.Options.defaults(2, 16, policy, 7));
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 4, 8] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersTransformerDecoder0"
    }

    public static void callLayersTransformerDecoder1() {
        // @start region="callLayersTransformerDecoder1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8)); // before: FLOAT32[2, 4, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Layers.transformerDecoder("block", input, input, TransformerDecoder.Options.defaults(2, 16, policy, 7));
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 4, 8] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersTransformerDecoder1"
    }

    public static void callLayersLearnedPositions0() {
        // @start region="callLayersLearnedPositions0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8)); // before: FLOAT32[2, 4, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Layers.learnedPositions("block", input, 16, policy, 7);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 4, 8] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersLearnedPositions0"
    }

    public static void callLayersLearnedPositions1() {
        // @start region="callLayersLearnedPositions1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8)); // before: FLOAT32[2, 4, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Layers.learnedPositions("block", input, 16, true, true, policy, init);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 4, 8] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersLearnedPositions1"
    }

    public static void callLayersRotaryPositions0() {
        // @start region="callLayersRotaryPositions0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 2, 4, 4)); // before: FLOAT32[2, 2, 4, 4]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Layers.rotaryPositions(input, true, true, 10000, policy);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 2, 4, 4] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersRotaryPositions0"
    }

    public static void callLayersLinear0() {
        // @start region="callLayersLinear0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Layers.linear("block", input, 4, policy, 7);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2,3] -> F32[2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersLinear0"
    }

    public static void callLayersLinear1() {
        // @start region="callLayersLinear1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Layers.linear("block", input, 4, true, policy, init);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2,3] -> F32[2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersLinear1"
    }

    public static void callLayersEmbedding0() {
        // @start region="callLayersEmbedding0"
        TensorDescriptor input = new TensorDescriptor(DataType.INT64, Shape.of(2, 3)); // before: INT64[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Layers.embedding("block", input).pretrained(EmbeddingWeights.copyOf(2, 2, new float[]{1,2,3,4})).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: INT64[2,3] -> F32[2,3,2]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersEmbedding0"
    }

    public static void callLayersEmbedding1() {
        // @start region="callLayersEmbedding1"
        TensorDescriptor input = new TensorDescriptor(DataType.INT64, Shape.of(2, 3)); // before: INT64[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Layers.embedding("block", input, 5, 4, policy, 7);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: INT64[2,3] -> F32[2,3,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersEmbedding1"
    }

    public static void callLayersEmbedding2() {
        // @start region="callLayersEmbedding2"
        TensorDescriptor input = new TensorDescriptor(DataType.INT64, Shape.of(2, 3)); // before: INT64[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Layers.embedding("block", input, 5, 4, policy, init);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: INT64[2,3] -> F32[2,3,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersEmbedding2"
    }

    public static void callLayersConv1d0() {
        // @start region="callLayersConv1d0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 8)); // before: FLOAT32[2, 1, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Layers.conv1d("block", input, 2, 2, Conv1dAttrs.defaults(), true, policy, 7);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 1, 8] -> F32[2,2,7]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersConv1d0"
    }

    public static void callLayersConv1d1() {
        // @start region="callLayersConv1d1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 8)); // before: FLOAT32[2, 1, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Layers.conv1d("block", input, 2, 2, Conv1dAttrs.defaults(), true, policy, init);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 1, 8] -> F32[2,2,7]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersConv1d1"
    }

    public static void callLayersConv2d0() {
        // @start region="callLayersConv2d0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 8, 8)); // before: FLOAT32[2, 1, 8, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Layers.conv2d("block", input, 2, 2, 2, Conv2dAttrs.defaults(), true, policy, 7);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 1, 8, 8] -> F32[2,2,7,7]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersConv2d0"
    }

    public static void callLayersConv2d1() {
        // @start region="callLayersConv2d1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 8, 8)); // before: FLOAT32[2, 1, 8, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Layers.conv2d("block", input, 2, 2, 2, Conv2dAttrs.defaults(), true, policy, init);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 1, 8, 8] -> F32[2,2,7,7]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersConv2d1"
    }

    public static void callLayersConv3d0() {
        // @start region="callLayersConv3d0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 8, 8, 8)); // before: FLOAT32[2, 1, 8, 8, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Layers.conv3d("block", input, 2, 2, 2, 2, Conv3dAttrs.defaults(), true, policy, 7);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 1, 8, 8, 8] -> F32[2,2,7,7,7]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersConv3d0"
    }

    public static void callLayersConv3d1() {
        // @start region="callLayersConv3d1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 8, 8, 8)); // before: FLOAT32[2, 1, 8, 8, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Layers.conv3d("block", input, 2, 2, 2, 2, Conv3dAttrs.defaults(), true, policy, init);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 1, 8, 8, 8] -> F32[2,2,7,7,7]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersConv3d1"
    }

    public static void callLayersMaxPool1d0() {
        // @start region="callLayersMaxPool1d0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 8)); // before: FLOAT32[2, 1, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Layers.maxPool1d("block", input, new MaxPool1dAttrs(2, 2, 0, 1, false), policy);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 1, 8] -> F32[2,1,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersMaxPool1d0"
    }

    public static void callLayersMaxPool2d0() {
        // @start region="callLayersMaxPool2d0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 8, 8)); // before: FLOAT32[2, 1, 8, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Layers.maxPool2d("block", input, new MaxPool2dAttrs(2, 2, 2, 2, 0, 0, 1, 1, false), policy);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 1, 8, 8] -> F32[2,1,4,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersMaxPool2d0"
    }

    public static void callLayersMaxPool3d0() {
        // @start region="callLayersMaxPool3d0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 8, 8, 8)); // before: FLOAT32[2, 1, 8, 8, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Layers.maxPool3d("block", input, new MaxPool3dAttrs(2, 2, 2, 2, 2, 2, 0, 0, 0, 1, 1, 1, false), policy);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 1, 8, 8, 8] -> F32[2,1,4,4,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersMaxPool3d0"
    }

    public static void callLayersAveragePool1d0() {
        // @start region="callLayersAveragePool1d0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 8)); // before: FLOAT32[2, 1, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Layers.averagePool1d("block", input, new AveragePool1dAttrs(2, 2, 0, 1, false), policy);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 1, 8] -> F32[2,1,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersAveragePool1d0"
    }

    public static void callLayersAveragePool2d0() {
        // @start region="callLayersAveragePool2d0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 8, 8)); // before: FLOAT32[2, 1, 8, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Layers.averagePool2d("block", input, new AveragePool2dAttrs(2, 2, 2, 2, 0, 0, 1, 1, false), policy);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 1, 8, 8] -> F32[2,1,4,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersAveragePool2d0"
    }

    public static void callLayersAveragePool3d0() {
        // @start region="callLayersAveragePool3d0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 8, 8, 8)); // before: FLOAT32[2, 1, 8, 8, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Layers.averagePool3d("block", input, new AveragePool3dAttrs(2, 2, 2, 2, 2, 2, 0, 0, 0, 1, 1, 1, false), policy);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 1, 8, 8, 8] -> F32[2,1,4,4,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersAveragePool3d0"
    }

    public static void callLayersLayerNorm0() {
        // @start region="callLayersLayerNorm0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Layers.layerNorm("block", input, Shape.of(3), 1e-5, policy);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersLayerNorm0"
    }

    public static void callLayersLayerNorm1() {
        // @start region="callLayersLayerNorm1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Layers.layerNorm("block", input, Shape.of(3), 1e-5, policy, init);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersLayerNorm1"
    }

    public static void callLayersRmsNorm0() {
        // @start region="callLayersRmsNorm0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Layers.rmsNorm("block", input, Shape.of(3), 1e-5, policy);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersRmsNorm0"
    }

    public static void callLayersBatchNorm0() {
        // @start region="callLayersBatchNorm0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Layers.batchNorm("block", input, -1, .1, 1e-5, policy);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersBatchNorm0"
    }

    public static void callLayersBatchNorm1() {
        // @start region="callLayersBatchNorm1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Layers.batchNorm("block", input, -1, .1, 1e-5, policy, init);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersBatchNorm1"
    }

    public static void callLayersDropout0() {
        // @start region="callLayersDropout0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Layers.dropout("block", input, .25, policy, 7);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersDropout0"
    }

    public static void callLayersActivation0() {
        // @start region="callLayersActivation0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Layers.activation("block", input, x -> x.add(ScalarValue.float32(1)), policy);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersActivation0"
    }

    public static void callLayersRnn0() {
        // @start region="callLayersRnn0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Layers.rnn("block", input, 4, policy, 7);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> dense F32[4,2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersRnn0"
    }

    public static void callLayersGru0() {
        // @start region="callLayersGru0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Layers.gru("block", input, 4, policy, 7);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> dense F32[4,2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersGru0"
    }

    public static void callLayersLstm0() {
        // @start region="callLayersLstm0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Layers.lstm("block", input, 4, policy, 7);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> dense F32[4,2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersLstm0"
    }

    public static void callLayersRnn1() {
        // @start region="callLayersRnn1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Layers.rnn("block", input, recurrent, policy, 7);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> dense F32[4,2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersRnn1"
    }

    public static void callLayersGru1() {
        // @start region="callLayersGru1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Layers.gru("block", input, recurrent, policy, 7);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> dense F32[4,2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersGru1"
    }

    public static void callLayersLstm1() {
        // @start region="callLayersLstm1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Layers.lstm("block", input, recurrent, policy, 7);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> dense F32[4,2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersLstm1"
    }

    public static void callLayersRnn2() {
        // @start region="callLayersRnn2"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Layers.rnn("block", input, recurrent, policy, init);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> dense F32[4,2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersRnn2"
    }

    public static void callLayersGru2() {
        // @start region="callLayersGru2"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Layers.gru("block", input, recurrent, policy, init);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> dense F32[4,2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersGru2"
    }

    public static void callLayersLstm2() {
        // @start region="callLayersLstm2"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Layers.lstm("block", input, recurrent, policy, init);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> dense F32[4,2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersLstm2"
    }

    public static void callLayersRnnScan0() {
        // @start region="callLayersRnnScan0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Layers.rnnScan("block", input, recurrent, policy, 7);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> dense F32[4,2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersRnnScan0"
    }

    public static void callLayersGruScan0() {
        // @start region="callLayersGruScan0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Layers.gruScan("block", input, recurrent, policy, 7);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> dense F32[4,2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersGruScan0"
    }

    public static void callLayersLstmScan0() {
        // @start region="callLayersLstmScan0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Layers.lstmScan("block", input, recurrent, policy, 7);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> dense F32[4,2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersLstmScan0"
    }

    public static void callLayersRnnScan1() {
        // @start region="callLayersRnnScan1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Layers.rnnScan("block", input, recurrent, policy, init);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> dense F32[4,2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersRnnScan1"
    }

    public static void callLayersGruScan1() {
        // @start region="callLayersGruScan1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Layers.gruScan("block", input, recurrent, policy, init);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> dense F32[4,2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersGruScan1"
    }

    public static void callLayersLstmScan1() {
        // @start region="callLayersLstmScan1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Layers.lstmScan("block", input, recurrent, policy, init);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> dense F32[4,2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersLstmScan1"
    }

    public static void callLayersRnnCell0() {
        // @start region="callLayersRnnCell0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Layers.rnnCell("block", input, 4, policy, 7);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2,3] plus state -> hidden/cell F32[2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(0)); // zero current input
        Tensor hidden = Tensor.full(Shape.of(2, 4), ScalarValue.float32(0)); // explicit initial hidden
        Tensor next = model.forward(List.of(x, hidden)).getFirst(); // F32[2,4], zero with initialized zero biases
        // @end region="callLayersRnnCell0"
    }

    public static void callLayersRnnCell1() {
        // @start region="callLayersRnnCell1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Layers.rnnCell("block", input, 4, policy, init);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2,3] plus state -> hidden/cell F32[2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(0)); // zero current input
        Tensor hidden = Tensor.full(Shape.of(2, 4), ScalarValue.float32(0)); // explicit initial hidden
        Tensor next = model.forward(List.of(x, hidden)).getFirst(); // F32[2,4], zero with initialized zero biases
        // @end region="callLayersRnnCell1"
    }

    public static void callLayersGruCell0() {
        // @start region="callLayersGruCell0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Layers.gruCell("block", input, 4, policy, 7);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2,3] plus state -> hidden/cell F32[2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(0)); // zero current input
        Tensor hidden = Tensor.full(Shape.of(2, 4), ScalarValue.float32(0)); // explicit initial hidden
        Tensor next = model.forward(List.of(x, hidden)).getFirst(); // F32[2,4], zero with initialized zero biases
        // @end region="callLayersGruCell0"
    }

    public static void callLayersGruCell1() {
        // @start region="callLayersGruCell1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Layers.gruCell("block", input, 4, policy, init);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2,3] plus state -> hidden/cell F32[2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(0)); // zero current input
        Tensor hidden = Tensor.full(Shape.of(2, 4), ScalarValue.float32(0)); // explicit initial hidden
        Tensor next = model.forward(List.of(x, hidden)).getFirst(); // F32[2,4], zero with initialized zero biases
        // @end region="callLayersGruCell1"
    }

    public static void callLayersLstmCell0() {
        // @start region="callLayersLstmCell0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Layers.lstmCell("block", input, 4, policy, 7);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2,3] plus state -> hidden/cell F32[2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(0)); // zero current input
        Tensor hidden = Tensor.full(Shape.of(2, 4), ScalarValue.float32(0)); // explicit initial hidden
        Tensor cell = Tensor.full(Shape.of(2, 4), ScalarValue.float32(0));
        List<Tensor> next = model.forward(List.of(x, hidden, cell)); // hidden, cell: F32[2,4], zero with initialized zero biases
        // @end region="callLayersLstmCell0"
    }

    public static void callLayersLstmCell1() {
        // @start region="callLayersLstmCell1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Layers.lstmCell("block", input, 4, policy, init);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2,3] plus state -> hidden/cell F32[2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(0)); // zero current input
        Tensor hidden = Tensor.full(Shape.of(2, 4), ScalarValue.float32(0)); // explicit initial hidden
        Tensor cell = Tensor.full(Shape.of(2, 4), ScalarValue.float32(0));
        List<Tensor> next = model.forward(List.of(x, hidden, cell)); // hidden, cell: F32[2,4], zero with initialized zero biases
        // @end region="callLayersLstmCell1"
    }

    public static void callLayersBidirectionalRnn0() {
        // @start region="callLayersBidirectionalRnn0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Layers.bidirectionalRnn("block", input, 4, policy, 7);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> dense F32[4,2,8] plus directional finals. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersBidirectionalRnn0"
    }

    public static void callLayersBidirectionalGru0() {
        // @start region="callLayersBidirectionalGru0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Layers.bidirectionalGru("block", input, 4, policy, 7);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> dense F32[4,2,8] plus directional finals. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersBidirectionalGru0"
    }

    public static void callLayersBidirectionalLstm0() {
        // @start region="callLayersBidirectionalLstm0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Layers.bidirectionalLstm("block", input, 4, policy, 7);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> dense F32[4,2,8] plus directional finals. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersBidirectionalLstm0"
    }

    public static void callLayersBidirectionalRnn1() {
        // @start region="callLayersBidirectionalRnn1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Layers.bidirectionalRnn("block", input, 4, RecurrentInitialState.ZERO, true, policy, init);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> dense F32[4,2,8] plus directional finals. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersBidirectionalRnn1"
    }

    public static void callLayersBidirectionalGru1() {
        // @start region="callLayersBidirectionalGru1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Layers.bidirectionalGru("block", input, 4, RecurrentInitialState.ZERO, true, policy, init);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> dense F32[4,2,8] plus directional finals. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersBidirectionalGru1"
    }

    public static void callLayersBidirectionalLstm1() {
        // @start region="callLayersBidirectionalLstm1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Layers.bidirectionalLstm("block", input, 4, RecurrentInitialState.ZERO, true, policy, init);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> dense F32[4,2,8] plus directional finals. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callLayersBidirectionalLstm1"
    }

    public static void callModelBuilderInput0() {
        // @start region="callModelBuilderInput0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(DataType.FLOAT32, new long[]{2, 3}).linear(4).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2,3] -> F32[2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderInput0"
    }

    public static void callModelBuilderInput1() {
        // @start region="callModelBuilderInput1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).linear(4).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2,3] -> F32[2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderInput1"
    }

    public static void callModelBuilderInput2() {
        // @start region="callModelBuilderInput2"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).input("block", input).linear(4).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2,3] -> F32[2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderInput2"
    }

    public static void callModelBuilderPrecision0() {
        // @start region="callModelBuilderPrecision0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).precision(policy).linear(4).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2,3] -> F32[2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderPrecision0"
    }

    public static void callModelBuilderSeed0() {
        // @start region="callModelBuilderSeed0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).seed(7).linear(4).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2,3] -> F32[2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderSeed0"
    }

    public static void callModelBuilderNamed0() {
        // @start region="callModelBuilderNamed0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).named("block").linear(4).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2,3] -> F32[2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderNamed0"
    }

    public static void callModelBuilderWeights0() {
        // @start region="callModelBuilderWeights0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).weights(Initializers.glorotUniform()).named("dense").linear(4).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2,3] -> F32[2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderWeights0"
    }

    public static void callModelBuilderBiases0() {
        // @start region="callModelBuilderBiases0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).biases(Initializers.zeros()).named("dense").linear(4).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2,3] -> F32[2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderBiases0"
    }

    public static void callModelBuilderWeights1() {
        // @start region="callModelBuilderWeights1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).weights("dense", Initializers.glorotUniform()).named("dense").linear(4).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2,3] -> F32[2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderWeights1"
    }

    public static void callModelBuilderBiases1() {
        // @start region="callModelBuilderBiases1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).biases("dense", Initializers.zeros()).named("dense").linear(4).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2,3] -> F32[2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderBiases1"
    }

    public static void callModelBuilderInitialState0() {
        // @start region="callModelBuilderInitialState0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model source = Model.builder().input(input).named("dense").linear(4).build();
        StateSnapshot supplied = source.initialState(); // actual weight[4,3] and zero bias[4]
        Model model = Model.builder().input(input).initialState(supplied).named("dense").linear(4).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2,3] -> F32[2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderInitialState0"
    }

    public static void callModelBuilderEmbedding0() {
        // @start region="callModelBuilderEmbedding0"
        TensorDescriptor input = new TensorDescriptor(DataType.INT64, Shape.of(2, 3)); // before: INT64[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).embedding(5, 4).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: INT64[2,3] -> F32[2,3,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderEmbedding0"
    }

    public static void callModelBuilderEmbedding1() {
        // @start region="callModelBuilderEmbedding1"
        TensorDescriptor input = new TensorDescriptor(DataType.INT64, Shape.of(2, 3)); // before: INT64[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Tensor weight = Tensor.input(DataType.FLOAT32, Shape.of(5, 4));
        Model model = Model.builder().input(input).named("dense").embedding(weight).build().withInitialization("dense/weight", Initializers.ones(), 7);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: INT64[2,3] -> F32[2,3,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderEmbedding1"
    }

    public static void callModelBuilderLinear0() {
        // @start region="callModelBuilderLinear0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).linear(4).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2,3] -> F32[2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderLinear0"
    }

    public static void callModelBuilderLinear1() {
        // @start region="callModelBuilderLinear1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).linear(4, true).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2,3] -> F32[2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderLinear1"
    }

    public static void callModelBuilderLinear2() {
        // @start region="callModelBuilderLinear2"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Tensor weight = Tensor.input(DataType.FLOAT32, Shape.of(3, 3));
        Model model = Model.builder().input(input).named("dense").linear(weight).build().withInitialization("dense/weight", Initializers.ones(), 7);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2,3] -> F32[2,3]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderLinear2"
    }

    public static void callModelBuilderLinear3() {
        // @start region="callModelBuilderLinear3"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Tensor weight = Tensor.input(DataType.FLOAT32, Shape.of(3, 3));
        Tensor bias = Tensor.input(DataType.FLOAT32, Shape.of(3));
        Model model = Model.builder().input(input).named("dense").linear(weight, bias).build().withInitialization("dense/weight", Initializers.ones(), 7).withInitialization("dense/bias", Initializers.zeros(), 7);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2,3] -> F32[2,3]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderLinear3"
    }

    public static void callModelBuilderRelu0() {
        // @start region="callModelBuilderRelu0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).relu().build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderRelu0"
    }

    public static void callModelBuilderTanh0() {
        // @start region="callModelBuilderTanh0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).tanh().build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderTanh0"
    }

    public static void callModelBuilderSigmoid0() {
        // @start region="callModelBuilderSigmoid0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).sigmoid().build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderSigmoid0"
    }

    public static void callModelBuilderDropout0() {
        // @start region="callModelBuilderDropout0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).dropout(.25).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderDropout0"
    }

    public static void callModelBuilderBatchNorm0() {
        // @start region="callModelBuilderBatchNorm0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).batchNorm(-1).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderBatchNorm0"
    }

    public static void callModelBuilderBatchNorm1() {
        // @start region="callModelBuilderBatchNorm1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).batchNorm(-1, .1, 1e-5).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderBatchNorm1"
    }

    public static void callModelBuilderLayerNorm0() {
        // @start region="callModelBuilderLayerNorm0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).layerNorm(3).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderLayerNorm0"
    }

    public static void callModelBuilderLayerNorm1() {
        // @start region="callModelBuilderLayerNorm1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).layerNorm(Shape.of(3)).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderLayerNorm1"
    }

    public static void callModelBuilderLayerNorm2() {
        // @start region="callModelBuilderLayerNorm2"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).layerNorm(Shape.of(3), 1e-5).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderLayerNorm2"
    }

    public static void callModelBuilderRmsNorm0() {
        // @start region="callModelBuilderRmsNorm0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).rmsNorm(3).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderRmsNorm0"
    }

    public static void callModelBuilderRmsNorm1() {
        // @start region="callModelBuilderRmsNorm1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).rmsNorm(Shape.of(3)).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderRmsNorm1"
    }

    public static void callModelBuilderRmsNorm2() {
        // @start region="callModelBuilderRmsNorm2"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).rmsNorm(Shape.of(3), 1e-5).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderRmsNorm2"
    }

    public static void callModelBuilderThen0() {
        // @start region="callModelBuilderThen0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model child = Model.builder().input(input).then(x -> x.add(ScalarValue.float32(1))).build();
        Model predicate = Model.define(policy, List.of(input), new StateSchema(List.of()), Map.of(),
                (xs, state, mode) -> ForwardResult.of(xs.getFirst().sum().lessThan(Tensor.scalar(ScalarValue.float32(30)))));
        Model model = Model.builder().input(input).then(x -> x.add(ScalarValue.float32(1))).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderThen0"
    }

    public static void callModelBuilderThen1() {
        // @start region="callModelBuilderThen1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model child = Model.builder().input(input).then(x -> x.add(ScalarValue.float32(1))).build();
        Model predicate = Model.define(policy, List.of(input), new StateSchema(List.of()), Map.of(),
                (xs, state, mode) -> ForwardResult.of(xs.getFirst().sum().lessThan(Tensor.scalar(ScalarValue.float32(30)))));
        Model model = Model.builder().input(input).then("block", child).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderThen1"
    }

    public static void callModelBuilderThen2() {
        // @start region="callModelBuilderThen2"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model child = Model.builder().input(input).then(x -> x.add(ScalarValue.float32(1))).build();
        Model predicate = Model.define(policy, List.of(input), new StateSchema(List.of()), Map.of(),
                (xs, state, mode) -> ForwardResult.of(xs.getFirst().sum().lessThan(Tensor.scalar(ScalarValue.float32(30)))));
        Model model = Model.builder().input(input).then("block", child, new String[0]).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderThen2"
    }

    public static void callModelBuilderThen3() {
        // @start region="callModelBuilderThen3"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model child = Model.builder().input(input).then(x -> x.add(ScalarValue.float32(1))).build();
        Model predicate = Model.define(policy, List.of(input), new StateSchema(List.of()), Map.of(),
                (xs, state, mode) -> ForwardResult.of(xs.getFirst().sum().lessThan(Tensor.scalar(ScalarValue.float32(30)))));
        Model model = Model.builder().input(input).then("block", child, 0, new String[0]).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderThen3"
    }

    public static void callModelBuilderConditional0() {
        // @start region="callModelBuilderConditional0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model child = Model.builder().input(input).then(x -> x.add(ScalarValue.float32(1))).build();
        Model predicate = Model.define(policy, List.of(input), new StateSchema(List.of()), Map.of(),
                (xs, state, mode) -> ForwardResult.of(xs.getFirst().sum().lessThan(Tensor.scalar(ScalarValue.float32(30)))));
        Model model = Model.builder().input(input).conditional("block", predicate, child, child, new String[0]).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderConditional0"
    }

    public static void callModelBuilderConditional1() {
        // @start region="callModelBuilderConditional1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model child = Model.builder().input(input).then(x -> x.add(ScalarValue.float32(1))).build();
        Model predicate = Model.define(policy, List.of(input), new StateSchema(List.of()), Map.of(),
                (xs, state, mode) -> ForwardResult.of(xs.getFirst().sum().lessThan(Tensor.scalar(ScalarValue.float32(30)))));
        Model model = Model.builder().input(input).conditional("block", xs -> xs.getFirst().sum().lessThan(Tensor.scalar(ScalarValue.float32(30))), child, child, new String[0]).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderConditional1"
    }

    public static void callModelBuilderConditional2() {
        // @start region="callModelBuilderConditional2"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model child = Model.builder().input(input).then(x -> x.add(ScalarValue.float32(1))).build();
        Model predicate = Model.define(policy, List.of(input), new StateSchema(List.of()), Map.of(),
                (xs, state, mode) -> ForwardResult.of(xs.getFirst().sum().lessThan(Tensor.scalar(ScalarValue.float32(30)))));
        Model model = Model.builder().input(input).conditional("block", predicate, child, child, 0, new String[0]).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderConditional2"
    }

    public static void callModelBuilderRepeat0() {
        // @start region="callModelBuilderRepeat0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model child = Model.builder().input(input).then(x -> x.add(ScalarValue.float32(1))).build();
        Model predicate = Model.define(policy, List.of(input), new StateSchema(List.of()), Map.of(),
                (xs, state, mode) -> ForwardResult.of(xs.getFirst().sum().lessThan(Tensor.scalar(ScalarValue.float32(30)))));
        Model model = Model.builder().input(input).repeat("block", 3, child, new String[0]).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderRepeat0"
    }

    public static void callModelBuilderRepeat1() {
        // @start region="callModelBuilderRepeat1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model child = Model.builder().input(input).then(x -> x.add(ScalarValue.float32(1))).build();
        Model predicate = Model.define(policy, List.of(input), new StateSchema(List.of()), Map.of(),
                (xs, state, mode) -> ForwardResult.of(xs.getFirst().sum().lessThan(Tensor.scalar(ScalarValue.float32(30)))));
        Model model = Model.builder().input(input).repeat("block", 3, i -> Model.builder().input(input).relu().build(), new String[0]).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderRepeat1"
    }

    public static void callModelBuilderWhileLoop0() {
        // @start region="callModelBuilderWhileLoop0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model child = Model.builder().input(input).then(x -> x.add(ScalarValue.float32(1))).build();
        Model predicate = Model.define(policy, List.of(input), new StateSchema(List.of()), Map.of(),
                (xs, state, mode) -> ForwardResult.of(xs.getFirst().sum().lessThan(Tensor.scalar(ScalarValue.float32(30)))));
        Model model = Model.builder().input(input).whileLoop("block", 1, predicate, child, new String[0]).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderWhileLoop0"
    }

    public static void callModelBuilderWhileLoop1() {
        // @start region="callModelBuilderWhileLoop1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model child = Model.builder().input(input).then(x -> x.add(ScalarValue.float32(1))).build();
        Model predicate = Model.define(policy, List.of(input), new StateSchema(List.of()), Map.of(),
                (xs, state, mode) -> ForwardResult.of(xs.getFirst().sum().lessThan(Tensor.scalar(ScalarValue.float32(30)))));
        Model model = Model.builder().input(input).whileLoop("block", 1, xs -> xs.getFirst().sum().lessThan(Tensor.scalar(ScalarValue.float32(30))), child, new String[0]).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderWhileLoop1"
    }

    public static void callModelBuilderWhileLoop2() {
        // @start region="callModelBuilderWhileLoop2"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model child = Model.builder().input(input).then(x -> x.add(ScalarValue.float32(1))).build();
        Model predicate = Model.define(policy, List.of(input), new StateSchema(List.of()), Map.of(),
                (xs, state, mode) -> ForwardResult.of(xs.getFirst().sum().lessThan(Tensor.scalar(ScalarValue.float32(30)))));
        Model model = Model.builder().input(input).whileLoop("block", 1, predicate, child, 0, new String[0]).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderWhileLoop2"
    }

    public static void callModelBuilderScan0() {
        // @start region="callModelBuilderScan0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        TensorDescriptor item = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        Model step = Model.builder().input(item).then(x -> x.add(ScalarValue.float32(1))).build();
        Model model = Model.builder().input(input).scan("block", step, new String[0]).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4, 2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderScan0"
    }

    public static void callModelBuilderScan1() {
        // @start region="callModelBuilderScan1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        TensorDescriptor item = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        Model step = Model.builder().input(item).then(x -> x.add(ScalarValue.float32(1))).build();
        Model model = Model.builder().input(input).scan("block", step, 0, 1, 0, true, 0, new String[0]).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4, 2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderScan1"
    }

    public static void callModelBuilderResidual0() {
        // @start region="callModelBuilderResidual0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model child = Model.builder().input(input).then(x -> x.add(ScalarValue.float32(1))).build();
        Model predicate = Model.define(policy, List.of(input), new StateSchema(List.of()), Map.of(),
                (xs, state, mode) -> ForwardResult.of(xs.getFirst().sum().lessThan(Tensor.scalar(ScalarValue.float32(30)))));
        Model model = Model.builder().input(input).residual("block", child).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderResidual0"
    }

    public static void callModelBuilderSelfAttention0() {
        // @start region="callModelBuilderSelfAttention0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8)); // before: FLOAT32[2, 4, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).selfAttention(2).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 4, 8] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderSelfAttention0"
    }

    public static void callModelBuilderSelfAttention1() {
        // @start region="callModelBuilderSelfAttention1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8)); // before: FLOAT32[2, 4, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).selfAttention(2, o -> o, new String[0]).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 4, 8] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderSelfAttention1"
    }

    public static void callModelBuilderCrossAttention0() {
        // @start region="callModelBuilderCrossAttention0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8)); // before: FLOAT32[2, 4, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).input("key", input).input("value", input).crossAttention(2, "key", "value").build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 4, 8] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderCrossAttention0"
    }

    public static void callModelBuilderCrossAttention1() {
        // @start region="callModelBuilderCrossAttention1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8)); // before: FLOAT32[2, 4, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).input("key", input).input("value", input).crossAttention(2, "key", "value", o -> o, new String[0]).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 4, 8] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderCrossAttention1"
    }

    public static void callModelBuilderFeedForward0() {
        // @start region="callModelBuilderFeedForward0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8)); // before: FLOAT32[2, 4, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).feedForward(4, FeedForward.Activation.GELU).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 4, 8] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderFeedForward0"
    }

    public static void callModelBuilderFeedForward1() {
        // @start region="callModelBuilderFeedForward1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8)); // before: FLOAT32[2, 4, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).feedForward(4, o -> o).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 4, 8] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderFeedForward1"
    }

    public static void callModelBuilderTransformerEncoder0() {
        // @start region="callModelBuilderTransformerEncoder0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8)); // before: FLOAT32[2, 4, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).transformerEncoder(2, 16).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 4, 8] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderTransformerEncoder0"
    }

    public static void callModelBuilderTransformerEncoder1() {
        // @start region="callModelBuilderTransformerEncoder1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8)); // before: FLOAT32[2, 4, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).transformerEncoder(2, 16, o -> o, new String[0]).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 4, 8] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderTransformerEncoder1"
    }

    public static void callModelBuilderTransformerDecoder0() {
        // @start region="callModelBuilderTransformerDecoder0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8)); // before: FLOAT32[2, 4, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).transformerDecoder(2, 16).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 4, 8] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderTransformerDecoder0"
    }

    public static void callModelBuilderTransformerDecoder1() {
        // @start region="callModelBuilderTransformerDecoder1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8)); // before: FLOAT32[2, 4, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).transformerDecoder(2, 16, o -> o, new String[0]).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 4, 8] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderTransformerDecoder1"
    }

    public static void callModelBuilderTransformerDecoder2() {
        // @start region="callModelBuilderTransformerDecoder2"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8)); // before: FLOAT32[2, 4, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).input("memory", input).transformerDecoder(2, 16, "memory", o -> o, new String[0]).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 4, 8] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderTransformerDecoder2"
    }

    public static void callModelBuilderLearnedPositions0() {
        // @start region="callModelBuilderLearnedPositions0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8)); // before: FLOAT32[2, 4, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).learnedPositions(16).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 4, 8] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderLearnedPositions0"
    }

    public static void callModelBuilderLearnedPositions1() {
        // @start region="callModelBuilderLearnedPositions1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8)); // before: FLOAT32[2, 4, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).input("valid", new TensorDescriptor(DataType.BOOL, Shape.of(2, 4))).learnedPositions(16, "valid").build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 4, 8] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderLearnedPositions1"
    }

    public static void callModelBuilderLearnedPositions2() {
        // @start region="callModelBuilderLearnedPositions2"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8)); // before: FLOAT32[2, 4, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).input("positions", new TensorDescriptor(DataType.INT64, Shape.of(2, 4))).input("valid", new TensorDescriptor(DataType.BOOL, Shape.of(2, 4))).learnedPositions(16, "positions", "valid").build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 4, 8] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderLearnedPositions2"
    }

    public static void callModelBuilderRotaryPositions0() {
        // @start region="callModelBuilderRotaryPositions0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 2, 4, 4)); // before: FLOAT32[2, 2, 4, 4]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).rotaryPositions(10000).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 2, 4, 4] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderRotaryPositions0"
    }

    public static void callModelBuilderRotaryPositions1() {
        // @start region="callModelBuilderRotaryPositions1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 2, 4, 4)); // before: FLOAT32[2, 2, 4, 4]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).input("positions", new TensorDescriptor(DataType.INT64, Shape.of(2, 4))).input("valid", new TensorDescriptor(DataType.BOOL, Shape.of(2, 4))).rotaryPositions(10000, "positions", "valid").build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 2, 4, 4] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderRotaryPositions1"
    }

    public static void callModelBuilderThen4() {
        // @start region="callModelBuilderThen4"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Tensor gain = Tensor.input(DataType.FLOAT32, Shape.of(3));
        StateSchema schema = new StateSchema(List.of(new StateEntry("gain/scale", StateRole.PARAMETER, gain.descriptor())));
        Map<String, Tensor> bindings = Map.of("gain/scale", gain);
        StateSnapshot supplied = StateSnapshot.of(schema, Map.of("gain/scale", Initializers.ones().initialize(schema.entry("gain/scale"), 7))); // [1,1,1]
        Model model = Model.builder().input(input).then(schema, bindings, (x, state) -> x.mul(state.get("gain/scale"))).build().withInitialization("gain/scale", Initializers.ones(), 7);
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderThen4"
    }

    public static void callModelBuilderThen5() {
        // @start region="callModelBuilderThen5"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Tensor gain = Tensor.input(DataType.FLOAT32, Shape.of(3));
        StateSchema schema = new StateSchema(List.of(new StateEntry("gain/scale", StateRole.PARAMETER, gain.descriptor())));
        Map<String, Tensor> bindings = Map.of("gain/scale", gain);
        StateSnapshot supplied = StateSnapshot.of(schema, Map.of("gain/scale", Initializers.ones().initialize(schema.entry("gain/scale"), 7))); // [1,1,1]
        Model model = Model.builder().input(input).then(schema, bindings, supplied, (x, state) -> x.mul(state.get("gain/scale"))).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderThen5"
    }

    public static void callModelBuilderConv1d0() {
        // @start region="callModelBuilderConv1d0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 8)); // before: FLOAT32[2, 1, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).conv1d(2, 2).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 1, 8] -> F32[2,2,7]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderConv1d0"
    }

    public static void callModelBuilderConv1d1() {
        // @start region="callModelBuilderConv1d1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 8)); // before: FLOAT32[2, 1, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).conv1d(2, 2, Conv1dAttrs.defaults()).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 1, 8] -> F32[2,2,7]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderConv1d1"
    }

    public static void callModelBuilderConv1d2() {
        // @start region="callModelBuilderConv1d2"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 8)); // before: FLOAT32[2, 1, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).conv1d(2, 2, Conv1dAttrs.defaults(), true).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 1, 8] -> F32[2,2,7]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderConv1d2"
    }

    public static void callModelBuilderConv2d0() {
        // @start region="callModelBuilderConv2d0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 8, 8)); // before: FLOAT32[2, 1, 8, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).conv2d(2, 2, 2).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 1, 8, 8] -> F32[2,2,7,7]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderConv2d0"
    }

    public static void callModelBuilderConv2d1() {
        // @start region="callModelBuilderConv2d1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 8, 8)); // before: FLOAT32[2, 1, 8, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).conv2d(2, 2, 2, Conv2dAttrs.defaults()).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 1, 8, 8] -> F32[2,2,7,7]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderConv2d1"
    }

    public static void callModelBuilderConv2d2() {
        // @start region="callModelBuilderConv2d2"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 8, 8)); // before: FLOAT32[2, 1, 8, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).conv2d(2, 2, 2, Conv2dAttrs.defaults(), true).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 1, 8, 8] -> F32[2,2,7,7]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderConv2d2"
    }

    public static void callModelBuilderConv3d0() {
        // @start region="callModelBuilderConv3d0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 8, 8, 8)); // before: FLOAT32[2, 1, 8, 8, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).conv3d(2, 2, 2, 2).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 1, 8, 8, 8] -> F32[2,2,7,7,7]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderConv3d0"
    }

    public static void callModelBuilderConv3d1() {
        // @start region="callModelBuilderConv3d1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 8, 8, 8)); // before: FLOAT32[2, 1, 8, 8, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).conv3d(2, 2, 2, 2, Conv3dAttrs.defaults()).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 1, 8, 8, 8] -> F32[2,2,7,7,7]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderConv3d1"
    }

    public static void callModelBuilderConv3d2() {
        // @start region="callModelBuilderConv3d2"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 8, 8, 8)); // before: FLOAT32[2, 1, 8, 8, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).conv3d(2, 2, 2, 2, Conv3dAttrs.defaults(), true).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 1, 8, 8, 8] -> F32[2,2,7,7,7]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderConv3d2"
    }

    public static void callModelBuilderMaxPool1d0() {
        // @start region="callModelBuilderMaxPool1d0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 8)); // before: FLOAT32[2, 1, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).maxPool1d(2).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 1, 8] -> F32[2,1,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderMaxPool1d0"
    }

    public static void callModelBuilderMaxPool1d1() {
        // @start region="callModelBuilderMaxPool1d1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 8)); // before: FLOAT32[2, 1, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).maxPool1d(new MaxPool1dAttrs(2, 2, 0, 1, false)).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 1, 8] -> F32[2,1,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderMaxPool1d1"
    }

    public static void callModelBuilderMaxPool2d0() {
        // @start region="callModelBuilderMaxPool2d0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 8, 8)); // before: FLOAT32[2, 1, 8, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).maxPool2d(2, 2).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 1, 8, 8] -> F32[2,1,4,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderMaxPool2d0"
    }

    public static void callModelBuilderMaxPool2d1() {
        // @start region="callModelBuilderMaxPool2d1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 8, 8)); // before: FLOAT32[2, 1, 8, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).maxPool2d(new MaxPool2dAttrs(2, 2, 2, 2, 0, 0, 1, 1, false)).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 1, 8, 8] -> F32[2,1,4,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderMaxPool2d1"
    }

    public static void callModelBuilderMaxPool3d0() {
        // @start region="callModelBuilderMaxPool3d0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 8, 8, 8)); // before: FLOAT32[2, 1, 8, 8, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).maxPool3d(2, 2, 2).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 1, 8, 8, 8] -> F32[2,1,4,4,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderMaxPool3d0"
    }

    public static void callModelBuilderMaxPool3d1() {
        // @start region="callModelBuilderMaxPool3d1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 8, 8, 8)); // before: FLOAT32[2, 1, 8, 8, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).maxPool3d(new MaxPool3dAttrs(2, 2, 2, 2, 2, 2, 0, 0, 0, 1, 1, 1, false)).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 1, 8, 8, 8] -> F32[2,1,4,4,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderMaxPool3d1"
    }

    public static void callModelBuilderAveragePool1d0() {
        // @start region="callModelBuilderAveragePool1d0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 8)); // before: FLOAT32[2, 1, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).averagePool1d(2).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 1, 8] -> F32[2,1,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderAveragePool1d0"
    }

    public static void callModelBuilderAveragePool1d1() {
        // @start region="callModelBuilderAveragePool1d1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 8)); // before: FLOAT32[2, 1, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).averagePool1d(new AveragePool1dAttrs(2, 2, 0, 1, false)).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 1, 8] -> F32[2,1,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderAveragePool1d1"
    }

    public static void callModelBuilderAveragePool2d0() {
        // @start region="callModelBuilderAveragePool2d0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 8, 8)); // before: FLOAT32[2, 1, 8, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).averagePool2d(2, 2).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 1, 8, 8] -> F32[2,1,4,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderAveragePool2d0"
    }

    public static void callModelBuilderAveragePool2d1() {
        // @start region="callModelBuilderAveragePool2d1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 8, 8)); // before: FLOAT32[2, 1, 8, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).averagePool2d(new AveragePool2dAttrs(2, 2, 2, 2, 0, 0, 1, 1, false)).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 1, 8, 8] -> F32[2,1,4,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderAveragePool2d1"
    }

    public static void callModelBuilderAveragePool3d0() {
        // @start region="callModelBuilderAveragePool3d0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 8, 8, 8)); // before: FLOAT32[2, 1, 8, 8, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).averagePool3d(2, 2, 2).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 1, 8, 8, 8] -> F32[2,1,4,4,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderAveragePool3d0"
    }

    public static void callModelBuilderAveragePool3d1() {
        // @start region="callModelBuilderAveragePool3d1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 8, 8, 8)); // before: FLOAT32[2, 1, 8, 8, 8]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).averagePool3d(new AveragePool3dAttrs(2, 2, 2, 2, 2, 2, 0, 0, 0, 1, 1, 1, false)).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 1, 8, 8, 8] -> F32[2,1,4,4,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderAveragePool3d1"
    }

    public static void callModelBuilderFlatten0() {
        // @start region="callModelBuilderFlatten0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).flatten().build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2, 3] -> the same logical shape. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderFlatten0"
    }

    public static void callModelBuilderRnn0() {
        // @start region="callModelBuilderRnn0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Model.builder().input(input).rnn(4).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> dense F32[4,2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderRnn0"
    }

    public static void callModelBuilderGru0() {
        // @start region="callModelBuilderGru0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Model.builder().input(input).gru(4).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> dense F32[4,2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderGru0"
    }

    public static void callModelBuilderLstm0() {
        // @start region="callModelBuilderLstm0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Model.builder().input(input).lstm(4).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> dense F32[4,2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderLstm0"
    }

    public static void callModelBuilderRnn1() {
        // @start region="callModelBuilderRnn1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Model.builder().input(input).rnn(recurrent).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> dense F32[4,2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderRnn1"
    }

    public static void callModelBuilderGru1() {
        // @start region="callModelBuilderGru1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Model.builder().input(input).gru(recurrent).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> dense F32[4,2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderGru1"
    }

    public static void callModelBuilderLstm1() {
        // @start region="callModelBuilderLstm1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Model.builder().input(input).lstm(recurrent).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> dense F32[4,2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderLstm1"
    }

    public static void callModelBuilderRnnScan0() {
        // @start region="callModelBuilderRnnScan0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Model.builder().input(input).rnnScan(4).buildWithLengths();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> dense F32[4,2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderRnnScan0"
    }

    public static void callModelBuilderGruScan0() {
        // @start region="callModelBuilderGruScan0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Model.builder().input(input).gruScan(4).buildWithLengths();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> dense F32[4,2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderGruScan0"
    }

    public static void callModelBuilderLstmScan0() {
        // @start region="callModelBuilderLstmScan0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Model.builder().input(input).lstmScan(4).buildWithLengths();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> dense F32[4,2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderLstmScan0"
    }

    public static void callModelBuilderRnnScan1() {
        // @start region="callModelBuilderRnnScan1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Model.builder().input(input).rnnScan(recurrent).buildWithLengths();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> dense F32[4,2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderRnnScan1"
    }

    public static void callModelBuilderGruScan1() {
        // @start region="callModelBuilderGruScan1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Model.builder().input(input).gruScan(recurrent).buildWithLengths();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> dense F32[4,2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderGruScan1"
    }

    public static void callModelBuilderLstmScan1() {
        // @start region="callModelBuilderLstmScan1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        RecurrentOptions recurrent = new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO);
        Model model = Model.builder().input(input).lstmScan(recurrent).buildWithLengths();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> dense F32[4,2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderLstmScan1"
    }

    public static void callModelBuilderFinalHidden0() {
        // @start region="callModelBuilderFinalHidden0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).gruScan(4).finalHidden().buildWithLengths();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> F32[2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderFinalHidden0"
    }

    public static void callModelBuilderLastTimeStep0() {
        // @start region="callModelBuilderLastTimeStep0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).lastTimeStep().build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] -> F32[2,3]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderLastTimeStep0"
    }

    public static void callModelBuilderBuild0() {
        // @start region="callModelBuilderBuild0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: FLOAT32[2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).linear(4).build();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[2,3] -> F32[2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderBuild0"
    }

    public static void callModelBuilderBuildWithLengths0() {
        // @start region="callModelBuilderBuildWithLengths0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)); // before: FLOAT32[4, 2, 3]
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Layers.Options init = Layers.Options.defaults(7); // seeded Glorot weights and zero biases
        Model model = Model.builder().input(input).rnnScan(4).buildWithLengths();
        StateSnapshot initial = model.initialState(); // actual detached parameter bytes; default biases are zero
        // After: F32[4,2,3] and INT64[2] lengths -> F32[4,2,4]. These are declared output shapes, not an implicit execution.
        // Bind initial and runtime inputs explicitly at execution; no device upload occurs above.
        // @end region="callModelBuilderBuildWithLengths0"
    }

    public static void callModelBuilder0() {
        // @start region="callModelBuilder0"
        ModelBuilder builder = Model.builder(); // initially no input, state or runtime
        Model model = builder.input(DataType.FLOAT32, 2, 3).linear(4).build();
        StateSnapshot initial = model.initialState(); // weight[4,3], zero bias[4]; output F32[2,4]
        // @end region="callModelBuilder0"
    }

    public static void callModelDefine0() {
        // @start region="callModelDefine0"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: F32[2,3]
        Tensor gain = Tensor.input(DataType.FLOAT32, Shape.of(3)); // symbolic parameter declaration
        StateSchema schema = new StateSchema(List.of(new StateEntry("gain/scale", StateRole.PARAMETER, gain.descriptor())));
        Map<String, Tensor> bindings = Map.of("gain/scale", gain);
        Model.Definition definition = (xs, state, mode) -> ForwardResult.of(xs.getFirst().mul(state.get("gain/scale")));
        Model model = Model.define(PrecisionPolicy.FLOAT32, List.of(input), schema, bindings, definition);
        StateSnapshot initial = model.initialState(Map.of("gain/scale", Initializers.ones().initialize(schema.entry("gain/scale"), 7))); // actual [1,1,1]
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2));
        Tensor output = model.forward(x); // after: F32[2,3]; twos when executed with initial explicitly fed
        // The definition is pure: construction and forward do not read initial or upload it.
        // @end region="callModelDefine0"
    }

    public static void callModelDefine1() {
        // @start region="callModelDefine1"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: F32[2,3]
        Tensor gain = Tensor.input(DataType.FLOAT32, Shape.of(3)); // symbolic parameter declaration
        StateSchema schema = new StateSchema(List.of(new StateEntry("gain/scale", StateRole.PARAMETER, gain.descriptor())));
        Map<String, Tensor> bindings = Map.of("gain/scale", gain);
        Model.Definition definition = (xs, state, mode) -> ForwardResult.of(xs.getFirst().mul(state.get("gain/scale")));
        StateSnapshot supplied = StateSnapshot.of(schema, Map.of("gain/scale", Initializers.ones().initialize(schema.entry("gain/scale"), 7)));
        Model model = Model.define(PrecisionPolicy.FLOAT32, List.of(input), schema, bindings, supplied, definition);
        StateSnapshot initial = model.initialState(); // detached F32[3]=[1,1,1]
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2));
        Tensor output = model.forward(x); // after: F32[2,3]; twos when executed with initial explicitly fed
        // The definition is pure: construction and forward do not read initial or upload it.
        // @end region="callModelDefine1"
    }

    public static void callModelDefine2() {
        // @start region="callModelDefine2"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)); // before: F32[2,3]
        Tensor gain = Tensor.input(DataType.FLOAT32, Shape.of(3)); // symbolic parameter declaration
        StateSchema schema = new StateSchema(List.of(new StateEntry("gain/scale", StateRole.PARAMETER, gain.descriptor())));
        Map<String, Tensor> bindings = Map.of("gain/scale", gain);
        Model.Definition definition = (xs, state, mode) -> ForwardResult.of(xs.getFirst().mul(state.get("gain/scale")));
        Map<String, Model.Initialization> recipes = Map.of("gain/scale", new Model.Initialization(Initializers.ones(), 7));
        Model model = Model.define(PrecisionPolicy.FLOAT32, List.of(input), schema, bindings, recipes, definition);
        StateSnapshot initial = model.initialState(); // detached F32[3]=[1,1,1]
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2));
        Tensor output = model.forward(x); // after: F32[2,3]; twos when executed with initial explicitly fed
        // The definition is pure: construction and forward do not read initial or upload it.
        // @end region="callModelDefine2"
    }

    public static void callModelPrecision0() {
        // @start region="callModelPrecision0"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3).named("dense").linear(3).build();
        StateSnapshot initial = model.initialState(); // detached F32 weight[3,3] and zero bias[3]
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2)); // before: F32[2,3] twos
        var result = model.precision();
        // After: activation output remains F32[2,3]; descriptor/selection/state APIs return their explicit metadata or detached values.
        // initial is never implicitly consumed by a symbolic forward; execution binds it separately.
        // @end region="callModelPrecision0"
    }

    public static void callModelInputDescriptors0() {
        // @start region="callModelInputDescriptors0"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3).named("dense").linear(3).build();
        StateSnapshot initial = model.initialState(); // detached F32 weight[3,3] and zero bias[3]
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2)); // before: F32[2,3] twos
        var result = model.inputDescriptors();
        // After: activation output remains F32[2,3]; descriptor/selection/state APIs return their explicit metadata or detached values.
        // initial is never implicitly consumed by a symbolic forward; execution binds it separately.
        // @end region="callModelInputDescriptors0"
    }

    public static void callModelOutputDescriptors0() {
        // @start region="callModelOutputDescriptors0"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3).named("dense").linear(3).build();
        StateSnapshot initial = model.initialState(); // detached F32 weight[3,3] and zero bias[3]
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2)); // before: F32[2,3] twos
        var result = model.outputDescriptors();
        // After: activation output remains F32[2,3]; descriptor/selection/state APIs return their explicit metadata or detached values.
        // initial is never implicitly consumed by a symbolic forward; execution binds it separately.
        // @end region="callModelOutputDescriptors0"
    }

    public static void callModelInputDescriptor0() {
        // @start region="callModelInputDescriptor0"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3).named("dense").linear(3).build();
        StateSnapshot initial = model.initialState(); // detached F32 weight[3,3] and zero bias[3]
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2)); // before: F32[2,3] twos
        var result = model.inputDescriptor();
        // After: activation output remains F32[2,3]; descriptor/selection/state APIs return their explicit metadata or detached values.
        // initial is never implicitly consumed by a symbolic forward; execution binds it separately.
        // @end region="callModelInputDescriptor0"
    }

    public static void callModelOutputDescriptor0() {
        // @start region="callModelOutputDescriptor0"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3).named("dense").linear(3).build();
        StateSnapshot initial = model.initialState(); // detached F32 weight[3,3] and zero bias[3]
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2)); // before: F32[2,3] twos
        var result = model.outputDescriptor();
        // After: activation output remains F32[2,3]; descriptor/selection/state APIs return their explicit metadata or detached values.
        // initial is never implicitly consumed by a symbolic forward; execution binds it separately.
        // @end region="callModelOutputDescriptor0"
    }

    public static void callModelSchema0() {
        // @start region="callModelSchema0"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3).named("dense").linear(3).build();
        StateSnapshot initial = model.initialState(); // detached F32 weight[3,3] and zero bias[3]
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2)); // before: F32[2,3] twos
        var result = model.schema();
        // After: activation output remains F32[2,3]; descriptor/selection/state APIs return their explicit metadata or detached values.
        // initial is never implicitly consumed by a symbolic forward; execution binds it separately.
        // @end region="callModelSchema0"
    }

    public static void callModelStateInputs0() {
        // @start region="callModelStateInputs0"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3).named("dense").linear(3).build();
        StateSnapshot initial = model.initialState(); // detached F32 weight[3,3] and zero bias[3]
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2)); // before: F32[2,3] twos
        var result = model.stateInputs();
        // After: activation output remains F32[2,3]; descriptor/selection/state APIs return their explicit metadata or detached values.
        // initial is never implicitly consumed by a symbolic forward; execution binds it separately.
        // @end region="callModelStateInputs0"
    }

    public static void callModelParameters0() {
        // @start region="callModelParameters0"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3).named("dense").linear(3).build();
        StateSnapshot initial = model.initialState(); // detached F32 weight[3,3] and zero bias[3]
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2)); // before: F32[2,3] twos
        var result = model.parameters();
        // After: activation output remains F32[2,3]; descriptor/selection/state APIs return their explicit metadata or detached values.
        // initial is never implicitly consumed by a symbolic forward; execution binds it separately.
        // @end region="callModelParameters0"
    }

    public static void callModelTrainableParameters0() {
        // @start region="callModelTrainableParameters0"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3).named("dense").linear(3).build();
        StateSnapshot initial = model.initialState(); // detached F32 weight[3,3] and zero bias[3]
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2)); // before: F32[2,3] twos
        var result = model.trainableParameters();
        // After: activation output remains F32[2,3]; descriptor/selection/state APIs return their explicit metadata or detached values.
        // initial is never implicitly consumed by a symbolic forward; execution binds it separately.
        // @end region="callModelTrainableParameters0"
    }

    public static void callModelWithTrainableParameters0() {
        // @start region="callModelWithTrainableParameters0"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3).named("dense").linear(3).build();
        StateSnapshot initial = model.initialState(); // detached F32 weight[3,3] and zero bias[3]
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2)); // before: F32[2,3] twos
        var result = model.withTrainableParameters(List.of());
        // After: activation output remains F32[2,3]; descriptor/selection/state APIs return their explicit metadata or detached values.
        // initial is never implicitly consumed by a symbolic forward; execution binds it separately.
        StateSnapshot resultInitial = result.initialState(); // detached bytes for the returned model view
        // @end region="callModelWithTrainableParameters0"
    }

    public static void callModelWithInitialization0() {
        // @start region="callModelWithInitialization0"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3).named("dense").linear(3).build();
        StateSnapshot initial = model.initialState(); // detached F32 weight[3,3] and zero bias[3]
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2)); // before: F32[2,3] twos
        var result = model.withInitialization("dense/weight", Initializers.ones(), 7);
        // After: activation output remains F32[2,3]; descriptor/selection/state APIs return their explicit metadata or detached values.
        // initial is never implicitly consumed by a symbolic forward; execution binds it separately.
        StateSnapshot resultInitial = result.initialState(); // detached bytes for the returned model view
        // @end region="callModelWithInitialization0"
    }

    public static void callModelInitializations0() {
        // @start region="callModelInitializations0"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3).named("dense").linear(3).build();
        StateSnapshot initial = model.initialState(); // detached F32 weight[3,3] and zero bias[3]
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2)); // before: F32[2,3] twos
        var result = model.initializations();
        // After: activation output remains F32[2,3]; descriptor/selection/state APIs return their explicit metadata or detached values.
        // initial is never implicitly consumed by a symbolic forward; execution binds it separately.
        // @end region="callModelInitializations0"
    }

    public static void callModelLayers0() {
        // @start region="callModelLayers0"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3).named("dense").linear(3).build();
        StateSnapshot initial = model.initialState(); // detached F32 weight[3,3] and zero bias[3]
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2)); // before: F32[2,3] twos
        var result = model.layers();
        // After: activation output remains F32[2,3]; descriptor/selection/state APIs return their explicit metadata or detached values.
        // initial is never implicitly consumed by a symbolic forward; execution binds it separately.
        // @end region="callModelLayers0"
    }

    public static void callModelStructure0() {
        // @start region="callModelStructure0"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3).named("dense").linear(3).build();
        StateSnapshot initial = model.initialState(); // detached F32 weight[3,3] and zero bias[3]
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2)); // before: F32[2,3] twos
        var result = model.structure();
        // After: activation output remains F32[2,3]; descriptor/selection/state APIs return their explicit metadata or detached values.
        // initial is never implicitly consumed by a symbolic forward; execution binds it separately.
        // @end region="callModelStructure0"
    }

    public static void callModelWithInspection0() {
        // @start region="callModelWithInspection0"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3).named("dense").linear(3).build();
        StateSnapshot initial = model.initialState(); // detached F32 weight[3,3] and zero bias[3]
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2)); // before: F32[2,3] twos
        var result = model.withInspection(model.layers(), model.structure());
        // After: activation output remains F32[2,3]; descriptor/selection/state APIs return their explicit metadata or detached values.
        // initial is never implicitly consumed by a symbolic forward; execution binds it separately.
        StateSnapshot resultInitial = result.initialState(); // detached bytes for the returned model view
        // @end region="callModelWithInspection0"
    }

    public static void callModelSummary0() {
        // @start region="callModelSummary0"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3).named("dense").linear(3).build();
        StateSnapshot initial = model.initialState(); // detached F32 weight[3,3] and zero bias[3]
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2)); // before: F32[2,3] twos
        var result = model.summary();
        // After: activation output remains F32[2,3]; descriptor/selection/state APIs return their explicit metadata or detached values.
        // initial is never implicitly consumed by a symbolic forward; execution binds it separately.
        // @end region="callModelSummary0"
    }

    public static void callModelForward0() {
        // @start region="callModelForward0"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3).named("dense").linear(3).build();
        StateSnapshot initial = model.initialState(); // detached F32 weight[3,3] and zero bias[3]
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2)); // before: F32[2,3] twos
        var result = model.forward(x);
        // After: activation output remains F32[2,3]; descriptor/selection/state APIs return their explicit metadata or detached values.
        // initial is never implicitly consumed by a symbolic forward; execution binds it separately.
        // @end region="callModelForward0"
    }

    public static void callModelForward1() {
        // @start region="callModelForward1"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3).named("dense").linear(3).build();
        StateSnapshot initial = model.initialState(); // detached F32 weight[3,3] and zero bias[3]
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2)); // before: F32[2,3] twos
        var result = model.forward(List.of(x));
        // After: activation output remains F32[2,3]; descriptor/selection/state APIs return their explicit metadata or detached values.
        // initial is never implicitly consumed by a symbolic forward; execution binds it separately.
        // @end region="callModelForward1"
    }

    public static void callModelForward2() {
        // @start region="callModelForward2"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3).named("dense").linear(3).build();
        StateSnapshot initial = model.initialState(); // detached F32 weight[3,3] and zero bias[3]
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2)); // before: F32[2,3] twos
        var result = model.forward(x, ForwardMode.TRAINING);
        // After: activation output remains F32[2,3]; descriptor/selection/state APIs return their explicit metadata or detached values.
        // initial is never implicitly consumed by a symbolic forward; execution binds it separately.
        // @end region="callModelForward2"
    }

    public static void callModelForward3() {
        // @start region="callModelForward3"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3).named("dense").linear(3).build();
        StateSnapshot initial = model.initialState(); // detached F32 weight[3,3] and zero bias[3]
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2)); // before: F32[2,3] twos
        var result = model.forward(List.of(x), ForwardMode.TRAINING);
        // After: activation output remains F32[2,3]; descriptor/selection/state APIs return their explicit metadata or detached values.
        // initial is never implicitly consumed by a symbolic forward; execution binds it separately.
        // @end region="callModelForward3"
    }

    public static void callModelForward4() {
        // @start region="callModelForward4"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3).named("dense").linear(3).build();
        StateSnapshot initial = model.initialState(); // detached F32 weight[3,3] and zero bias[3]
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2)); // before: F32[2,3] twos
        var result = model.forward(List.of(x), model.stateInputs(), ForwardMode.TRAINING);
        // After: activation output remains F32[2,3]; descriptor/selection/state APIs return their explicit metadata or detached values.
        // initial is never implicitly consumed by a symbolic forward; execution binds it separately.
        // @end region="callModelForward4"
    }

    public static void callModelThen0() {
        // @start region="callModelThen0"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3).named("dense").linear(3).build();
        StateSnapshot initial = model.initialState(); // detached F32 weight[3,3] and zero bias[3]
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2)); // before: F32[2,3] twos
        var result = model.then(v -> v.relu());
        // After: activation output remains F32[2,3]; descriptor/selection/state APIs return their explicit metadata or detached values.
        // initial is never implicitly consumed by a symbolic forward; execution binds it separately.
        StateSnapshot resultInitial = result.initialState(); // detached bytes for the returned model view
        // @end region="callModelThen0"
    }

    public static void callModelInitialState0() {
        // @start region="callModelInitialState0"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3).named("dense").linear(3).build();
        StateSnapshot initial = model.initialState(); // detached F32 weight[3,3] and zero bias[3]
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2)); // before: F32[2,3] twos
        var result = model.initialState();
        // After: activation output remains F32[2,3]; descriptor/selection/state APIs return their explicit metadata or detached values.
        // initial is never implicitly consumed by a symbolic forward; execution binds it separately.
        // @end region="callModelInitialState0"
    }

    public static void callModelInitialState1() {
        // @start region="callModelInitialState1"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3).named("dense").linear(3).build();
        StateSnapshot initial = model.initialState(); // detached F32 weight[3,3] and zero bias[3]
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2)); // before: F32[2,3] twos
        var result = model.initialState(Map.of("dense/bias", Initializers.ones().initialize(model.schema().entry("dense/bias"), 7)));
        // After: activation output remains F32[2,3]; descriptor/selection/state APIs return their explicit metadata or detached values.
        // initial is never implicitly consumed by a symbolic forward; execution binds it separately.
        // @end region="callModelInitialState1"
    }

    public static void callInitializersZeros0() {
        // @start region="callInitializersZeros0"
        Shape shape = Shape.of(2, 3); // before: declaration only, six logical F32 elements
        var recipe = Initializers.zeros();
        Tensor symbolic = recipe.initialize(shape, DataType.FLOAT32, 7); // after: symbolic F32[2,3]
        StateEntry entry = new StateEntry("weight", StateRole.PARAMETER, new TensorDescriptor(DataType.FLOAT32, shape));
        byte[] bytes = recipe.initialize(entry, 7); // actual 24 detached native-order host bytes
        // Every host and symbolic mathematical lane is zero.
        // Random host and graph streams are independently deterministic, not bitwise identical.
        // @end region="callInitializersZeros0"
    }

    public static void callInitializersOnes0() {
        // @start region="callInitializersOnes0"
        Shape shape = Shape.of(2, 3); // before: declaration only, six logical F32 elements
        var recipe = Initializers.ones();
        Tensor symbolic = recipe.initialize(shape, DataType.FLOAT32, 7); // after: symbolic F32[2,3]
        StateEntry entry = new StateEntry("weight", StateRole.PARAMETER, new TensorDescriptor(DataType.FLOAT32, shape));
        byte[] bytes = recipe.initialize(entry, 7); // actual 24 detached native-order host bytes
        // Every host and symbolic mathematical lane is one.
        // Random host and graph streams are independently deterministic, not bitwise identical.
        // @end region="callInitializersOnes0"
    }

    public static void callInitializersConstant1() {
        // @start region="callInitializersConstant1"
        Shape shape = Shape.of(2, 3); // before: declaration only, six logical F32 elements
        var recipe = Initializers.constant(2);
        Tensor symbolic = recipe.initialize(shape, DataType.FLOAT32, 7); // after: symbolic F32[2,3]
        StateEntry entry = new StateEntry("weight", StateRole.PARAMETER, new TensorDescriptor(DataType.FLOAT32, shape));
        byte[] bytes = recipe.initialize(entry, 7); // actual 24 detached native-order host bytes
        // Every host and symbolic mathematical lane is two.
        // Random host and graph streams are independently deterministic, not bitwise identical.
        // @end region="callInitializersConstant1"
    }

    public static void callInitializersNormal2() {
        // @start region="callInitializersNormal2"
        Shape shape = Shape.of(2, 3); // before: declaration only, six logical F32 elements
        var recipe = Initializers.normal(0, .5);
        Tensor symbolic = recipe.initialize(shape, DataType.FLOAT32, 7); // after: symbolic F32[2,3]
        StateEntry entry = new StateEntry("weight", StateRole.PARAMETER, new TensorDescriptor(DataType.FLOAT32, shape));
        byte[] bytes = recipe.initialize(entry, 7); // actual 24 detached native-order host bytes
        // Mean 0, standard deviation .5; seed 7 is explicit.
        // Random host and graph streams are independently deterministic, not bitwise identical.
        // @end region="callInitializersNormal2"
    }

    public static void callInitializersUniform2() {
        // @start region="callInitializersUniform2"
        Shape shape = Shape.of(2, 3); // before: declaration only, six logical F32 elements
        var recipe = Initializers.uniform(-1, 1);
        Tensor symbolic = recipe.initialize(shape, DataType.FLOAT32, 7); // after: symbolic F32[2,3]
        StateEntry entry = new StateEntry("weight", StateRole.PARAMETER, new TensorDescriptor(DataType.FLOAT32, shape));
        byte[] bytes = recipe.initialize(entry, 7); // actual 24 detached native-order host bytes
        // Uniform bounds are [-1,1); seed 7 is explicit.
        // Random host and graph streams are independently deterministic, not bitwise identical.
        // @end region="callInitializersUniform2"
    }

    public static void callInitializersGlorotUniform0() {
        // @start region="callInitializersGlorotUniform0"
        Shape shape = Shape.of(2, 3); // before: declaration only, six logical F32 elements
        var recipe = Initializers.glorotUniform().forFans(3, 2);
        Tensor symbolic = recipe.initialize(shape, DataType.FLOAT32, 7); // after: symbolic F32[2,3]
        StateEntry entry = new StateEntry("weight", StateRole.PARAMETER, new TensorDescriptor(DataType.FLOAT32, shape));
        byte[] bytes = recipe.initialize(entry, 7); // actual 24 detached native-order host bytes
        // Fans (3,2) imply symmetric half-width sqrt(6/5).
        // Random host and graph streams are independently deterministic, not bitwise identical.
        // @end region="callInitializersGlorotUniform0"
    }

    public static void callInitializersGlorotNormal0() {
        // @start region="callInitializersGlorotNormal0"
        Shape shape = Shape.of(2, 3); // before: declaration only, six logical F32 elements
        var recipe = Initializers.glorotNormal().forFans(3, 2);
        Tensor symbolic = recipe.initialize(shape, DataType.FLOAT32, 7); // after: symbolic F32[2,3]
        StateEntry entry = new StateEntry("weight", StateRole.PARAMETER, new TensorDescriptor(DataType.FLOAT32, shape));
        byte[] bytes = recipe.initialize(entry, 7); // actual 24 detached native-order host bytes
        // Fans (3,2) imply zero mean and standard deviation sqrt(2/5).
        // Random host and graph streams are independently deterministic, not bitwise identical.
        // @end region="callInitializersGlorotNormal0"
    }

    public static void callInitializersKaimingReluNormal0() {
        // @start region="callInitializersKaimingReluNormal0"
        Shape shape = Shape.of(2, 3); // before: declaration only, six logical F32 elements
        var recipe = Initializers.kaimingReluNormal().forFans(3, 2);
        Tensor symbolic = recipe.initialize(shape, DataType.FLOAT32, 7); // after: symbolic F32[2,3]
        StateEntry entry = new StateEntry("weight", StateRole.PARAMETER, new TensorDescriptor(DataType.FLOAT32, shape));
        byte[] bytes = recipe.initialize(entry, 7); // actual 24 detached native-order host bytes
        // Fan-in 3 implies zero mean and standard deviation sqrt(2/3).
        // Random host and graph streams are independently deterministic, not bitwise identical.
        // @end region="callInitializersKaimingReluNormal0"
    }

    public static void callInitializersKaimingReluUniform0() {
        // @start region="callInitializersKaimingReluUniform0"
        Shape shape = Shape.of(2, 3); // before: declaration only, six logical F32 elements
        var recipe = Initializers.kaimingReluUniform().forFans(3, 2);
        Tensor symbolic = recipe.initialize(shape, DataType.FLOAT32, 7); // after: symbolic F32[2,3]
        StateEntry entry = new StateEntry("weight", StateRole.PARAMETER, new TensorDescriptor(DataType.FLOAT32, shape));
        byte[] bytes = recipe.initialize(entry, 7); // actual 24 detached native-order host bytes
        // Fan-in 3 implies symmetric half-width sqrt(2).
        // Random host and graph streams are independently deterministic, not bitwise identical.
        // @end region="callInitializersKaimingReluUniform0"
    }

    public static void callInitializersGlorotUniform2() {
        // @start region="callInitializersGlorotUniform2"
        Shape shape = Shape.of(2, 3); // before: declaration only, six logical F32 elements
        var recipe = Initializers.glorotUniform(3, 2);
        Tensor symbolic = recipe.initialize(shape, DataType.FLOAT32, 7); // after: symbolic F32[2,3]
        StateEntry entry = new StateEntry("weight", StateRole.PARAMETER, new TensorDescriptor(DataType.FLOAT32, shape));
        byte[] bytes = recipe.initialize(entry, 7); // actual 24 detached native-order host bytes
        // Fans (3,2) imply symmetric half-width sqrt(6/5).
        // Random host and graph streams are independently deterministic, not bitwise identical.
        // @end region="callInitializersGlorotUniform2"
    }

    public static void callInitializersGlorotNormal2() {
        // @start region="callInitializersGlorotNormal2"
        Shape shape = Shape.of(2, 3); // before: declaration only, six logical F32 elements
        var recipe = Initializers.glorotNormal(3, 2);
        Tensor symbolic = recipe.initialize(shape, DataType.FLOAT32, 7); // after: symbolic F32[2,3]
        StateEntry entry = new StateEntry("weight", StateRole.PARAMETER, new TensorDescriptor(DataType.FLOAT32, shape));
        byte[] bytes = recipe.initialize(entry, 7); // actual 24 detached native-order host bytes
        // Fans (3,2) imply zero mean and standard deviation sqrt(2/5).
        // Random host and graph streams are independently deterministic, not bitwise identical.
        // @end region="callInitializersGlorotNormal2"
    }

    public static void callInitializersKaimingReluNormal1() {
        // @start region="callInitializersKaimingReluNormal1"
        Shape shape = Shape.of(2, 3); // before: declaration only, six logical F32 elements
        var recipe = Initializers.kaimingReluNormal(3);
        Tensor symbolic = recipe.initialize(shape, DataType.FLOAT32, 7); // after: symbolic F32[2,3]
        StateEntry entry = new StateEntry("weight", StateRole.PARAMETER, new TensorDescriptor(DataType.FLOAT32, shape));
        byte[] bytes = recipe.initialize(entry, 7); // actual 24 detached native-order host bytes
        // Fan-in 3 implies zero mean and standard deviation sqrt(2/3).
        // Random host and graph streams are independently deterministic, not bitwise identical.
        // @end region="callInitializersKaimingReluNormal1"
    }

    public static void callInitializersKaimingReluUniform1() {
        // @start region="callInitializersKaimingReluUniform1"
        Shape shape = Shape.of(2, 3); // before: declaration only, six logical F32 elements
        var recipe = Initializers.kaimingReluUniform(3);
        Tensor symbolic = recipe.initialize(shape, DataType.FLOAT32, 7); // after: symbolic F32[2,3]
        StateEntry entry = new StateEntry("weight", StateRole.PARAMETER, new TensorDescriptor(DataType.FLOAT32, shape));
        byte[] bytes = recipe.initialize(entry, 7); // actual 24 detached native-order host bytes
        // Fan-in 3 implies symmetric half-width sqrt(2).
        // Random host and graph streams are independently deterministic, not bitwise identical.
        // @end region="callInitializersKaimingReluUniform1"
    }

    public static void callInitializersRng0() {
        // @start region="callInitializersRng0"
        StateEntry entry = new StateEntry("rng", StateRole.RNG, new TensorDescriptor(DataType.INT64, Shape.of(2)));
        byte[] bytes = Initializers.rng().initialize(entry, 7); // actual native-order INT64[2]=[7,0]
        Tensor symbolic = Initializers.rng().initialize(Shape.of(2), DataType.INT64, 7); // same descriptor, no bytes on Tensor
        // @end region="callInitializersRng0"
    }

    public static void layersOptions() {
        // @start region="layersOptions"
        Layers.Options defaults = Layers.Options.defaults(7); // Glorot weights, zero biases
        Layers.Options explicit = new Layers.Options(7, Initializers.kaimingReluNormal(), Initializers.zeros());
        Model model = Layers.linear("dense", new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)), 4, true, PrecisionPolicy.FLOAT32, explicit);
        StateSnapshot initial = model.initialState(); // before F32[2,3], after F32[2,4]; actual weight[4,3], zero bias[4]
        long seed = explicit.seed();
        var weightPolicy = explicit.weights();
        var biasRecipe = explicit.biases();
        // @end region="layersOptions"
    }

    public static void attentionOptions() {
        // @start region="attentionOptions"
        Attention.Options defaults = Attention.Options.defaults(2, PrecisionPolicy.FLOAT32, 7);
        Attention.Options configured = new Attention.Options(2, true, false, 0, Attention.Mask.NONE, false, 10000, false,
                PrecisionPolicy.FLOAT32, Layers.Options.defaults(7));
        configured = configured.bias(false).causal(true).dropout(.1).mask(Attention.Mask.PADDING)
                .rotary(true).rotaryBase(1000).returnWeights(true).initialization(Layers.Options.defaults(8));
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8));
        Model model = Attention.self("attention", input, configured);
        StateSnapshot initial = model.initialState(); // projection weights F32[8,8]; independent attention RNG
        // Before: F32[2,4,8] and BOOL[2,4]. After: F32[2,4,8], dropped/rescaled weights[2,2,4,4].
        // @end region="attentionOptions"
    }

    public static void feedForwardOptions() {
        // @start region="feedForwardOptions"
        FeedForward.Options defaults = FeedForward.Options.defaults(16, PrecisionPolicy.FLOAT32, 7);
        FeedForward.Options configured = new FeedForward.Options(16, FeedForward.Activation.GELU, true, 0,
                PrecisionPolicy.FLOAT32, Layers.Options.defaults(7));
        configured = configured.activation(FeedForward.Activation.SWIGLU).bias(false).dropout(.1)
                .initialization(Layers.Options.defaults(8));
        Model model = FeedForward.create("ff", new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8)), configured);
        StateSnapshot initial = model.initialState(); // value/gate[16,8], output[8,16], hidden RNG
        // Before and after: F32[2,4,8]; hidden branch F32[2,4,16], no affine biases.
        // @end region="feedForwardOptions"
    }

    public static void encoderOptions() {
        // @start region="encoderOptions"
        TransformerEncoder.Options defaults = TransformerEncoder.Options.defaults(2, 16, PrecisionPolicy.FLOAT32, 7);
        TransformerEncoder.Options configured = new TransformerEncoder.Options(2, 16, TransformerNormalization.LAYER_NORM,
                FeedForward.Activation.GELU, 0, 0, false, false, false, 10000, 1e-5,
                PrecisionPolicy.FLOAT32, Layers.Options.defaults(7));
        configured = configured.normalization(TransformerNormalization.RMS_NORM).feedForward(FeedForward.Activation.SWIGLU)
                .dropout(.1).attentionDropout(.2).paddingMask(true).rotary(true).rotaryBase(1000)
                .epsilon(1e-4).initialization(Layers.Options.defaults(8)).causal(true);
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8));
        Model model = TransformerEncoder.create("block", input, configured);
        StateSnapshot initial = model.initialState(); // parameters plus separate hidden/residual/probability RNG streams
        // Before: F32[2,4,8], BOOL[2,4] validity. After: F32[2,4,8]; .1 hidden/residual dropout, .2 probability dropout.
        // @end region="encoderOptions"
    }

    public static void decoderOptions() {
        // @start region="decoderOptions"
        TransformerDecoder.Options defaults = TransformerDecoder.Options.defaults(2, 16, PrecisionPolicy.FLOAT32, 7);
        TransformerDecoder.Options configured = new TransformerDecoder.Options(2, 16, TransformerNormalization.LAYER_NORM,
                FeedForward.Activation.GELU, 0, 0, false, false, 10000, 1e-5,
                PrecisionPolicy.FLOAT32, Layers.Options.defaults(7));
        configured = configured.normalization(TransformerNormalization.RMS_NORM).feedForward(FeedForward.Activation.SWIGLU)
                .dropout(.1).attentionDropout(.2).paddingMask(true).rotary(true).rotaryBase(1000)
                .epsilon(1e-4).initialization(Layers.Options.defaults(8));
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8));
        Model model = TransformerDecoder.create("block", input, configured);
        StateSnapshot initial = model.initialState(); // parameters plus separate hidden/residual/probability RNG streams
        // Before: F32[2,4,8], BOOL[2,4] validity. After: F32[2,4,8]; .1 hidden/residual dropout, .2 probability dropout.
        // @end region="decoderOptions"
    }

    public static void decoderWithoutMemory() {
        // @start region="decoderWithoutMemory"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8));
        TransformerDecoder.Options options = TransformerDecoder.Options.defaults(2, 16, PrecisionPolicy.FLOAT32, 7);
        Model model = TransformerDecoder.create("decoder", input, options);
        StateSnapshot initial = model.initialState(); // self-attention + MLP parameters; no cross-attention state
        Tensor output = model.forward(Tensor.full(Shape.of(2, 4, 8), ScalarValue.float32(1)));
        // Before and after: F32[2,4,8]. Self attention is causal; no implicit encoder memory or cache.
        // @end region="decoderWithoutMemory"
    }

    public static void positionsExplicit() {
        // @start region="positionsExplicit"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8));
        Model learned = Positions.learned("position", input, 16, true, true,
                PrecisionPolicy.FLOAT32, Layers.Options.defaults(7));
        StateSnapshot initial = learned.initialState(); // actual detached table F32[16,8]
        Tensor x = Tensor.full(Shape.of(2, 4, 8), ScalarValue.float32(1));
        Tensor positions = Tensor.full(Shape.of(2, 4), ScalarValue.int64(0)); // all rows select position zero
        Tensor valid = Tensor.full(Shape.of(2, 4), ScalarValue.bool(true));
        Tensor output = learned.forward(List.of(x, positions, valid)).getFirst(); // F32[2,4,8], x plus table row zero
        TensorDescriptor heads = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 2, 4, 4));
        Model rotary = Positions.rotaryModel(heads, true, true, 10000, PrecisionPolicy.FLOAT32);
        Model query = Positions.rotaryModel("query", heads, true, true, 10000, PrecisionPolicy.FLOAT32);
        assert query.structure().layer().name().equals("query");
        StateSnapshot empty = rotary.initialState(); // empty schema: no rotary parameters
        Tensor rotated = rotary.forward(List.of(Tensor.full(Shape.of(2, 2, 4, 4), ScalarValue.float32(1)), positions, valid)).getFirst();
        // Before and after: F32[2,2,4,4]; zero positions give the identity rotation mathematically.
        // @end region="positionsExplicit"
    }

    public static void linearInspection() {
        // @start region="linearInspection"
        Linear layer = new Linear("dense", 3, 4, true, PrecisionPolicy.FLOAT32);
        StateSchema schema = layer.schema();
        Map<String, Tensor> bindings = layer.stateInputs();
        List<String> names = layer.parameters();
        Tensor weight = layer.weight(); // original F32[4,3] input leaf
        Tensor bias = layer.bias().orElseThrow(); // original F32[4] input leaf
        PrecisionPolicy policy = layer.policy();
        StateSnapshot initial = StateSnapshot.of(schema, Map.of("dense/weight", Initializers.ones().initialize(schema.entry("dense/weight"), 7),
                "dense/bias", Initializers.zeros().initialize(schema.entry("dense/bias"), 7)));
        Tensor output = layer.forward(Tensor.full(Shape.of(2, 3), ScalarValue.float32(1)));
        // Before F32[2,3] ones; after F32[2,4], mathematically threes with initial explicitly bound at execution.
        // @end region="linearInspection"
    }

    public static void embeddingInspection() {
        // @start region="embeddingInspection"
        EmbeddingWeights table = EmbeddingWeights.copyOf(2, 3, new float[]{1,2,3,4,5,6});
        int rows = table.vocabularySize(); // 2
        int columns = table.embeddingSize(); // 3
        float[] copy = table.copyValues(); // independent [1,2,3,4,5,6], not a symbolic Tensor's storage
        Model model = Layers.embedding("tokens", new TensorDescriptor(DataType.INT64, Shape.of(2)))
                .pretrained(table).precision(PrecisionPolicy.FLOAT32).trainable(false).build();
        StateSnapshot initial = model.initialState(); // actual F32[2,3] rows, not uploaded to a device
        // Before INT64[2] IDs; after F32[2,3] expressions, exact row values selected by those IDs.
        // @end region="embeddingInspection"
    }

    public static void metadataInspection() {
        // @start region="metadataInspection"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3).named("dense").linear(4).build();
        StateSnapshot initial = model.initialState(); // detached weight[4,3], zero bias[4]; 16 parameters
        LayerInfo layer = new LayerInfo("dense", "Linear", model.inputDescriptors(), model.outputDescriptors(), model.parameters());
        ModelStructure tree = new ModelStructure(layer, List.of(), Map.of("outFeatures", "4"));
        ModelStructure scoped = tree.rebase("scope/", Map.of("dense/weight", "dense/weight", "dense/bias", "dense/bias"));
        Model inspected = model.withInspection(List.of(layer), tree);
        ModelSummary summary = ModelSummary.from(inspected);
        ModelSummary.Row row = new ModelSummary.Row(layer, 16, 64, 64);
        var rows = summary.rows();
        var hierarchy = summary.structure();
        long count = summary.parameterCount(); // 16
        long parameterBytes = summary.parameterBytes(); // 64
        long stateBytes = summary.stateBytes(); // 64
        String rendered = summary.toString(); // metadata only: before F32[2,3], after F32[2,4], no execution
        // @end region="metadataInspection"
    }

    public static void forwardResultCalls() {
        // @start region="forwardResultCalls"
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2)); // before: six twos
        ForwardResult direct = new ForwardResult(List.of(x), Map.of());
        ForwardResult single = ForwardResult.of(x);
        ForwardResult tuple = ForwardResult.of(List.of(x, x.neg()));
        Tensor output = single.output(); // after: F32[2,3], still twos mathematically
        List<Tensor> outputs = tuple.outputs(); // F32[2,3] twos, then F32[2,3] minus twos
        Map<String, Tensor> updates = direct.updates(); // empty: these examples declare no mutable state
        // @end region="forwardResultCalls"
    }

    public static void precisionAccessors() {
        // @start region="precisionAccessors"
        for (PrecisionPolicy policy : PrecisionPolicy.values()) {
            DataType stateType = policy.parameterType();
            DataType preferred = policy.computeType();
            DataType inputType = policy == PrecisionPolicy.FLOAT64 ? DataType.FLOAT64 : DataType.FLOAT32;
            Model model = Model.builder().input(inputType, 2, 3).precision(policy).linear(4).build();
            StateSnapshot initial = model.initialState(); // actual weight[4,3], zero bias[4] in stateType
            Tensor output = model.forward(Tensor.input(inputType, Shape.of(2, 3)));
            // Before [2,3], after [2,4]; affine output uses preferred, mixed canonical state remains F32.
            if (model.schema().entry("layers/0/weight").descriptor().dataType() != stateType
                    || output.descriptor().dataType() != preferred
                    || !output.descriptor().shape().equals(Shape.of(2, 4)))
                throw new AssertionError("Precision policy contract: " + policy);
        }
        // @end region="precisionAccessors"
    }

    public static void initializerInterfaces() {
        // @start region="initializerInterfaces"
        io.github.pho001.synaptik.nn.initialization.WeightInitializer policy = Initializers.glorotUniform();
        io.github.pho001.synaptik.nn.initialization.Initializer recipe = policy.forFans(3, 2);
        Tensor graph = recipe.initialize(Shape.of(2, 3), DataType.FLOAT32, 7); // symbolic F32[2,3]
        io.github.pho001.synaptik.nn.initialization.StateInitializer host = recipe;
        StateEntry entry = new StateEntry("weight", StateRole.PARAMETER, graph.descriptor());
        byte[] bytes = host.initialize(entry, 7); // 24 actual detached bytes, same descriptor, no device allocation
        // Fan half-width sqrt(6/5); host draws and graph draws are independently deterministic.
        // @end region="initializerInterfaces"
    }

    public static void inspection() {
        // @start region="inspection"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3).named("dense").linear(4).build();
        ModelSummary summary = model.summary(); // 12 weights + 4 biases = 16 parameters, 64 bytes
        ModelStructure tree = model.structure(); // declared Sequential -> Linear hierarchy
        Model frozen = model.withTrainableParameters(List.of()); // full state still has all 16 parameters
        // @end region="inspection"
    }

    /** Checks actual host values, dtype/shape contracts, freezing, gradients and mode-specific state roots. */
    public static void verify() {
        Model known = Model.builder().input(DataType.FLOAT32, 1, 3).named("known")
                .weights((in, out) -> Initializers.constant(2)).biases(Initializers.constant(-1)).linear(2).build();
        StateSnapshot state = known.initialState();
        for (float value : state.data("known/weight").toArray(ValueLayout.JAVA_FLOAT_UNALIGNED))
            if (value != 2) throw new AssertionError("Incorrect initialized weight");
        for (float value : state.data("known/bias").toArray(ValueLayout.JAVA_FLOAT_UNALIGNED))
            if (value != -1) throw new AssertionError("Incorrect initialized bias");
        if (!known.outputDescriptor().shape().equals(Shape.of(1, 2))) throw new AssertionError("Affine geometry");
        Model embedding = embeddingTable();
        float[] table = embedding.initialState().data("tokens/weight").toArray(ValueLayout.JAVA_FLOAT_UNALIGNED);
        if (!java.util.Arrays.equals(table, new float[]{1,2,3,4,5,6}) || !embedding.trainableParameters().isEmpty())
            throw new AssertionError("Pretrained/frozen state");
        Model norm = normalizationModes();
        Tensor x = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2));
        if (norm.forward(x, ForwardMode.TRAINING).updates().size() != 3
                || !norm.forward(x, ForwardMode.INFERENCE).updates().isEmpty()) throw new AssertionError("Mode state");
        if (norm.initialState().data("norm/runningMean").get(ValueLayout.JAVA_FLOAT_UNALIGNED, 0) != 0)
            throw new AssertionError("Forward mutated detached state");
        Model custom = customLayer();
        Tensor grad = Autograd.grad(custom.forward(x).sum(), custom.stateInputs().get("gain/scale"));
        if (!grad.descriptor().equals(new TensorDescriptor(DataType.FLOAT32, Shape.of(3))))
            throw new AssertionError("Custom gradient geometry");
        if (known.summary().parameterCount() != 8 || known.summary().parameterBytes() != 32)
            throw new AssertionError("Canonical summary counts");
        modelLifecycle(); linearDeclaration(); spatialLayers(); recurrentLayers(); attentionBlock();
        transposedConvolution();
        feedForwardBlock(); transformerBlocks(); positionLayers(); structuredBlocks();
        rotatePairs();
        initializationRecipes(); precisionPolicies(); inspection();
        normalizationFamilies(); recurrentCells(); structuredLoops(); suppliedParameters();
        channelNormalization();
        groupNormRawMoments();
        attentionCross(); initializerFamilies();
        precisionVariants();
        rawAutocast();
        callLayersConditional0();
        callLayersConditional1();
        callLayersRepeat0();
        callLayersRepeat1();
        callLayersWhileLoop0();
        callLayersWhileLoop1();
        callLayersScan0();
        callLayersMultiHeadSelfAttention0();
        callLayersMultiHeadCrossAttention0();
        callLayersTransformerEncoder0();
        callLayersFeedForward0();
        callLayersTransformerDecoder0();
        callLayersTransformerDecoder1();
        callLayersLearnedPositions0();
        callLayersLearnedPositions1();
        callLayersRotaryPositions0();
        callLayersLinear0();
        callLayersLinear1();
        callLayersEmbedding0();
        callLayersEmbedding1();
        callLayersEmbedding2();
        callLayersConv1d0();
        callLayersConv1d1();
        callLayersConv2d0();
        callLayersConv2d1();
        callLayersConv3d0();
        callLayersConv3d1();
        callLayersMaxPool1d0();
        callLayersMaxPool2d0();
        callLayersMaxPool3d0();
        callLayersAveragePool1d0();
        callLayersAveragePool2d0();
        callLayersAveragePool3d0();
        callLayersLayerNorm0();
        callLayersLayerNorm1();
        callLayersRmsNorm0();
        callLayersBatchNorm0();
        callLayersBatchNorm1();
        callLayersDropout0();
        callLayersActivation0();
        callLayersRnn0();
        callLayersGru0();
        callLayersLstm0();
        callLayersRnn1();
        callLayersGru1();
        callLayersLstm1();
        callLayersRnn2();
        callLayersGru2();
        callLayersLstm2();
        callLayersRnnScan0();
        callLayersGruScan0();
        callLayersLstmScan0();
        callLayersRnnScan1();
        callLayersGruScan1();
        callLayersLstmScan1();
        callLayersRnnCell0();
        callLayersRnnCell1();
        callLayersGruCell0();
        callLayersGruCell1();
        callLayersLstmCell0();
        callLayersLstmCell1();
        callLayersBidirectionalRnn0();
        callLayersBidirectionalGru0();
        callLayersBidirectionalLstm0();
        callLayersBidirectionalRnn1();
        callLayersBidirectionalGru1();
        callLayersBidirectionalLstm1();
        callModelBuilderInput0();
        callModelBuilderInput1();
        callModelBuilderInput2();
        callModelBuilderPrecision0();
        callModelBuilderSeed0();
        callModelBuilderNamed0();
        callModelBuilderWeights0();
        callModelBuilderBiases0();
        callModelBuilderWeights1();
        callModelBuilderBiases1();
        callModelBuilderInitialState0();
        callModelBuilderEmbedding0();
        callModelBuilderEmbedding1();
        callModelBuilderLinear0();
        callModelBuilderLinear1();
        callModelBuilderLinear2();
        callModelBuilderLinear3();
        callModelBuilderRelu0();
        callModelBuilderTanh0();
        callModelBuilderSigmoid0();
        callModelBuilderDropout0();
        callModelBuilderBatchNorm0();
        callModelBuilderBatchNorm1();
        callModelBuilderLayerNorm0();
        callModelBuilderLayerNorm1();
        callModelBuilderLayerNorm2();
        callModelBuilderRmsNorm0();
        callModelBuilderRmsNorm1();
        callModelBuilderRmsNorm2();
        callModelBuilderThen0();
        callModelBuilderThen1();
        callModelBuilderThen2();
        callModelBuilderThen3();
        callModelBuilderConditional0();
        callModelBuilderConditional1();
        callModelBuilderConditional2();
        callModelBuilderRepeat0();
        callModelBuilderRepeat1();
        callModelBuilderWhileLoop0();
        callModelBuilderWhileLoop1();
        callModelBuilderWhileLoop2();
        callModelBuilderScan0();
        callModelBuilderScan1();
        callModelBuilderResidual0();
        callModelBuilderSelfAttention0();
        callModelBuilderSelfAttention1();
        callModelBuilderCrossAttention0();
        callModelBuilderCrossAttention1();
        callModelBuilderFeedForward0();
        callModelBuilderFeedForward1();
        callModelBuilderTransformerEncoder0();
        callModelBuilderTransformerEncoder1();
        callModelBuilderTransformerDecoder0();
        callModelBuilderTransformerDecoder1();
        callModelBuilderTransformerDecoder2();
        callModelBuilderLearnedPositions0();
        callModelBuilderLearnedPositions1();
        callModelBuilderLearnedPositions2();
        callModelBuilderRotaryPositions0();
        callModelBuilderRotaryPositions1();
        callModelBuilderThen4();
        callModelBuilderThen5();
        callModelBuilderConv1d0();
        callModelBuilderConv1d1();
        callModelBuilderConv1d2();
        callModelBuilderConv2d0();
        callModelBuilderConv2d1();
        callModelBuilderConv2d2();
        callModelBuilderConv3d0();
        callModelBuilderConv3d1();
        callModelBuilderConv3d2();
        callModelBuilderMaxPool1d0();
        callModelBuilderMaxPool1d1();
        callModelBuilderMaxPool2d0();
        callModelBuilderMaxPool2d1();
        callModelBuilderMaxPool3d0();
        callModelBuilderMaxPool3d1();
        callModelBuilderAveragePool1d0();
        callModelBuilderAveragePool1d1();
        callModelBuilderAveragePool2d0();
        callModelBuilderAveragePool2d1();
        callModelBuilderAveragePool3d0();
        callModelBuilderAveragePool3d1();
        callModelBuilderFlatten0();
        callModelBuilderRnn0();
        callModelBuilderGru0();
        callModelBuilderLstm0();
        callModelBuilderRnn1();
        callModelBuilderGru1();
        callModelBuilderLstm1();
        callModelBuilderRnnScan0();
        callModelBuilderGruScan0();
        callModelBuilderLstmScan0();
        callModelBuilderRnnScan1();
        callModelBuilderGruScan1();
        callModelBuilderLstmScan1();
        callModelBuilderFinalHidden0();
        callModelBuilderLastTimeStep0();
        callModelBuilderBuild0();
        callModelBuilderBuildWithLengths0();
        callModelBuilder0();
        callModelDefine0();
        callModelDefine1();
        callModelDefine2();
        callModelPrecision0();
        callModelInputDescriptors0();
        callModelOutputDescriptors0();
        callModelInputDescriptor0();
        callModelOutputDescriptor0();
        callModelSchema0();
        callModelStateInputs0();
        callModelParameters0();
        callModelTrainableParameters0();
        callModelWithTrainableParameters0();
        callModelWithInitialization0();
        callModelInitializations0();
        callModelLayers0();
        callModelStructure0();
        callModelWithInspection0();
        callModelSummary0();
        callModelForward0();
        callModelForward1();
        callModelForward2();
        callModelForward3();
        callModelForward4();
        callModelThen0();
        callModelInitialState0();
        callModelInitialState1();
        callInitializersZeros0();
        callInitializersOnes0();
        callInitializersConstant1();
        callInitializersNormal2();
        callInitializersUniform2();
        callInitializersGlorotUniform0();
        callInitializersGlorotNormal0();
        callInitializersKaimingReluNormal0();
        callInitializersKaimingReluUniform0();
        callInitializersGlorotUniform2();
        callInitializersGlorotNormal2();
        callInitializersKaimingReluNormal1();
        callInitializersKaimingReluUniform1();
        callInitializersRng0();
        layersOptions();
        attentionOptions();
        feedForwardOptions();
        encoderOptions();
        decoderOptions();
        decoderWithoutMemory();
        positionsExplicit();
        linearInspection();
        embeddingInspection();
        metadataInspection();
        forwardResultCalls();
        precisionAccessors();
        initializerInterfaces();
    }
}
