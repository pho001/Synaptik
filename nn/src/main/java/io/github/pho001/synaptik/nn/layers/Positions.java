package io.github.pho001.synaptik.nn.layers;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.TransformerOps;
import io.github.pho001.synaptik.tensor.ops.TransformerOps.RotaryPairing;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * Learned absolute positions and adjacent-pair rotary positions, expressed as ordinary tensor graphs.
 *
 * <p>See the initialized, shape-annotated consumer fragment:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="positionsExplicit"}
 */
public final class Positions {
    private Positions() {}

    /**
     * Rotates every adjacent pair of {@code input[B,H,T,D]} using integer {@code positions[B,T]}.
     * Offsets (including negative offsets) are explicit; the input's floating type is preserved.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="positionLayers"}
     * @param input floating [batch,heads,time,evenDepth] tensor or descriptor with a positive static final width
     * @param positions explicit integer [batch,time] rotary positions, or declared optional position-input name; offsets may be negative for rotation
     * @param base finite positive adjacent-pair rotary frequency base; positions multiply inverse frequencies derived from it
     * @return lazy tensor expression with the documented dtype and shape, not evaluated element storage
     */
    public static Tensor rotary(Tensor input, Tensor positions, double base) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(positions, "positions");
        long width = rotaryWidth(input.descriptor(), base);
        Shape shape = input.descriptor().shape();
        Shape bt = Shape.ofDimensions(shape.dimension(0), shape.dimension(2));
        if (!positions.descriptor().dataType().isIntegral() || !positions.descriptor().shape().equals(bt))
            throw new IllegalArgumentException("rotary positions must be INT32 or INT64[B,T]: " + positions.descriptor());
        DataType original = input.descriptor().dataType();
        DataType work = original == DataType.FLOAT64 ? DataType.FLOAT64 : DataType.FLOAT32;
        long pairs = width / 2;
        Tensor frequency = Tensor.iota(Shape.of(pairs), 0, DataType.INT64).cast(work)
                .mul(scalar(work, -2.0 * Math.log(base) / width)).exp();
        Tensor angle = positions.cast(work).expandDims(1).expandDims(-1).mul(frequency);
        return TransformerOps.rotatePairs(input.cast(work), angle.cos(), angle.sin(), RotaryPairing.INTERLEAVED)
                .cast(original);
    }

    /**
     * Auto-positioned, unmasked learned absolute positions for BTC input.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="positionLayers"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @param maxLength positive learned-position table row capacity; positions are checked against it rather than clipped
     * @param policy explicit canonical-state and preferred compute policy; construction does not allocate state values
     * @param seed explicit deterministic initialization input; no mutable global random stream is consumed
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model learned(String name, TensorDescriptor input, long maxLength,
                                PrecisionPolicy policy, long seed) {
        return learned(name, input, maxLength, false, false, policy, Layers.Options.defaults(seed));
    }

    /**
     * BTC input, followed by optional INT64[B,T] positions and optional BOOL[B,T] valid mask.
     * Invalid masked positions are replaced before the checked table lookup; masked outputs are zero.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="positionsExplicit"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param input exact logical activation descriptor or expression; feature/spatial/time layout follows this layer family
     * @param maxLength positive learned-position table row capacity; positions are checked against it rather than clipped
     * @param explicitPositions whether an INT64 [batch,time] position input follows the activation instead of automatic zero-based positions
     * @param paddingMask whether to append explicit BOOL valid-row inputs; true mask entries retain the corresponding rows
     * @param policy explicit canonical-state and preferred compute policy; construction does not allocate state values
     * @param options immutable geometry, mode-independent configuration and cold initialization choices for this layer family
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model learned(String name, TensorDescriptor input, long maxLength,
                                boolean explicitPositions, boolean paddingMask,
                                PrecisionPolicy policy, Layers.Options options) {
        requireFloating(input, 3);
        if (name == null || name.isBlank()) throw new IllegalArgumentException("position name must not be blank");
        if (maxLength <= 0) throw new IllegalArgumentException("maxLength must be positive");
        Objects.requireNonNull(options, "options");
        long channels = positiveStatic(input.shape(), 2, "learned position width");
        LayerState layer = new LayerState(Objects.requireNonNull(policy, "policy"));
        String tableName = name + "/weight";
        layer.parameter(tableName, Shape.of(maxLength, channels),
                Objects.requireNonNull(options.weights().forFans(channels, maxLength), "position initializer"), options.seed());
        Shape bt = Shape.ofDimensions(input.shape().dimension(0), input.shape().dimension(1));
        List<TensorDescriptor> inputs = signature(input, bt, explicitPositions, paddingMask);
        return layer.model(name, "LearnedPositions", LayerState.metadata("maxLength", maxLength,
                "explicitPositions", explicitPositions, "mask", paddingMask), inputs, (actual, state, mode) -> {
            Tensor x = layer.prepare(actual.getFirst());
            Tensor positions = explicitPositions ? actual.get(1) : Tensor.iota(bt, 1, DataType.INT64);
            Tensor valid = paddingMask ? actual.getLast() : null;
            if (valid != null) {
                positions = positions.mul(valid.cast(positions.descriptor().dataType()));
                x = Tensor.where(valid.expandDims(-1), x, zero(x));
            }
            Tensor embedding = state.get(tableName).gather(positions, 0).cast(x.descriptor().dataType());
            Tensor output = x.add(embedding);
            if (valid != null) output = Tensor.where(valid.expandDims(-1), output, zero(output));
            return ForwardResult.of(output);
        });
    }

    /**
     * BHTD input, followed by optional INT64[B,T] positions and optional BOOL[B,T] valid mask.
     * No parameters are declared. Inactive rows are sanitized before rotation, not multiplied by zero.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="positionsExplicit"}
     * @param input floating [batch,heads,time,evenDepth] tensor or descriptor with a positive static final width
     * @param explicitPositions whether an INT64 [batch,time] position input follows the activation instead of automatic zero-based positions
     * @param paddingMask whether to append explicit BOOL valid-row inputs; true mask entries retain the corresponding rows
     * @param base finite positive adjacent-pair rotary frequency base; positions multiply inverse frequencies derived from it
     * @param policy explicit canonical-state and preferred compute policy; construction does not allocate state values
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model rotaryModel(TensorDescriptor input, boolean explicitPositions, boolean paddingMask,
                                    double base, PrecisionPolicy policy) {
        return rotaryModel("model", input, explicitPositions, paddingMask, base, policy);
    }

    /**
     * Builds a rotary layer with its declared name in model inspection and saved artifacts.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="positionsExplicit"}
     * @param name stable slash-separated layer path
     * @param input floating [batch,heads,time,evenDepth] descriptor
     * @param explicitPositions whether an INT64 [batch,time] position input follows the activation
     * @param paddingMask whether a BOOL [batch,time] valid-row mask follows the other inputs
     * @param base finite positive frequency base
     * @param policy model precision policy
     * @return the named rotary model
     * @see #rotaryModel(TensorDescriptor, boolean, boolean, double, PrecisionPolicy)
     */
    public static Model rotaryModel(String name, TensorDescriptor input, boolean explicitPositions, boolean paddingMask,
                                    double base, PrecisionPolicy policy) {
        StateEntry.validateName(name);
        rotaryWidth(input, base);
        LayerState layer = new LayerState(Objects.requireNonNull(policy, "policy"));
        Shape bt = Shape.ofDimensions(input.shape().dimension(0), input.shape().dimension(2));
        return layer.model(name, "RotaryPositions", LayerState.metadata("base", base,
                "explicitPositions", explicitPositions, "mask", paddingMask), signature(input, bt, explicitPositions, paddingMask), (actual, state, mode) -> {
            Tensor x = layer.prepare(actual.getFirst());
            Tensor positions = explicitPositions ? actual.get(1) : Tensor.iota(bt, 1, DataType.INT64);
            Tensor valid = paddingMask ? actual.getLast() : null;
            Tensor mask = valid == null ? null : valid.expandDims(1).expandDims(-1);
            if (valid != null) {
                positions = positions.mul(valid.cast(positions.descriptor().dataType()));
                x = Tensor.where(mask, x, zero(x));
            }
            Tensor output = rotary(x, positions, base);
            if (valid != null) output = Tensor.where(mask, output, zero(output));
            return ForwardResult.of(output);
        });
    }

    private static List<TensorDescriptor> signature(TensorDescriptor input, Shape bt,
                                                    boolean explicitPositions, boolean paddingMask) {
        var descriptors = new ArrayList<TensorDescriptor>();
        descriptors.add(input);
        if (explicitPositions) descriptors.add(new TensorDescriptor(DataType.INT64, bt));
        if (paddingMask) descriptors.add(new TensorDescriptor(DataType.BOOL, bt));
        return List.copyOf(descriptors);
    }

    private static long rotaryWidth(TensorDescriptor input, double base) {
        requireFloating(input, 4);
        if (!Double.isFinite(base) || base <= 0) throw new IllegalArgumentException("rotary base must be positive and finite");
        long width = positiveStatic(input.shape(), 3, "rotary head width");
        if (width % 2 != 0) throw new IllegalArgumentException("rotary head width must be even: " + width);
        return width;
    }

    private static long positiveStatic(Shape shape, int axis, String what) {
        if (!(shape.dimension(axis) instanceof StaticDimension d) || d.size() <= 0)
            throw new IllegalArgumentException(what + " must be positive and static");
        return d.size();
    }

    private static void requireFloating(TensorDescriptor input, int rank) {
        Objects.requireNonNull(input, "input");
        if (!input.dataType().isFloating() || input.shape().rank() != rank)
            throw new IllegalArgumentException("positions require floating rank-" + rank + " input: " + input);
    }

    private static ScalarValue scalar(DataType type, double value) {
        return type == DataType.FLOAT64 ? ScalarValue.float64(value) : ScalarValue.float32((float) value);
    }

    private static Tensor zero(Tensor value) {
        return Tensor.full(value.descriptor().shape(), ScalarValue.zero(value.descriptor().dataType()));
    }
}
