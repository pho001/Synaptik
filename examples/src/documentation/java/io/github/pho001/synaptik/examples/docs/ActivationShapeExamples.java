package io.github.pho001.synaptik.examples.docs;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import io.github.pho001.synaptik.xla.XlaBackend;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

/** Initialized consumer fragments for stateless activation, transform and constant Models. */
public final class ActivationShapeExamples {
    private ActivationShapeExamples() {}

    public static Model identity() {
        // @start region="activationIdentity"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.scalar());
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(input).precision(policy).named("identity").identity().build();
        // FLOAT32 [] -> FLOAT32 []; a scalar value -2 remains -2.
        // @end region="activationIdentity"
        return model;
    }

    public static Model relu() {
        // @start region="activationRelu"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        PrecisionPolicy policy = PrecisionPolicy.FLOAT16;
        Model model = Model.builder().inputExact(input).precision(policy).named("relu").relu().build();
        // FLOAT32 [2,3] -> FLOAT32 [2,3]. A positive value such as 1.0001f keeps its FLOAT32 precision.
        // @end region="activationRelu"
        return model;
    }

    public static Model tanh() {
        // @start region="activationTanh"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(input).precision(policy).named("tanh").tanh().build();
        // FLOAT32 [2,3] -> [2,3]; zero maps to zero, finite values lie between -1 and 1.
        // @end region="activationTanh"
        return model;
    }

    public static Model sigmoid() {
        // @start region="activationSigmoid"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(input).precision(policy).named("sigmoid").sigmoid().build();
        // FLOAT32 [2,3] -> [2,3]; zero maps to 0.5.
        // @end region="activationSigmoid"
        return model;
    }

    public static Model gelu() {
        // @start region="activationGelu"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(input).precision(policy).named("gelu").gelu().build();
        // FLOAT32 [2,3] -> [2,3]; exact-erf GELU maps zero to zero and one to about 0.841345.
        // @end region="activationGelu"
        return model;
    }

    public static Model geluTanhApproximation() {
        // @start region="activationGeluTanhApproximation"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(input).precision(policy).named("geluApprox").geluTanhApproximation().build();
        // FLOAT32 [2,3] -> [2,3]; tanh-approximate GELU maps one to about 0.841192.
        // @end region="activationGeluTanhApproximation"
        return model;
    }

    public static Model silu() {
        // @start region="activationSilu"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(input).precision(policy).named("silu").silu().build();
        // FLOAT32 [2,3] -> [2,3]; x * sigmoid(x), so one maps to about 0.731059.
        // @end region="activationSilu"
        return model;
    }

    public static Model softplus() {
        // @start region="activationSoftplus"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(5));
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(input).precision(policy).named("softplus").softplus().build();
        // FLOAT32 [5] -> [5]; [-1000,-1,0,1,1000] maps to about [0,0.313262,0.693147,1.313262,1000].
        // No exp(1000) intermediate is formed; the derivative at zero is 0.5.
        // @end region="activationSoftplus"
        return model;
    }

    public static Model leakyRelu() {
        // @start region="activationLeakyRelu"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(5));
        double negativeSlope = 0.1;
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(input).precision(policy).named("leakyRelu").leakyRelu(negativeSlope).build();
        // FLOAT32 [5] -> [5]; [-1000,-1,0,1,1000] maps to [-100,-0.1,0,1,1000].
        // @end region="activationLeakyRelu"
        return model;
    }

    public static Model elu() {
        // @start region="activationElu"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(5));
        double alpha = 2;
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(input).precision(policy).named("elu").elu(alpha).build();
        // FLOAT32 [5] -> [5]; [-1000,-1,0,1,1000] maps to about [-2,-1.264241,0,1,1000].
        // The unused exponential branch cannot overflow at the positive value 1000.
        // @end region="activationElu"
        return model;
    }

    public static Model softmax() {
        // @start region="activationSoftmax"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        int axis = -1;
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(input).precision(policy).named("softmax").softmax(axis).build();
        // FLOAT32 [2,3] -> [2,3]; a row [1000,1000,1000] becomes [1/3,1/3,1/3].
        // @end region="activationSoftmax"
        return model;
    }

    public static Model logSoftmax() {
        // @start region="activationLogSoftmax"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        int axis = -1;
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(input).precision(policy).named("logSoftmax").logSoftmax(axis).build();
        // FLOAT32 [2,3] -> [2,3]; equal logits produce -log(3), without logging rounded probabilities.
        // @end region="activationLogSoftmax"
        return model;
    }

    public static Model reshape() {
        // @start region="transformReshape"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        Shape shape = Shape.of(3, 2);
        PrecisionPolicy policy = PrecisionPolicy.FLOAT64;
        Model model = Model.builder().inputExact(input).precision(policy)
                .named("reshape").reshape(shape).build();
        // FLOAT32 [2,3] -> [3,2]; [[0,1,2],[3,4,5]] becomes [[0,1],[2,3],[4,5]].
        // @end region="transformReshape"
        return model;
    }

    public static Model flatten() {
        // @start region="transformFlatten"
        DynamicDimension batch = new DynamicDimension("B");
        Shape shape = Shape.ofDimensions(batch, new StaticDimension(3), new StaticDimension(4));
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, shape);
        int startAxis = -2;
        int endAxis = -1;
        PrecisionPolicy policy = PrecisionPolicy.FLOAT64;
        Model model = Model.builder().inputExact(input).precision(policy)
                .named("flatten").flatten(startAxis, endAxis).build();
        // FLOAT32 [B,3,4] -> FLOAT32 [B,12] in the original element order.
        // @end region="transformFlatten"
        return model;
    }

    public static Model permute() {
        // @start region="transformPermute"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        int[] axes = {-1, 0};
        PrecisionPolicy policy = PrecisionPolicy.FLOAT64;
        Model model = Model.builder().inputExact(input).precision(policy)
                .named("permute").permute(axes).build();
        // FLOAT32 [2,3] -> [3,2]; [[0,1,2],[3,4,5]] becomes [[0,3],[1,4],[2,5]].
        axes[0] = 0; // Safe: the model owns its own copy of the original permutation.
        // @end region="transformPermute"
        return model;
    }

    public static Model squeeze() {
        // @start region="transformSqueeze"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 3));
        int axis = -2;
        PrecisionPolicy policy = PrecisionPolicy.FLOAT64;
        Model model = Model.builder().inputExact(input).precision(policy)
                .named("squeeze").squeeze(axis).build();
        // FLOAT32 [2,1,3] -> [2,3], preserving all logical values.
        // @end region="transformSqueeze"
        return model;
    }

    public static Model expandDims() {
        // @start region="transformExpandDims"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.scalar());
        int axis = -1;
        PrecisionPolicy policy = PrecisionPolicy.FLOAT64;
        Model model = Model.builder().inputExact(input).precision(policy)
                .named("expandDims").expandDims(axis).build();
        // FLOAT32 [] -> [1]; a scalar 7 becomes the one-element vector [7].
        // @end region="transformExpandDims"
        return model;
    }

    public static Model expand() {
        // @start region="transformExpand"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 3));
        Shape shape = Shape.of(2, 3);
        PrecisionPolicy policy = PrecisionPolicy.FLOAT64;
        Model model = Model.builder().inputExact(input).precision(policy)
                .named("expand").expand(shape).build();
        // FLOAT32 [1,3] -> [2,3]; row [0,1,2] broadcasts to both output rows.
        // @end region="transformExpand"
        return model;
    }

    public static Model tile() {
        // @start region="transformTile"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        long[] repeats = {3};
        PrecisionPolicy policy = PrecisionPolicy.FLOAT64;
        var builder = Model.builder().inputExact(input).precision(policy).named("tile").tile(repeats);
        repeats[0] = 1; // The step has already copied the count of three.
        Model model = builder.build();
        // FLOAT32 [2] -> FLOAT32 [6]. Input [4,5] produces [4,5,4,5,4,5].
        // @end region="transformTile"
        return model;
    }

    public static Model sliceAxis() {
        // @start region="transformSliceAxis"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 5));
        int axis = -1;
        long start = 4, end = 0, step = -2;
        PrecisionPolicy policy = PrecisionPolicy.FLOAT64;
        Model model = Model.builder().inputExact(input).precision(policy)
                .named("slice").sliceAxis(axis, start, end, step).build();
        // FLOAT32 [2,5] -> FLOAT32 [2,2]. Each row selects column 4 followed by column 2.
        // @end region="transformSliceAxis"
        return model;
    }

    public static Model pad() {
        // @start region="transformPad"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        long[] before = {1}, after = {2};
        ScalarValue value = ScalarValue.float32(-1);
        PrecisionPolicy policy = PrecisionPolicy.FLOAT64;
        var builder = Model.builder().inputExact(input).precision(policy).named("pad").pad(before, after, value);
        before[0] = 0;
        after[0] = 0; // The step has already copied both widths.
        Model model = builder.build();
        // FLOAT32 [2] -> FLOAT32 [5]. Input [4,5] produces [-1,4,5,-1,-1].
        // @end region="transformPad"
        return model;
    }

    public static Model cast() {
        // @start region="transformCast"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        DataType targetType = DataType.FLOAT64;
        PrecisionPolicy policy = PrecisionPolicy.MIXED_BFLOAT16;
        Model model = Model.builder().inputExact(input).precision(policy).named("cast").cast(targetType).build();
        // FLOAT32 [2] -> FLOAT64 [2], converting directly from the original FLOAT32 values.
        // @end region="transformCast"
        return model;
    }

    public static Model full() {
        // @start region="constantFull"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        Shape shape = Shape.scalar();
        ScalarValue value = ScalarValue.float64(Math.nextUp(1.0));
        PrecisionPolicy policy = PrecisionPolicy.MIXED_BFLOAT16;
        Model model = Model.builder().inputExact(input).precision(policy).named("full").full(shape, value).build();
        // FLOAT32 [2,3] reference -> FLOAT64 scalar holding the next double above 1.
        // @end region="constantFull"
        return model;
    }

    public static Model zerosLike() {
        // @start region="constantZerosLike"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        PrecisionPolicy policy = PrecisionPolicy.FLOAT64;
        Model model = Model.builder().inputExact(input).precision(policy).named("zerosLike").zerosLike().build();
        // FLOAT32 [2,3] reference -> FLOAT32 [2,3] filled with zero, independent of input values.
        // @end region="constantZerosLike"
        return model;
    }

    public static Model onesLike() {
        // @start region="constantOnesLike"
        TensorDescriptor input = new TensorDescriptor(DataType.INT64, Shape.of(2, 3));
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(input).precision(policy).named("onesLike").onesLike().build();
        // INT64 [2,3] reference -> INT64 [2,3] filled with one.
        // @end region="constantOnesLike"
        return model;
    }

    public static Model iota() {
        // @start region="constantIota"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.scalar());
        Shape shape = Shape.of(2, 3);
        int axis = -1;
        DataType type = DataType.INT32;
        PrecisionPolicy policy = PrecisionPolicy.FLOAT32;
        Model model = Model.builder().inputExact(input).precision(policy).named("iota").iota(shape, axis, type).build();
        // Scalar reference -> INT32 [2,3] = [[0,1,2],[0,1,2]] along the last axis.
        // @end region="constantIota"
        return model;
    }

    /** Executes every canonical fragment and checks consumer-visible shape, value and gradient edges. */
    public static void verify() {
        expectShape(identity(), DataType.FLOAT32, Shape.scalar());
        for (Model model : List.of(relu(), tanh(), sigmoid(), gelu(), geluTanhApproximation(), silu(), softmax(), logSoftmax())) {
            expectShape(model, DataType.FLOAT32, Shape.of(2, 3));
        }
        Model softplus = softplus(), leaky = leakyRelu(), elu = elu();
        expectShape(softplus, DataType.FLOAT32, Shape.of(5));
        expectShape(leaky, DataType.FLOAT32, Shape.of(5));
        expectShape(elu, DataType.FLOAT32, Shape.of(5));
        Model reshape = reshape(), permute = permute(), tile = tile(), pad = pad();
        expectShape(reshape, DataType.FLOAT32, Shape.of(3, 2));
        expectShape(permute, DataType.FLOAT32, Shape.of(3, 2));
        expectShape(flatten(), DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("B"), new StaticDimension(12)));
        expectShape(squeeze(), DataType.FLOAT32, Shape.of(2, 3));
        expectShape(expandDims(), DataType.FLOAT32, Shape.of(1));
        expectShape(expand(), DataType.FLOAT32, Shape.of(2, 3));
        expectShape(tile, DataType.FLOAT32, Shape.of(6));
        Model slice = sliceAxis();
        expectShape(slice, DataType.FLOAT32, Shape.of(2, 2));
        expectShape(pad, DataType.FLOAT32, Shape.of(5));
        Model cast = cast();
        expectShape(cast, DataType.FLOAT64, Shape.of(2));
        Model full = full(), zeros = zerosLike(), ones = onesLike(), coordinates = iota();
        expectShape(full, DataType.FLOAT64, Shape.scalar());
        expectShape(zeros, DataType.FLOAT32, Shape.of(2, 3));
        expectShape(ones, DataType.INT64, Shape.of(2, 3));
        expectShape(coordinates, DataType.INT32, Shape.of(2, 3));
        for (DataType type : List.of(DataType.FLOAT16, DataType.BFLOAT16, DataType.FLOAT32, DataType.FLOAT64)) {
            TensorDescriptor scalar = new TensorDescriptor(type, Shape.scalar());
            expectShape(Model.builder().inputExact(scalar).precision(PrecisionPolicy.FLOAT32)
                    .named("typedSoftplus").softplus().build(), type, Shape.scalar());
            expectShape(Model.builder().inputExact(scalar).precision(PrecisionPolicy.FLOAT32)
                    .named("typedLeaky").leakyRelu(0.125).build(), type, Shape.scalar());
            expectShape(Model.builder().inputExact(scalar).precision(PrecisionPolicy.FLOAT32)
                    .named("typedElu").elu(1.25).build(), type, Shape.scalar());
        }
        TensorDescriptor empty = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 0, 3));
        expectShape(Model.builder().inputExact(empty).named("empty").flatten(1, 2).build(), DataType.FLOAT32, Shape.of(2, 0));
        try (var runtime = XlaBackend.open()) {
            Execution execution = Execution.on(runtime);
            Tensor castInput = Tensor.input(DataType.FLOAT32, Shape.of(2));
            float preciseFloat = 1.0001f;
            var castValues = HostValue.floats(Shape.of(2), preciseFloat, -preciseFloat);
            double[] converted = execution.compute(cast.forward(castInput), Map.of(castInput, castValues)).toDoubleArray();
            if (converted[0] != preciseFloat || converted[1] != -preciseFloat)
                throw new AssertionError("Explicit cast lost FLOAT32 precision");
            Tensor reluInput = Tensor.input(DataType.FLOAT32, Shape.of(2, 3));
            var reluValues = HostValue.floats(Shape.of(2, 3), -1, 0, 1.0001f, 2, 3, 4);
            expect(execution.compute(relu().forward(reluInput), Map.of(reluInput, reluValues)), 0, 0, 1.0001f, 2, 3, 4);
            Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(5));
            Map<Tensor, HostValue> inputs = Map.of(x, HostValue.floats(Shape.of(5), -1000, -1, 0, 1, 1000));
            expect(execution.compute(softplus.forward(x), inputs), 0, 0.3132617f, 0.6931472f, 1.3132617f, 1000);
            expect(execution.backward(softplus.forward(x).sum(), List.of(x), inputs).gradients().getFirst(),
                    0, 0.26894143f, 0.5f, 0.7310586f, 1);
            expect(execution.compute(leaky.forward(x), inputs), -100, -0.1f, 0, 1, 1000);
            expect(execution.backward(leaky.forward(x).sum(), List.of(x), inputs).gradients().getFirst(),
                    0.1f, 0.1f, 1, 1, 1);
            expect(execution.compute(elu.forward(x), inputs), -2, -1.2642411f, 0, 1, 1000);
            expect(execution.backward(elu.forward(x).sum(), List.of(x), inputs).gradients().getFirst(),
                    0, 0.7357589f, 1, 1, 1);
            Tensor matrix = Tensor.iota(Shape.of(2, 3), 1, DataType.INT32).cast(DataType.FLOAT32);
            expect(execution.compute(reshape.forward(matrix), Map.of()), 0, 1, 2, 0, 1, 2);
            expect(execution.compute(permute.forward(matrix), Map.of()), 0, 0, 1, 1, 2, 2);
            Tensor rows = Tensor.iota(Shape.of(10), 0, DataType.INT32).cast(DataType.FLOAT32).reshape(2, 5);
            expect(execution.compute(slice.forward(rows), Map.of()), 4, 2, 9, 7);
            Tensor pair = Tensor.iota(Shape.of(2), 0, DataType.INT32).cast(DataType.FLOAT32).add(ScalarValue.float32(4));
            expect(execution.compute(tile.forward(pair), Map.of()), 4, 5, 4, 5, 4, 5);
            expect(execution.compute(pad.forward(pair), Map.of()), -1, 4, 5, -1, -1);
            expect(execution.compute(zeros.forward(matrix), Map.of()), 0, 0, 0, 0, 0, 0);
            var grid = execution.compute(coordinates.forward(Tensor.input(DataType.FLOAT32, Shape.scalar())), Map.of());
            if (!Arrays.equals(grid.toIntArray(), new int[]{0, 1, 2, 0, 1, 2}))
                throw new AssertionError("Unexpected INT32 coordinates along the last axis");
            double actual = execution.compute(full.forward(matrix), Map.of()).toDoubleArray()[0];
            if (actual != Math.nextUp(1.0)) throw new AssertionError("Constant source lost FLOAT64 precision");
            Tensor scalar64 = Tensor.scalar(ScalarValue.float64(-1));
            Model precise = Model.builder().inputExact(scalar64.descriptor()).precision(PrecisionPolicy.FLOAT64)
                    .named("precise").leakyRelu(0.123456789012345).build();
            double preciseValue = execution.compute(precise.forward(scalar64), Map.of()).toDoubleArray()[0];
            if (preciseValue != -0.123456789012345) throw new AssertionError("F64 slope was narrowed");
        }
    }

    private static void expectShape(Model model, DataType type, Shape shape) {
        TensorDescriptor expected = new TensorDescriptor(type, shape);
        if (!model.outputDescriptor().equals(expected)) throw new AssertionError("Expected " + expected + ", got " + model.outputDescriptor());
    }

    private static void expect(HostValue actual, float... expected) {
        float[] values = actual.toFloatArray();
        if (values.length != expected.length) throw new AssertionError("Unexpected element count");
        for (int index = 0; index < values.length; index++) {
            if (!Float.isFinite(values[index]) || Math.abs(values[index] - expected[index]) > 1e-5f) {
                throw new AssertionError("Element " + index + ": expected " + expected[index] + ", got " + values[index]);
            }
        }
    }
}
