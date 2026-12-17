package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.layers.transformer.Positions;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.ops.TransformerOps;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import static org.junit.jupiter.api.Assertions.*;

class PositionsExecutionTest {
    @TempDir Path directory;

    @Test void nativeIotaRepeatsBothAxesAndBuildsCausalMasksIncludingEmptyAxes() {
        try (var runtime = XlaBackend.open()) {
            var execution = Execution.on(runtime);
            assertArrayEquals(new long[]{0, 0, 0, 1, 1, 1}, execution.compute(
                    Tensor.iota(Shape.of(2, 3), 0, DataType.INT64), Map.of()).toLongArray());
            assertArrayEquals(new int[]{0, 1, 2, 0, 1, 2}, execution.compute(
                    Tensor.iota(Shape.of(2, 3), -1, DataType.INT32), Map.of()).toIntArray());
            Tensor q = Tensor.iota(Shape.of(3, 3), 0, DataType.INT64);
            Tensor k = Tensor.iota(Shape.of(3, 3), 1, DataType.INT64);
            Tensor mask = k.lessOrEqual(q).cast(DataType.INT32);
            assertArrayEquals(new int[]{1, 0, 0, 1, 1, 0, 1, 1, 1}, execution.compute(mask, Map.of()).toIntArray());
            for (int axis : new int[]{0, 1}) assertEquals(0, execution.compute(
                    Tensor.iota(Shape.of(2, 0), axis, DataType.INT64), Map.of()).toLongArray().length);
        }
    }

    @Test void fullAdjacentPairsMatchIndependentOffsetOracleAndInputDerivatives() {
        Shape shape = Shape.of(2, 2, 3, 6);
        Tensor x = Tensor.input(DataType.FLOAT64, shape);
        Tensor p = Tensor.input(DataType.INT64, Shape.of(2, 3));
        double[] values = new double[72], expected = new double[72], derivative = new double[72];
        long[] positions = {0, 2, -3, 7, 1, 4};
        for (int i = 0; i < values.length; i++) values[i] = (i - 17) * .13;
        for (int b = 0; b < 2; b++) for (int h = 0; h < 2; h++) for (int t = 0; t < 3; t++)
            for (int pair = 0; pair < 3; pair++) {
                double angle = positions[b * 3 + t] * Math.pow(100, -2.0 * pair / 6);
                double c = Math.cos(angle), s = Math.sin(angle);
                int index = ((b * 2 + h) * 3 + t) * 6 + pair * 2;
                expected[index] = values[index] * c - values[index + 1] * s;
                expected[index + 1] = values[index] * s + values[index + 1] * c;
                derivative[index] = c + s;
                derivative[index + 1] = c - s;
            }
        try (var runtime = XlaBackend.open()) {
            var execution = Execution.on(runtime);
            var bindings = Map.of(x, HostValue.doubles(shape, values), p, HostValue.longs(Shape.of(2, 3), positions));
            var model = Positions.rotaryModel("query", x.descriptor(), true, false, 100, PrecisionPolicy.FLOAT64);
            for (var result : List.of(TransformerOps.rotary(x, p, 100), model.forward(List.of(x, p)).getFirst())) {
                assertEquals(x.descriptor(), result.descriptor());
                assertArrayEquals(expected, execution.compute(result, bindings).toDoubleArray(), 3e-13);
                assertArrayEquals(derivative, execution.backward(result.sum(), List.of(x), bindings)
                        .gradients().getFirst().toDoubleArray(), 3e-13);
            }
        }
    }

    @Test void signedRotaryOffsetsAndInputGradientRunOnIreeInFloat32() {
        var shape = Shape.of(1, 1, 2, 4);
        var x = Tensor.input(DataType.FLOAT32, shape);
        var p = Tensor.input(DataType.INT64, Shape.of(1, 2));
        var result = TransformerOps.rotary(x, p, 100);
        var bindings = Map.of(x, HostValue.floats(shape, 1, 2, 3, 4, 5, 6, 7, 8),
                p, HostValue.longs(Shape.of(1, 2), 0, -3));
        float c0 = (float) Math.cos(-3), s0 = (float) Math.sin(-3);
        float c1 = (float) Math.cos(-.3), s1 = (float) Math.sin(-.3);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("iree"))) {
            var execution = Execution.on(runtime);
            assertArrayEquals(new float[]{1, 2, 3, 4, 5*c0 - 6*s0, 5*s0 + 6*c0, 7*c1 - 8*s1, 7*s1 + 8*c1},
                    execution.compute(result, bindings).toFloatArray(), 2e-6f);
            assertArrayEquals(new float[]{1, 1, 1, 1, c0 + s0, c0 - s0, c1 + s1, c1 - s1},
                    execution.backward(result.sum(), List.of(x), bindings).gradients().getFirst().toFloatArray(), 2e-6f);
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void editsOnlyOneSavedRotaryUseAndRewiresItsSignedPositions(String backend) throws Exception {
        var shape = Shape.of(1, 1, 2, 4);
        var bt = Shape.of(1, 2);
        var x = new TensorDescriptor(DataType.FLOAT32, shape);
        var p = new TensorDescriptor(DataType.INT64, bt);
        var valid = new TensorDescriptor(DataType.BOOL, bt);
        var model = Model.builder().inputExact(x).precision(PrecisionPolicy.FLOAT32)
                .input("positions", p).input("replacement", p).input("valid", valid)
                .named("first").rotaryPositions(100, "positions", "valid")
                .named("second").rotaryPositions(10_000, "positions", "valid").build();
        var path = directory.resolve("two-positions.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));
        var revision = ModelRevision.open(Artifacts.load(path));
        var source = revision.authoredSource().orElseThrow();
        var uses = revision.definition().children();
        var replacement = source.inputs().stream().filter(input -> input.name().equals("replacement")).findFirst().orElseThrow();
        var from = new ModelStructure.Anchor(List.of(), source.graph().inputs().get(replacement.graphInputIndex()));
        var id = uses.getLast().useId().orElseThrow();
        var changed = revision.withRotaryBase(id, 4).withOperand(id, 1, from);
        Artifacts.save(path, changed.build(true).artifact());
        var saved = Artifacts.load(path);
        var reopened = ModelRevision.open(saved);
        var after = reopened.definition().children();
        assertEquals(uses.stream().map(ModelStructure::useId).toList(), after.stream().map(ModelStructure::useId).toList());
        assertEquals(List.of("100.0", "4.0"), after.stream().map(use -> use.attributes().get("base")).toList());
        var input = HostValue.floats(shape, 1, 2, 3, 4, Float.NaN, Float.NaN, Float.NaN, Float.NaN);
        var position = HostValue.longs(bt, -1, Long.MIN_VALUE);
        var alternate = HostValue.longs(bt, -3, Long.MAX_VALUE);
        var padding = mask(bt, (byte) 1, (byte) 0);
        float[] expected = new float[8], gradient = new float[8];
        for (int pair = 0; pair < 2; pair++) {
            double angle = -Math.pow(100, -.5 * pair) - 3 * Math.pow(4, -.5 * pair);
            double c = Math.cos(angle), s = Math.sin(angle);
            int i = 2 * pair;
            expected[i] = (float) ((i + 1) * c - (i + 2) * s);
            expected[i + 1] = (float) ((i + 1) * s + (i + 2) * c);
            gradient[i] = (float) (c + s);
            gradient[i + 1] = (float) (c - s);
        }
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            try (var session = execution.load(saved).compileInference()) {
                assertArrayEquals(expected, session.run(List.of(input, position, alternate, padding)).getFirst().toFloatArray(), 3e-6f);
            }
            var restored = reopened.build(true).model().orElseThrow();
            var leaves = restored.inputDescriptors().stream().map(Tensor::input).toList();
            var output = restored.forward(leaves).getFirst();
            var bindings = Map.of(leaves.get(0), input, leaves.get(1), position, leaves.get(2), alternate, leaves.get(3), padding);
            assertArrayEquals(gradient, execution.backward(output.sum(), List.of(leaves.getFirst()), bindings)
                    .gradients().getFirst().toFloatArray(), 3e-6f);
        }
    }

    @Test void lowerTypesRotateInFloat32BeforeFinalCast() {
        Shape shape = Shape.of(1, 1, 1, 4);
        Tensor p = Tensor.input(DataType.INT32, Shape.of(1, 1));
        float[] values = {1.25f, -.75f, 2f, .5f};
        int position = -3;
        float[] expected = new float[values.length], gradient = new float[values.length];
        for (int pair = 0; pair < 2; pair++) {
            double angle = position * Math.pow(10000, -.5 * pair), c = Math.cos(angle), s = Math.sin(angle);
            expected[2 * pair] = (float) (values[2 * pair] * c - values[2 * pair + 1] * s);
            expected[2 * pair + 1] = (float) (values[2 * pair] * s + values[2 * pair + 1] * c);
            gradient[2 * pair] = (float) (c + s);
            gradient[2 * pair + 1] = (float) (c - s);
        }
        try (var runtime = XlaBackend.open()) {
            var execution = Execution.on(runtime);
            for (DataType type : List.of(DataType.FLOAT32, DataType.FLOAT16, DataType.BFLOAT16)) {
                Tensor x = Tensor.input(type, shape);
                var value = HostValue.copyOf(x.descriptor(), HostValue.fromNestedArray(type, values).toByteArray());
                var bindings = Map.of(x, value, p, HostValue.ints(Shape.of(1, 1), position));
                float tolerance = type == DataType.BFLOAT16 ? .02f : type == DataType.FLOAT16 ? .002f : 3e-7f;
                var result = TransformerOps.rotary(x, p, 10000);
                assertEquals(x.descriptor(), result.descriptor());
                var actual = execution.compute(List.of(result.cast(DataType.FLOAT32),
                        Autograd.grad(result.sum(), x).cast(DataType.FLOAT32)), bindings);
                assertArrayEquals(expected, actual.getFirst().toFloatArray(), tolerance);
                assertArrayEquals(gradient, actual.getLast().toFloatArray(), tolerance);
            }
        }
    }

    @Test void learnedMaskSanitizesInvalidPositionsAndNonfiniteInputsBeforeGatherAndBackward() {
        var descriptor = new TensorDescriptor(DataType.FLOAT64, Shape.of(1, 3, 2));
        var model = Positions.learned("pos", descriptor, 3, true, true,
                PrecisionPolicy.FLOAT64, InitializationOptions.defaults(1));
        var inputs = model.inputDescriptors().stream().map(Tensor::input).toList();
        Tensor x = inputs.getFirst(), p = inputs.get(1), valid = inputs.getLast();
        Tensor table = model.stateInputs().get("pos/weight");
        var bindings = Map.of(x, HostValue.doubles(descriptor.shape(), 1, 2, Double.NaN, Double.NaN, Double.NaN, Double.NaN),
                p, HostValue.longs(Shape.of(1, 3), 2, Long.MIN_VALUE, Long.MAX_VALUE),
                valid, mask(Shape.of(1, 3), (byte) 1, (byte) 0, (byte) 0),
                table, HostValue.doubles(Shape.of(3, 2), 10, 20, 30, 40, 50, 60));
        Tensor output = model.forward(inputs).getFirst();
        try (var runtime = XlaBackend.open()) {
            var execution = Execution.on(runtime);
            assertArrayEquals(new double[]{51, 62, 0, 0, 0, 0}, execution.compute(output, bindings).toDoubleArray());
            var gradients = execution.backward(output.sum(), List.of(x, table), bindings).gradients();
            assertArrayEquals(new double[]{1, 1, 0, 0, 0, 0}, gradients.get(0).toDoubleArray());
            assertArrayEquals(new double[]{0, 0, 0, 0, 1, 1}, gradients.get(1).toDoubleArray());
        }
    }

    @Test void activeLearnedPositionsRejectNegativeAndUpperBoundInsteadOfClamping() {
        var descriptor = new TensorDescriptor(DataType.FLOAT64, Shape.of(1, 1, 2));
        var model = Positions.learned("pos", descriptor, 3, true, false,
                PrecisionPolicy.FLOAT64, InitializationOptions.defaults(1));
        var inputs = model.inputDescriptors().stream().map(Tensor::input).toList();
        Tensor table = model.stateInputs().get("pos/weight");
        Tensor output = model.forward(inputs).getFirst();
        try (var runtime = XlaBackend.open(); var function = Execution.on(runtime).function(output)
                .inputs(inputs.getFirst(), inputs.get(1), table).compile()) {
            for (long position : new long[]{-1, 3}) assertThrows(RuntimeException.class, () -> function.run(List.of(
                    HostValue.doubles(descriptor.shape(), 0, 0).toByteArray(), HostValue.longs(Shape.of(1, 1), position).toByteArray(),
                    HostValue.doubles(Shape.of(3, 2), 1, 2, 3, 4, 5, 6).toByteArray())));
        }
    }

    @Test void rotaryMaskMakesInactiveNanRowsAndTheirGradientsExactlyZero() {
        var descriptor = new TensorDescriptor(DataType.FLOAT64, Shape.of(1, 2, 2, 2));
        var model = Positions.rotaryModel(descriptor, true, true, 10000, PrecisionPolicy.FLOAT64);
        var inputs = model.inputDescriptors().stream().map(Tensor::input).toList();
        var bindings = Map.of(inputs.getFirst(), HostValue.doubles(descriptor.shape(),
                        1, 2, Double.NaN, Double.NaN, 3, 4, Double.NaN, Double.NaN),
                inputs.get(1), HostValue.longs(Shape.of(1, 2), 0, Long.MIN_VALUE),
                inputs.getLast(), mask(Shape.of(1, 2), (byte) 1, (byte) 0));
        Tensor output = model.forward(inputs).getFirst();
        try (var runtime = XlaBackend.open()) {
            var execution = Execution.on(runtime);
            assertArrayEquals(new double[]{1, 2, 0, 0, 3, 4, 0, 0}, execution.compute(output, bindings).toDoubleArray());
            assertArrayEquals(new double[]{1, 1, 0, 0, 1, 1, 0, 0}, execution.backward(output.sum(),
                    List.of(inputs.getFirst()), bindings).gradients().getFirst().toDoubleArray());
        }
    }

    @Test void autoPositionsSpecializeForDifferentBatchAndTimeBucketsWithoutRecapture() {
        var batch = new DynamicDimension("B");
        var time = new DynamicDimension("T");
        var learnedInput = new TensorDescriptor(DataType.FLOAT64,
                Shape.ofDimensions(batch, time, new StaticDimension(2)));
        var learned = Positions.learned("pos", learnedInput, 4, PrecisionPolicy.FLOAT64, 3);
        Tensor x = Tensor.input(learnedInput), table = learned.stateInputs().get("pos/weight");
        var rotaryInput = new TensorDescriptor(DataType.FLOAT64,
                Shape.ofDimensions(batch, new StaticDimension(1), time, new StaticDimension(2)));
        var rotary = Positions.rotaryModel(rotaryInput, false, false, 10000, PrecisionPolicy.FLOAT64);
        Tensor q = Tensor.input(rotaryInput);
        try (var runtime = XlaBackend.open();
             var absolute = Execution.on(runtime).function(learned.forward(x)).inputs(x, table).compilePolymorphic(2);
             var rotation = Execution.on(runtime).function(rotary.forward(q)).inputs(q).compilePolymorphic(2)) {
            for (int[] bucket : List.of(new int[]{1, 2}, new int[]{2, 4}, new int[]{1, 3})) {
                int b = bucket[0], t = bucket[1];
                double[] zeros = new double[b * t * 2], expected = new double[zeros.length], ones = new double[zeros.length];
                Arrays.fill(ones, 1);
                for (int row = 0; row < b * t; row++) { expected[2 * row] = 10 * (row % t); expected[2 * row + 1] = 10 * (row % t) + 1; }
                assertArrayEquals(expected, absolute.run(List.of(HostValue.doubles(Shape.of(b, t, 2), zeros),
                        HostValue.doubles(Shape.of(4, 2), 0, 1, 10, 11, 20, 21, 30, 31))).getFirst().toDoubleArray());
                var rotated = rotation.run(List.of(HostValue.doubles(Shape.of(b, 1, t, 2), ones))).getFirst().toDoubleArray();
                for (int row = 0; row < b * t; row++) {
                    assertEquals(Math.cos(row % t) - Math.sin(row % t), rotated[2 * row], 1e-13);
                    assertEquals(Math.sin(row % t) + Math.cos(row % t), rotated[2 * row + 1], 1e-13);
                }
            }
        }
    }

    @Test void savedPositionProgramsReloadAndSpecializeNewSequenceBuckets() throws Exception {
        var batch = new DynamicDimension("batch");
        var time = new DynamicDimension("time");
        var btc = new TensorDescriptor(DataType.FLOAT64, Shape.ofDimensions(batch, time, new StaticDimension(2)));
        var bhtd = new TensorDescriptor(DataType.FLOAT64,
                Shape.ofDimensions(batch, new StaticDimension(1), time, new StaticDimension(2)));
        var options = new InitializationOptions(4, (in, out) -> Initializers.constant(2), Initializers.zeros());
        var learned = Positions.learned("pos", btc, 4, false, false, PrecisionPolicy.FLOAT64, options);
        var rotary = Positions.rotaryModel(bhtd, false, false, 10000, PrecisionPolicy.FLOAT64);
        for (var model : List.of(learned, rotary)) {
            boolean absolute = model == learned;
            Path path = directory.resolve(absolute ? "learned.synmodel" : "rotary.synmodel");
            try (var runtime = XlaBackend.open();
                 var session = Execution.on(runtime).inference(model).compile()) {
                Shape first = absolute ? Shape.of(1, 2, 2) : Shape.of(1, 1, 2, 2);
                session.run(List.of(HostValue.doubles(first, 1, 1, 1, 1)));
                session.save(path);
            }
            try (var runtime = XlaBackend.open();
                 var loaded = Execution.on(runtime).load(path).compileInference()) {
                double[] ones = new double[12]; Arrays.fill(ones, 1);
                Shape second = absolute ? Shape.of(2, 3, 2) : Shape.of(2, 1, 3, 2);
                double[] actual = loaded.run(List.of(HostValue.doubles(second, ones))).getFirst().toDoubleArray();
                for (int row = 0; row < 6; row++) {
                    assertEquals(absolute ? 3 : Math.cos(row % 3) - Math.sin(row % 3), actual[2 * row], 1e-13);
                    assertEquals(absolute ? 3 : Math.sin(row % 3) + Math.cos(row % 3), actual[2 * row + 1], 1e-13);
                }
                assertTrue(loaded.program().dimensions().isEmpty());
            }
        }
    }

    private static HostValue mask(Shape shape, byte... values) {
        return HostValue.copyOf(new TensorDescriptor(DataType.BOOL, shape), values);
    }
}
