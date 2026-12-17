package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelBuilder;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.LossReduction;
import io.github.pho001.synaptik.tensor.ops.ActivationOps;
import io.github.pho001.synaptik.tensor.ops.ClassificationLossOps;
import io.github.pho001.synaptik.tensor.ops.PopulationBatchNormOps;
import io.github.pho001.synaptik.tensor.ops.PopulationBatchNormOps.Layout;
import io.github.pho001.synaptik.tensor.ops.PopulationBatchNormOps.Statistic;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalLong;
import java.util.Set;
import java.util.function.Supplier;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class NativeActivationNormalizationLossTest {
    @TempDir Path directory;

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void softplusDerivativesAreSmoothAtZeroForTensorAndBothBuilderInputs(String provider) {
        var shape = Shape.of(5);
        var x = Tensor.input(DataType.FLOAT32, shape);
        var inputs = Map.of(x, HostValue.floats(shape, -1000, -1, 0, 1, 1000));
        var exact = Model.builder().inputExact(x.descriptor()).precision(PrecisionPolicy.FLOAT16).named("smooth").softplus().build();
        var sequential = Model.builder().input(x.descriptor()).softplus().build();
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            var execution = Execution.on(runtime);
            for (var y : List.of(ActivationOps.softplus(x), exact.forward(x), sequential.forward(x))) {
                assertEquals(x.descriptor(), y.descriptor());
                var first = Autograd.grad(y.sum(), x);
                var second = Autograd.grad(first.sum(), x);
                var result = execution.compute(List.of(y, first, second), inputs);
                assertArrayEquals(new float[]{0, .3132617f, .6931472f, 1.3132617f, 1000}, result.get(0).toFloatArray(), 1e-6f);
                assertArrayEquals(new float[]{0, .2689414f, .5f, .7310586f, 1}, result.get(1).toFloatArray(), 1e-6f);
                assertArrayEquals(new float[]{0, .1966119f, .25f, .1966119f, 0}, result.get(2).toFloatArray(), 1e-6f);
            }
            var mishFirst = Autograd.grad(ActivationOps.mish(x).sum(), x);
            var mishSecond = Autograd.grad(mishFirst.sum(), x);
            var mish = execution.compute(List.of(mishFirst, mishSecond), inputs);
            assertEquals(.6f, mish.get(0).toFloatArray()[2], 1e-6f);
            assertEquals(.64f, mish.get(1).toFloatArray()[2], 1e-6f);
        }
    }

    @ParameterizedTest
    @EnumSource(value = PrecisionPolicy.class, names = {"FLOAT64", "MIXED_BFLOAT16", "MIXED_FLOAT16"})
    void softplusAndSoftmaxesHonorPrecisionAndSignedAxis(PrecisionPolicy policy) {
        var shape = Shape.of(2, 3);
        var input = Tensor.input(DataType.FLOAT32, shape);
        var castType = policy == PrecisionPolicy.FLOAT64 ? DataType.FLOAT32 : policy.computeType();
        Supplier<ModelBuilder> afterCast = () -> Model.builder().input(input.descriptor()).precision(policy).cast(castType);
        var smooth = afterCast.get().softplus().build().forward(input);
        var probabilities = afterCast.get().softmax(-2).build().forward(input);
        var logs = afterCast.get().logSoftmax(-2).build().forward(input);

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var actual = Execution.on(runtime).compute(List.of(smooth, probabilities, logs),
                    Map.of(input, HostValue.floats(shape, 0, 2, -1000, 0, 0, 0)));
            assertEquals(castType, actual.get(0).descriptor().dataType());
            assertEquals(DataType.FLOAT32, actual.get(1).descriptor().dataType());
            assertEquals(DataType.FLOAT32, actual.get(2).descriptor().dataType());
            assertArrayEquals(new float[]{.5f, .8807971f, 0, .5f, .1192029f, 1}, actual.get(1).toFloatArray(), 1e-6f);
            assertArrayEquals(new float[]{-.6931472f, -.126928f, -1000, -.6931472f, -2.126928f, 0},
                    actual.get(2).toFloatArray(), 1e-6f);
        }
    }

    @ParameterizedTest
    @CsvSource({"BFLOAT16, BFLOAT16, 0.01", "MIXED_BFLOAT16, FLOAT32, 1e-6"})
    void exactInputSoftmaxesNormalizeColumnsOfBfloat16Logits(PrecisionPolicy policy, DataType outputType, float tolerance) {
        var logits = HostValue.fromNestedArray(DataType.BFLOAT16, new float[][]{{0, 2, -2}, {0, 0, 0}});
        var x = Tensor.input(logits.descriptor());
        var probabilities = Model.builder().inputExact(x.descriptor()).precision(policy).softmax(-2).build().forward(x);
        var logs = Model.builder().inputExact(x.descriptor()).precision(policy).logSoftmax(-2).build().forward(x);
        var expected = new TensorDescriptor(outputType, Shape.of(2, 3));
        assertEquals(expected, probabilities.descriptor());
        assertEquals(expected, logs.descriptor());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var outputs = Execution.on(runtime).compute(List.of(probabilities.cast(DataType.FLOAT32), logs.cast(DataType.FLOAT32)),
                    Map.of(x, logits));
            assertArrayEquals(new float[]{.5f, .8807971f, .1192029f, .5f, .1192029f, .8807971f}, outputs.getFirst().toFloatArray(), tolerance);
            assertArrayEquals(new float[]{-.6931472f, -.126928f, -2.126928f, -.6931472f, -2.126928f, -.126928f},
                    outputs.getLast().toFloatArray(), tolerance);
        }
    }

    @Test void softplusRejectsIntegerActivationsOnBothModelPaths() {
        var input = Tensor.input(DataType.INT32, Shape.of(2)).descriptor();
        assertThrows(IllegalArgumentException.class, () -> Model.builder().inputExact(input).softplus().build());
        assertThrows(IllegalArgumentException.class, () -> Model.builder().input(input).softplus().build());
    }

    @ParameterizedTest
    @CsvSource({"FLOAT64, 1e-14", "FLOAT32, 1e-7", "FLOAT16, 1e-3", "BFLOAT16, 5e-3"})
    void leakyReluAndEluMatchAcrossTensorExactInputAndCast(DataType type, double tolerance) {
        double slope = -0.123456789012345;
        double alpha = 1.23456789012345;
        var shape = Shape.of(3);
        var x = Tensor.input(DataType.FLOAT64, shape);
        Supplier<ModelBuilder> afterCast = () -> Model.builder().input(x.descriptor()).precision(PrecisionPolicy.FLOAT64).cast(type);
        var input = x.cast(type);
        Supplier<ModelBuilder> exact = () -> Model.builder().inputExact(input.descriptor()).precision(PrecisionPolicy.MIXED_BFLOAT16);
        var inputs = Map.of(x, HostValue.doubles(shape, -1, 0, 1000));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var execution = Execution.on(runtime);
            for (var leaky : List.of(ActivationOps.leakyRelu(input, slope),
                    exact.get().named("leaky").leakyRelu(slope).build().forward(input),
                    afterCast.get().leakyRelu(slope).build().forward(x))) {
                assertActivation(execution, inputs, x, input.descriptor(), leaky, tolerance,
                        new double[]{-slope, 0, 1000}, new double[]{slope, 1, 1});
            }
            for (var elu : List.of(ActivationOps.elu(input, alpha),
                    exact.get().named("elu").elu(alpha).build().forward(input),
                    afterCast.get().elu(alpha).build().forward(x))) {
                assertActivation(execution, inputs, x, input.descriptor(), elu, tolerance,
                        new double[]{alpha * Math.expm1(-1), 0, 1000}, new double[]{alpha * Math.exp(-1), 1, 1});
            }
        }
    }

    private static void assertActivation(Execution execution, Map<Tensor, HostValue> inputs, Tensor x, TensorDescriptor descriptor,
                                         Tensor output, double tolerance, double[] values, double[] derivatives) {
        assertEquals(descriptor, output.descriptor());
        var actual = execution.compute(List.of(output.cast(DataType.FLOAT64), Autograd.grad(output.sum(), x)), inputs);
        assertArrayEquals(values, actual.getFirst().toDoubleArray(), tolerance);
        var gradient = actual.getLast().toDoubleArray();
        assertArrayEquals(derivatives, gradient, tolerance);
        assertEquals(1.0, gradient[1]); // x = 0 selects the nonnegative branch in both activations.
    }

    @Test void floatOverloadsKeepTheLeakyReluBranchForNaNAndTheOuterSeluScale() {
        var shape = Shape.of(4);
        var x = Tensor.input(DataType.FLOAT32, shape);
        var leaky = ActivationOps.leakyRelu(x, .25f);
        var selu = ActivationOps.elu(x, .25f, .5f);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var actual = Execution.on(runtime).compute(List.of(leaky, Autograd.grad(leaky.sum(), x), selu),
                    Map.of(x, HostValue.floats(shape, -1, 0, 2, Float.NaN)));
            assertArrayEquals(new float[]{-.25f, 0, 2, Float.NaN}, actual.get(0).toFloatArray());
            assertArrayEquals(new float[]{.25f, 1, 1, 1}, actual.get(1).toFloatArray());
            assertArrayEquals(new float[]{(float) (.125 * Math.expm1(-1)), 0, 1, Float.NaN},
                    actual.get(2).toFloatArray(), 1e-7f);
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void eluAndLeakyReluKeepNaNAndSignedZerosOnTheLinearBranch(String provider) {
        var shape = Shape.of(3);
        var x = Tensor.input(DataType.FLOAT64, shape);
        var inputs = Map.of(x, HostValue.doubles(shape, Double.NaN, -0.0, +0.0));
        record Activation(String name, Tensor output, double scale) {}
        var cases = List.of(
                new Activation("float leaky ReLU", ActivationOps.leakyRelu(x, .25f), 1),
                new Activation("double leaky ReLU", ActivationOps.leakyRelu(x, .25), 1),
                new Activation("float ELU", ActivationOps.elu(x, .25f, 1f), 1),
                new Activation("double ELU", ActivationOps.elu(x, .25), 1),
                new Activation("SELU", ActivationOps.elu(x, .25f, .5f), .5));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            var execution = Execution.on(runtime);
            for (var activation : cases) {
                var y = activation.output();
                var actual = execution.compute(List.of(y, Autograd.grad(y.sum(), x)), inputs);
                assertArrayEquals(new double[]{Double.NaN, -0.0, +0.0}, actual.getFirst().toDoubleArray(), activation.name());
                double scale = activation.scale();
                assertArrayEquals(new double[]{scale, scale, scale}, actual.getLast().toDoubleArray(), activation.name());
            }
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void narrowEluRoundsCoefficientsBeforeFloat32Arithmetic(String provider) {
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            var execution = Execution.on(runtime);
            for (var type : List.of(DataType.FLOAT16, DataType.BFLOAT16)) {
                var x = Tensor.input(type, Shape.of(3));
                float negative = type == DataType.FLOAT16 ? -.1875f : -.125f;
                float spacing = type == DataType.FLOAT16 ? 0x1p-10f : 0x1p-7f;
                // Just below their respective midpoints, alpha rounds to 1.5 and gamma to .75.
                float alpha = Math.nextDown(1.5f + spacing / 2);
                float gamma = Math.nextDown(.75f + spacing / 4);
                double aboveMidpoint = Math.nextUp(1.5 + spacing / 2);
                var outputs = List.of(ActivationOps.elu(x, alpha, 1f), ActivationOps.elu(x, (double) alpha),
                        ActivationOps.elu(x, alpha, gamma), ActivationOps.elu(x, aboveMidpoint));
                var actual = execution.compute(outputs, Map.of(x, HostValue.fromNestedArray(type, new float[]{negative, 1.25f, -64})));
                for (var output : actual) assertEquals(x.descriptor(), output.descriptor());

                float expm1 = (float) Math.expm1(negative);
                var expected = HostValue.fromNestedArray(type, new float[]{1.5f * expm1, 1.25f, -1.5f});
                assertArrayEquals(expected.toByteArray(), actual.get(0).toByteArray());
                assertArrayEquals(expected.toByteArray(), actual.get(1).toByteArray());
                var scaled = HostValue.fromNestedArray(type, new float[]{.75f * (1.5f * expm1), .9375f, -1.125f});
                assertArrayEquals(scaled.toByteArray(), actual.get(2).toByteArray());
                float roundedUp = 1.5f + spacing;
                var precise = HostValue.fromNestedArray(type, new float[]{roundedUp * expm1, 1.25f, -roundedUp});
                assertArrayEquals(precise.toByteArray(), actual.get(3).toByteArray());
            }
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void float64EluRetainsThePrecisionOfItsCoefficientAndInput(String provider) {
        double alpha = 1.0 + 0x1p-30;
        var x = Tensor.input(DataType.FLOAT64, Shape.of(3));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            var outputs = Execution.on(runtime).compute(List.of(ActivationOps.elu(x, alpha), ActivationOps.elu(x, (float) alpha, 1f)),
                    Map.of(x, HostValue.doubles(x.descriptor().shape(), -64, alpha, -1)));
            double expm1 = Math.expm1(-1);
            assertArrayEquals(new double[]{-alpha, alpha, alpha * expm1}, outputs.getFirst().toDoubleArray(), 1e-15);
            assertArrayEquals(new double[]{-1, alpha, expm1}, outputs.getLast().toDoubleArray(), 1e-15);
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void editedActivationParametersSurviveAuthoredArtifactReload(String provider) throws Exception {
        var shape = Shape.of(2, 3);
        var descriptor = new TensorDescriptor(DataType.FLOAT64, shape);
        var model = Model.builder().inputExact(descriptor).precision(PrecisionPolicy.FLOAT64)
                .named("project").linear(3, false).fork("activations")
                .branch("leak", branch -> branch.named("leakyRelu").leakyRelu(.25))
                .branch("exp", branch -> branch.named("elu").elu(.5))
                .branch("probability", branch -> branch.named("softmax").softmax(-1))
                .branch("logProbability", branch -> branch.named("logSoftmax").logSoftmax(-1))
                .branch("gaussian", branch -> branch.named("gelu").gelu())
                .concat(0).build();
        var state = model.initialState(Map.of("project/weight",
                HostValue.doubles(Shape.of(3, 3), 1, 0, 0, 0, 1, 0, 0, 0, 1).toByteArray()));

        var originalPath = directory.resolve("activations.synmodel");
        Artifacts.save(originalPath, ModelPreparation.inference(model, state));
        var original = Artifacts.open(originalPath).artifact();
        var revision = ModelRevision.open(original);
        var uses = List.of("leak/leakyRelu", "exp/elu", "probability/softmax", "logProbability/logSoftmax", "gaussian/gelu")
                .stream().map(name -> activationUse(revision.definition(), "activations/" + name)).toList();
        var ids = uses.stream().map(use -> use.useId().orElseThrow()).toList();

        double slope = .25 + 0x1p-30;
        double alpha = .5 + 0x1p-30;
        var edited = revision.withActivationParameter(ids.get(0), slope)
                .withActivationParameter(ids.get(1), alpha)
                .withActivationAxis(ids.get(2), -2)
                .withActivationAxis(ids.get(3), -2)
                .withGeluApproximation(ids.get(4), true).build(true).artifact();
        var editedPath = directory.resolve("activations-edited.synmodel");
        Artifacts.save(editedPath, edited);
        var restored = Artifacts.open(editedPath).artifact();
        var reopened = ModelRevision.open(restored);
        assertTrue(reopened.authoredSource().isPresent());
        var savedUses = uses.stream().map(use -> activationUse(reopened.definition(), use.layer().name())).toList();
        assertEquals(ids, savedUses.stream().map(use -> use.useId().orElseThrow()).toList());
        assertEquals(Double.toString(slope), savedUses.get(0).attributes().get("negativeSlope"));
        assertEquals(Double.toString(alpha), savedUses.get(1).attributes().get("alpha"));
        assertEquals("-2", savedUses.get(2).attributes().get("axis"));
        assertEquals("-2", savedUses.get(3).attributes().get("axis"));
        assertEquals("geluTanhApproximation", savedUses.get(4).layer().kind());
        assertEquals(state.schema(), restored.state().schema());
        assertEquals(-1L, state.data("project/weight").mismatch(restored.state().data("project/weight")));

        double[] logits = {-2, -1, 0, 1, 3, 2};
        var args = List.of(HostValue.doubles(shape, logits));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            var execution = Execution.on(runtime);
            for (var artifact : List.of(original, restored)) {
                boolean revised = artifact == restored;
                try (var session = execution.load(artifact).compileInference()) {
                    var value = session.run(args).getFirst();
                    assertEquals(new TensorDescriptor(DataType.FLOAT64, Shape.of(10, 3)), value.descriptor());
                    double[] result = value.toDoubleArray();
                    double s = revised ? slope : .25, a = revised ? alpha : .5;
                    assertArrayEquals(new double[]{-2 * s, -s, 0, 1, 3, 2}, Arrays.copyOfRange(result, 0, 6), 1e-13);
                    assertArrayEquals(new double[]{a * Math.expm1(-2), a * Math.expm1(-1), 0, 1, 3, 2},
                            Arrays.copyOfRange(result, 6, 12), 1e-13);
                    double rowSum = 1 + Math.exp(-1) + Math.exp(-2);
                    // The three column pairs differ by 3, 4, and 2, respectively.
                    double p0 = 1 / (1 + Math.exp(3)), p1 = 1 / (1 + Math.exp(4)), p2 = 1 / (1 + Math.exp(2));
                    double[] probabilities = revised
                            ? new double[]{p0, p1, p2, 1 - p0, 1 - p1, 1 - p2}
                            : new double[]{Math.exp(-2) / rowSum, Math.exp(-1) / rowSum, 1 / rowSum,
                                    Math.exp(-2) / rowSum, 1 / rowSum, Math.exp(-1) / rowSum};
                    assertArrayEquals(probabilities, Arrays.copyOfRange(result, 12, 18), 1e-12);
                    assertArrayEquals(Arrays.stream(probabilities).map(Math::log).toArray(),
                            Arrays.copyOfRange(result, 18, 24), 1e-12);
                    double[] gelu = revised
                            ? Arrays.stream(logits).map(x -> .5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI)
                                    * (x + .044715 * x * x * x)))).toArray()
                            : new double[]{-.0455002638963584, -.1586552539314571, 0,
                                    .8413447460685429, 2.99595030590511, 1.9544997361036416};
                    assertArrayEquals(gelu, Arrays.copyOfRange(result, 24, 30), 1e-12);
                }
            }
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void runsEditedUnrankedActivationAxesAfterReopening(String provider) throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.unranked());
        var values = HostValue.floats(Shape.of(2, 2), 0, 3, 0, 0);
        var probability = new float[]{0.5f, .95257413f, 0.5f, .047425874f};
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            for (boolean log : List.of(false, true)) {
                var builder = Model.builder().inputExact(input).named("activation");
                var model = (log ? builder.logSoftmax(-1) : builder.softmax(-1)).build();
                var revision = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
                var id = revision.definition().children().getFirst().useId().orElseThrow();
                var path = directory.resolve(log ? "unranked-log.synmodel" : "unranked-softmax.synmodel");
                Artifacts.save(path, revision.withActivationAxis(id, 0).build(true).artifact());
                try (var session = Execution.on(runtime).load(Artifacts.load(path)).compileInference()) {
                    var result = session.run(List.of(values)).getFirst();
                    var expected = probability.clone();
                    if (log) for (int i = 0; i < expected.length; i++) expected[i] = (float) Math.log(expected[i]);
                    assertArrayEquals(expected, result.toFloatArray(), 1e-6f);
                }
            }
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void scanActivationCoefficientCannotChangeAnObservedProductHistory(boolean nested) throws Exception {
        var slice = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        var sequence = slice.withShape(Shape.of(2, 2));
        var step = Model.builder().inputExact(slice).named("leaky").leakyRelu(.25).build();
        var input = nested ? sequence.withShape(Shape.of(1, 2, 2)) : sequence;
        var builder = Model.builder().inputExact(input);
        if (nested) {
            var inner = Model.builder().inputExact(sequence).scan("map", step).build();
            builder.scan("batch", inner);
        } else {
            builder.scan("map", step);
        }
        var model = builder.named("read").identity().build();
        var original = directory.resolve("scan-activation.synmodel");
        Artifacts.save(original, ModelPreparation.inference(model, model.initialState()));
        var revision = ModelRevision.open(Artifacts.load(original));
        var source = revision.authoredSource().orElseThrow();

        var leaky = activationUse(source.structure(), nested ? "batch/step/map/step/leaky" : "map/step/leaky");
        var anchor = leaky.anchor().orElseThrow();
        assertEquals(nested ? 2 : 1, anchor.region().size());
        var enclosing = new ArrayList<GraphNode>(anchor.region().size());
        var local = source.graph();
        for (var scope : anchor.region()) {
            var node = local.node(scope.enclosingNode());
            enclosing.add(node);
            local = assertInstanceOf(GraphOperation.Scan.class, node.operation()).body().graph();
        }
        var ports = new AuthoredPorts(local);
        var select = ports.producer(anchor.result());
        assertEquals(new GraphOperation.Primitive(new ElementwiseOperation.Where()), select.operation());
        var history = select.inputs().get(1);
        assertEquals(new GraphOperation.Primitive(new ElementwiseOperation.ScalarMul(ScalarValue.float32(.25f))),
                ports.producer(history).operation());
        for (var node : enclosing.reversed()) {
            var body = ((GraphOperation.Scan) node.operation()).body();
            int role = body.residuals().indexOf(history);
            assertTrue(role >= 0);
            history = node.outputs().get(body.results().size() + role);
        }

        var read = activationUse(source.structure(), "read");
        var observed = revision.withOperand(read.useId().orElseThrow(), 0, new ModelStructure.Anchor(List.of(), history));
        var observedPath = directory.resolve("observed-history.synmodel");
        Artifacts.save(observedPath, observed.build(true).artifact());
        var observedArtifact = Artifacts.load(observedPath);
        var leakyId = leaky.useId().orElseThrow();
        var edited = revision.withActivationParameter(leakyId, .5).build(true).artifact();

        var args = List.of(HostValue.floats(input.shape(), -4, 4, -8, 8));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var execution = Execution.on(runtime);
            try (var session = execution.load(observedArtifact).compileInference()) {
                // Positive lanes read x * .25 rather than the activation's unchanged x.
                assertArrayEquals(new float[]{-1, 1, -2, 2}, session.run(args).getFirst().toFloatArray());
            }
            try (var session = execution.load(edited).compileInference()) {
                var value = session.run(args).getFirst();
                assertEquals(input, value.descriptor());
                assertArrayEquals(new float[]{-2, 4, -4, 8}, value.toFloatArray());
            }
        }
        var reopened = ModelRevision.open(observedArtifact);
        assertThrows(IllegalArgumentException.class, () -> reopened.withActivationParameter(leakyId, .5));
    }

    private static ModelStructure activationUse(ModelStructure root, String name) {
        var pending = new ArrayDeque<ModelStructure>();
        pending.add(root);
        while (!pending.isEmpty()) {
            var use = pending.removeFirst();
            if (use.layer().name().equals(name)) return use;
            pending.addAll(use.children());
        }
        throw new AssertionError("Missing activation: " + name);
    }

    @Test void activationsKeepStrictThresholdsAndSmallExponentialResults() {
        var shape = Shape.of(5);
        var input = Tensor.input(DataType.FLOAT64, shape);
        var outputs = List.of(ActivationOps.thresholdedRelu(input, 1), ActivationOps.shrink(input, 1, .25f),
                ActivationOps.elu(input, 1, 1), ActivationOps.softplus(input));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var result = Execution.on(runtime).compute(outputs,
                    Map.of(input, HostValue.doubles(shape, -40, -1, -1e-20, 1, 2)));
            assertArrayEquals(new double[]{0, 0, 0, 0, 2}, result.get(0).toDoubleArray());
            assertArrayEquals(new double[]{-39.75, 0, 0, 0, 1.75}, result.get(1).toDoubleArray());
            assertEquals(-1e-20, result.get(2).toDoubleArray()[2], 1e-35);
            assertEquals(Math.log1p(Math.exp(-40)), result.get(3).toDoubleArray()[0], 1e-32);
        }
    }

    @Test void populationRunningVarianceDiffersFromResidentUnbiasedVariance() {
        var shape = Shape.of(2, 1);
        var channel = Shape.of(1);
        var input = Tensor.input(DataType.FLOAT32, shape);
        var one = Tensor.full(channel, ScalarValue.float32(1));
        var zero = Tensor.full(channel, ScalarValue.float32(0));
        var previousVariance = Tensor.full(channel, ScalarValue.float32(20));
        var population = PopulationBatchNormOps.training(input, one, zero, zero, previousVariance,
                Layout.CHANNELS, 1, .25f, Set.of(Statistic.BATCH_VARIANCE, Statistic.RUNNING_VARIANCE));
        var resident = input.batchNormTraining(1, one, zero, zero, previousVariance,
                ScalarValue.float32(.75f), ScalarValue.float32(1));
        assertNull(population.runningMean());
        assertNull(population.batchMean());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var result = Execution.on(runtime).compute(List.of(population.output(), population.runningVariance(),
                    population.batchVariance(), resident.nextRunningVariance()),
                    Map.of(input, HostValue.floats(shape, 2, 6)));
            float normalized = (float) (2 / Math.sqrt(5));
            assertArrayEquals(new float[]{-normalized, normalized}, result.get(0).toFloatArray(), 1e-6f);
            assertArrayEquals(new float[]{8}, result.get(1).toFloatArray());
            assertArrayEquals(new float[]{4}, result.get(2).toFloatArray());
            assertArrayEquals(new float[]{11}, result.get(3).toFloatArray());
        }
    }

    @Test void narrowInferenceDoesNotRoundEpsilonBeforeNormalization() {
        var shape = Shape.of(1, 1);
        var channel = Shape.of(1);
        var source = Tensor.input(DataType.FLOAT32, shape);
        var input = source.cast(DataType.FLOAT16);
        var one = Tensor.full(channel, ScalarValue.float16(1));
        var zero = Tensor.full(channel, ScalarValue.float16(0));
        var output = PopulationBatchNormOps.inference(input, one, zero, zero, zero, Layout.CHANNELS, 1e-8f);
        assertEquals(DataType.FLOAT16, output.descriptor().dataType());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var value = Execution.on(runtime).compute(output.cast(DataType.FLOAT32),
                    Map.of(source, HostValue.floats(shape, 1e-4f)));
            assertArrayEquals(new float[]{1}, value.toFloatArray());
        }
    }

    @Test void channelNormalizationLayersUseDifferentStatisticsAndTrainPerChannelAffines() {
        var shape = Shape.of(1, 4, 2);
        var input = Tensor.input(DataType.FLOAT32, shape);
        var cotangent = Tensor.input(DataType.FLOAT32, shape);
        var policy = PrecisionPolicy.FLOAT32;
        var group = Model.builder().input(input.descriptor()).precision(policy).biases(Initializers.constant(.25))
                .named("group").groupNorm(2, 1).build();
        var instance = Model.builder().input(input.descriptor()).precision(policy).named("instance").instanceNorm(1).build();
        float g = (float) (1 / Math.sqrt(6)), i = (float) (1 / Math.sqrt(2));
        for (String provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            for (var model : List.of(group, instance)) {
                boolean grouped = model == group;
                String prefix = grouped ? "group" : "instance";
                var forward = model.forward(input, ForwardMode.TRAINING);
                assertTrue(forward.updates().isEmpty());
                var output = forward.outputs().getFirst();
                var gradient = output.mul(cotangent).sum().backward();
                var scale = model.stateInputs().get(prefix + "/scale");
                var bias = model.stateInputs().get(prefix + "/bias");
                var state = model.initialState();
                var result = Execution.on(runtime).compute(
                        List.of(model.forward(input), output, gradient.get(input), gradient.get(scale), gradient.get(bias)),
                        Map.of(input, HostValue.floats(shape, 0, 2, 4, 6, 8, 10, 12, 14),
                                cotangent, HostValue.floats(shape, 1, 0, 1, 0, 1, 0, 1, 0),
                                scale, HostValue.copyOf(scale.descriptor(), state.data(prefix + "/scale")),
                                bias, HostValue.copyOf(bias.descriptor(), state.data(prefix + "/bias"))));
                float[] expected = grouped ? new float[]{.25f - 3*g, .25f - g, .25f + g, .25f + 3*g,
                        .25f - 3*g, .25f - g, .25f + g, .25f + 3*g}
                        : new float[]{-i, i, -i, i, -i, i, -i, i};
                float a = g / 4, b = 7*g / 12, c = i / 4;
                float[] dx = grouped ? new float[]{a, -b, b, -a, a, -b, b, -a}
                        : new float[]{c, -c, c, -c, c, -c, c, -c};
                String label = provider + " " + prefix;
                assertArrayEquals(expected, result.get(0).toFloatArray(), 1e-6f, label + " inference");
                assertArrayEquals(expected, result.get(1).toFloatArray(), 1e-6f, label + " training");
                assertArrayEquals(dx, result.get(2).toFloatArray(), 1e-6f, label + " input gradient");
                assertArrayEquals(grouped ? new float[]{-3*g, g, -3*g, g} : new float[]{-i, -i, -i, -i},
                        result.get(3).toFloatArray(), 1e-6f, label + " scale gradient");
                assertArrayEquals(new float[]{1, 1, 1, 1}, result.get(4).toFloatArray(), 1e-6f, label + " bias gradient");
            }
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void groupNormRetainsSmallVarianceAroundALargeMean(String provider) {
        var shape = Shape.of(1, 2, 1);
        var model = Model.builder().input(DataType.FLOAT32, 1, 2, 1).named("norm").groupNorm(1).build();
        var x = Tensor.input(model.inputDescriptor());
        var scale = model.stateInputs().get("norm/scale");
        var bias = model.stateInputs().get("norm/bias");
        var bindings = Map.of(x, HostValue.floats(shape, 9999, 10001),
                scale, HostValue.floats(Shape.of(2), 1, 1), bias, HostValue.floats(Shape.of(2), 0, 0));
        float norm = (float) (1 / Math.sqrt(1 + 1e-5));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            var actual = Execution.on(runtime).compute(model.forward(x), bindings).toFloatArray();
            assertArrayEquals(new float[]{-norm, norm}, actual, 1e-6f, () -> provider + ": " + Arrays.toString(actual));
        }
    }

    @Test void weightedClassificationMasksExactIgnoreIndexBeforeGatherAndWeighting() {
        var scoresShape = Shape.of(3, 2);
        var labelsShape = Shape.of(3);
        var weightsShape = Shape.of(2);
        var scores = Tensor.input(DataType.FLOAT64, scoresShape);
        var labels = Tensor.input(DataType.INT64, labelsShape);
        var weights = Tensor.input(DataType.FLOAT64, weightsShape);
        long ignore = 9_007_199_254_740_993L;
        var mean = ClassificationLossOps.softmaxCrossEntropy(scores, labels, -1, weights, LossReduction.MEAN,
                OptionalLong.of(ignore));
        var nll = ClassificationLossOps.negativeLogLikelihood(mean.logProbabilities(), labels, 1, weights,
                LossReduction.NONE, OptionalLong.of(ignore));
        var pullback = mean.loss().backward();
        var logits = HostValue.doubles(scoresShape, 0, Math.log(3), Double.NaN, 0, 0, Math.log(3));
        var classWeights = HostValue.doubles(weightsShape, 2, 4);
        double first = 2 * Math.log(4);
        double third = 4 * Math.log(4.0 / 3);
        double expected = (first + third) / 6;
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            var execution = Execution.on(runtime);
            var bindings = Map.of(scores, logits, labels, HostValue.longs(labelsShape, 0, ignore, 1), weights, classWeights);
            var result = execution.compute(List.of(mean.loss(), nll, pullback.get(scores), pullback.get(weights)), bindings);
            assertArrayEquals(new double[]{expected}, result.get(0).toDoubleArray(), 1e-12, provider);
            assertArrayEquals(new double[]{first, 0, third}, result.get(1).toDoubleArray(), 1e-12, provider);
            assertArrayEquals(new double[]{-.25, .25, 0, 0, 1.0 / 6, -1.0 / 6}, result.get(2).toDoubleArray(), 1e-12, provider);
            assertArrayEquals(new double[]{(first / 2 - expected) / 6, (third / 4 - expected) / 6},
                    result.get(3).toDoubleArray(), 1e-12, provider);
            var inactive = execution.compute(List.of(mean.loss(), pullback.get(scores)), Map.of(scores, logits, labels,
                    HostValue.longs(labelsShape, ignore, ignore, ignore), weights, classWeights));
            assertTrue(Double.isNaN(inactive.getFirst().toDoubleArray()[0]), provider);
            assertArrayEquals(new double[6], inactive.getLast().toDoubleArray(), 0, provider);
        }
    }

    @Test void ignoredClassificationTargetsDoNotRequireAnyClassLanes() {
        var matrix = Shape.of(2, 0);
        var vector = Shape.of(2);
        var scores = Tensor.input(DataType.FLOAT64, matrix);
        var labels = Tensor.input(DataType.INT64, vector);
        var weights = Tensor.input(DataType.FLOAT64, Shape.of(0));
        var nll = ClassificationLossOps.negativeLogLikelihood(scores, labels, 1, weights, LossReduction.NONE, OptionalLong.of(-100));
        var logits = HostValue.doubles(matrix);
        var empty = HostValue.doubles(Shape.of(0));
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                var session = Execution.on(runtime).function(nll).inputs(scores, labels, weights).compilePolymorphic()) {
            var values = session.run(List.of(logits, HostValue.longs(vector, -100, -100), empty)).getFirst();
            assertArrayEquals(new double[]{0, 0}, values.toDoubleArray(), 0, provider);
            assertThrows(IllegalArgumentException.class,
                    () -> session.run(List.of(logits, HostValue.longs(vector, -100, 0), empty)), provider);
        }
    }

    @Test void nativePipelineAndInputPullbackSurviveArtifactReload() throws Exception {
        var shape = Shape.of(2, 2);
        var channel = Shape.of(2);
        var input = Tensor.input(DataType.FLOAT64, shape);
        var labels = Tensor.input(DataType.INT64, channel);
        var one = Tensor.full(channel, ScalarValue.float64(1));
        var zero = Tensor.full(channel, ScalarValue.float64(0));
        var normalized = PopulationBatchNormOps.inference(input, one, zero, zero, one, Layout.CHANNELS, 0);
        var logits = ActivationOps.swish(normalized, .5f);
        var loss = ClassificationLossOps.softmaxCrossEntropy(logits, labels, 1, null, LossReduction.MEAN,
                OptionalLong.empty()).loss();
        var outputs = List.of(loss, loss.backward().get(input));
        var args = List.of(HostValue.doubles(shape, 0, 2, 0, -2), HostValue.longs(channel, 1, 0));

        double sPlus = 1 / (1 + Math.exp(-1));
        double sMinus = 1 - sPlus;
        double a = 2 * sPlus;
        double b = -2 * sMinus;
        double pFirst = 1 / (1 + Math.exp(-a));
        double pSecond = 1 / (1 + Math.exp(-b));
        double expectedLoss = (Math.log1p(Math.exp(-a)) + Math.log1p(Math.exp(b))) / 2;
        double[] expectedGradient = {(1 - pFirst) / 4, (pFirst - 1) / 2 * (sPlus + sPlus * (1 - sPlus)),
                -pSecond / 4, pSecond / 2 * (sMinus - sMinus * (1 - sMinus))};

        var capture = GraphCapture.capture(CaptureRequest.forward(outputs).withInputs(List.of(input, labels)));
        var schema = new StateSchema(List.of());
        var program = new ModelProgram(new StatefulGraph(capture, schema, List.of(), outputs.size()),
                Optional.empty(), Map.of());
        var original = new ModelArtifact(program, StateSnapshot.of(schema, Map.of()));
        var file = directory.resolve("numerical-laws.synmodel");
        Artifacts.save(file, original);
        var restored = Artifacts.load(file);
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : List.of(original, restored)) {
                    try (var session = Execution.on(runtime).load(model).compileInference()) {
                        var result = session.run(args);
                        assertArrayEquals(new double[]{expectedLoss}, result.getFirst().toDoubleArray(), 1e-12, provider);
                        assertArrayEquals(expectedGradient, result.getLast().toDoubleArray(), 1e-12, provider);
                    }
                }
            }
        }
    }
}
