package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.layers.recurrent.Recurrent;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentInitialState;
import io.github.pho001.synaptik.nn.layers.recurrent.SequenceLengths;
import io.github.pho001.synaptik.nn.layers.transformer.Attention;
import io.github.pho001.synaptik.nn.layers.transformer.TransformerDecoder;
import io.github.pho001.synaptik.nn.layers.transformer.TransformerNormalization;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.AveragePool1dAttrs;
import io.github.pho001.synaptik.tensor.operation.AveragePool2dAttrs;
import io.github.pho001.synaptik.tensor.operation.Conv1dAttrs;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.MaxPool2dAttrs;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.Convolution;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.ConvolutionAxis;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.DescriptorPool;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.MaxUnpool;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.PoolAxis;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.PoolPadding;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.PoolReduction;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.TransposedConvolution;
import io.github.pho001.synaptik.tensor.ops.ConvolutionOps;
import io.github.pho001.synaptik.tensor.ops.ExtraPoolingOps;
import io.github.pho001.synaptik.tensor.ops.PoolingOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.ops.TransposedConvolutionOps;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.lang.foreign.ValueLayout;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class OnnxSpatialParityTest {
    @TempDir Path directory;

    @Test void nativeTransposedConvolutionRoundTripsWithAsymmetricGeometry() throws Exception {
        var shape = Shape.of(1, 1, 2);
        var x = Tensor.input(DataType.FLOAT32, shape);
        var w = Tensor.input(DataType.FLOAT32, shape);
        var operation = new TransposedConvolution(List.of(new TransposedConvolution.Axis(2, 2, 1, 0, 1, -1, 0)),
                PoolPadding.EXPLICIT, 1, false);
        var y = TransposedConvolutionOps.convTranspose(x, w, operation);
        check(List.of(x, w), List.of(y), List.of(new Sample(
                List.of(HostValue.floats(shape, 1, 2), HostValue.floats(shape, 1, 10)),
                List.of(HostValue.floats(Shape.of(1, 1, 5), 0, 12, 0, 20, 0)))));
    }

    @Test void nativeTransposedConvolutionAdjointChangesTheCropWithTheInputExtent() throws Exception {
        var one = new StaticDimension(1);
        var two = new StaticDimension(2);
        var x = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(one, two, new DynamicDimension("width")));
        var w = Tensor.input(DataType.FLOAT32, Shape.of(2, 1, 2));
        var bias = Tensor.input(DataType.FLOAT32, Shape.of(2));
        var geometry = new TransposedConvolution(List.of(new TransposedConvolution.Axis(2, 2, 0, 0, 1, 5, 2)),
                PoolPadding.EXPLICIT, 2, true);
        var output = TransposedConvolutionOps.convTranspose(x, w, bias, geometry);
        var seed = Tensor.input(output.descriptor());
        var gradient = Autograd.vjp(output, seed);
        var weights = HostValue.floats(Shape.of(2, 1, 2), 2, 3, 5, 7);
        var offset = HostValue.floats(Shape.of(2), 3, 11);
        var cotangent = HostValue.floats(Shape.of(1, 2, 5), 1, 2, 3, 4, 5, 6, 7, 8, 9, 10);
        var db = HostValue.floats(Shape.of(2), 15, 40);
        var shortShape = Shape.of(1, 2, 2);
        var longShape = Shape.of(1, 2, 3);
        var emptyShape = Shape.of(1, 2, 0);
        check(List.of(x, w, bias, seed), List.of(gradient.get(x), gradient.get(w), gradient.get(bias)), List.of(
                new Sample(List.of(HostValue.floats(shortShape, 1, 4, 2, 6), weights, offset, cotangent), List.of(
                        HostValue.floats(shortShape, 6, 16, 49, 98), HostValue.floats(Shape.of(2, 1, 2), 8, 18, 42, 68), db)),
                new Sample(List.of(HostValue.floats(longShape, 1, 4, 8, 2, 6, 9), weights, offset, cotangent), List.of(
                        HostValue.floats(longShape, 3, 11, 21, 42, 86, 110), HostValue.floats(Shape.of(2, 1, 2), 28, 53, 108, 150), db)),
                new Sample(List.of(HostValue.floats(emptyShape), weights, offset, cotangent), List.of(
                        HostValue.floats(emptyShape), HostValue.floats(Shape.of(2, 1, 2), 0, 0, 0, 0), db))),
                List.of("x", "w", "bias", "seed"), List.of("dx", "dw", "db"));
        OnnxConformance.checkNativeExport(directory.resolve("spatial.onnx"), "native-transposed-convolution-adjoint");
    }

    @Test void authoredBidirectionalLstmExportsTheSharedLengthAndBothOrderedStates() throws Exception {
        var data = HostValue.floats(Shape.of(3, 1, 1), 1, 2, Float.NaN);
        var shape = Shape.of(1, 1);
        var inputs = List.of(data, HostValue.longs(Shape.of(1), 2), HostValue.floats(shape, .6f),
                HostValue.floats(shape, .8f), HostValue.floats(shape, -.4f), HostValue.floats(shape, .4f));
        var zeros = new InitializationOptions(5, (fanIn, fanOut) -> Initializers.zeros(), Initializers.zeros());
        var model = Recurrent.bidirectionalLstm("stack", data.descriptor(), 1, RecurrentInitialState.INPUT,
                SequenceLengths.SHARED_INPUT, PrecisionPolicy.FLOAT32, zeros);
        float forwardFirst = (float) (.5 * Math.tanh(.4));
        float forwardLast = (float) (.5 * Math.tanh(.2));
        float reverseLast = (float) (.5 * Math.tanh(.1));
        check(ModelPreparation.inference(model, model.initialState()), List.of(new Sample(inputs, List.of(
                HostValue.floats(Shape.of(3, 1, 2), forwardFirst, reverseLast, forwardLast, forwardLast, 0, 0),
                HostValue.floats(shape, forwardLast), HostValue.floats(shape, .2f),
                HostValue.floats(shape, reverseLast), HostValue.floats(shape, .1f)))), 1e-6f);
    }

    @Test void reconnectedAuthoredDecoderExportsIndependentNamedMemoryAndMasks() throws Exception {
        var query = HostValue.floats(Shape.of(1, 2, 2), 0, 0, Float.NaN, Float.NaN);
        var memory = HostValue.floats(Shape.of(1, 3, 2), 2, 4, Float.NaN, Float.NaN, 6, 8);
        var previous = HostValue.floats(memory.descriptor().shape(), -2, -4, Float.NaN, Float.NaN, -6, -8);
        var queryValid = HostValue.copyOf(new TensorDescriptor(DataType.BOOL, Shape.of(1, 2)), new byte[]{1, 0});
        var memoryValid = HostValue.copyOf(new TensorDescriptor(DataType.BOOL, Shape.of(1, 3)), new byte[]{1, 0, 1});
        var decoder = TransformerDecoder.create("decoder", query.descriptor(), memory.descriptor(),
                TransformerDecoder.Options.defaults(1, 3, PrecisionPolicy.FLOAT32, 7).paddingMask(true)
                        .normalization(TransformerNormalization.RMS_NORM));
        var model = Model.builder().inputExact(query.descriptor()).precision(PrecisionPolicy.FLOAT32)
                .input("previous", previous.descriptor()).input("replacement", memory.descriptor())
                .input("queryValid", queryValid.descriptor()).input("memoryValid", memoryValid.descriptor())
                .then("decoder", decoder, "previous", "queryValid", "memoryValid").build();
        var identity = HostValue.floats(Shape.of(2, 2), 1, 0, 0, 1).toByteArray();
        var values = new HashMap<String, byte[]>();
        for (var entry : model.schema().entries()) if (entry.name().endsWith("/weight")) {
            var name = entry.name();
            values.put(name, name.endsWith("/crossAttention/value/weight") || name.endsWith("/crossAttention/output/weight")
                    ? identity : new byte[Math.toIntExact(entry.byteSize())]);
        }
        var original = directory.resolve("decoder.synmodel");
        Artifacts.save(original, ModelPreparation.inference(model, model.initialState(values)));
        var revision = ModelRevision.open(Artifacts.load(original));
        var source = revision.authoredSource().orElseThrow();
        var replacement = source.graph().inputs().get(source.inputs().get(2).graphInputIndex());
        var use = source.structure().children().getFirst();
        var edited = revision.withOperand(use.useId().orElseThrow(), 1, new ModelStructure.Anchor(List.of(), replacement));
        check(edited.build(true).artifact(), List.of(new Sample(List.of(query, previous, memory, queryValid, memoryValid),
                List.of(HostValue.floats(query.descriptor().shape(), 4, 6, 0, 0)))), 1e-6f);
    }

    @Test void reconnectedAuthoredAttentionExportsTheNamedValuePortAndOrderedWeights() throws Exception {
        var query = HostValue.floats(Shape.of(1, 2, 2), 0, 0, Float.NaN, Float.NaN);
        var key = HostValue.floats(Shape.of(1, 3, 2), 1, 3, 5, 9, Float.NaN, Float.NaN);
        var value = HostValue.floats(Shape.of(1, 3, 2), 2, 4, 6, 8, Float.NaN, Float.NaN);
        var expectedWeights = HostValue.floats(Shape.of(1, 1, 2, 3), .5f, .5f, 0, 0, 0, 0);
        var allowed = HostValue.copyOf(new TensorDescriptor(DataType.BOOL, expectedWeights.descriptor().shape()),
                new byte[]{1, 1, 0, 0, 0, 0});
        var model = Attention.cross("cross", query.descriptor(), key.descriptor(), value.descriptor(),
                Attention.Options.defaults(1, PrecisionPolicy.FLOAT32, 13)
                        .bias(false).mask(Attention.Mask.ATTENTION).returnWeights(true));
        var identity = HostValue.floats(Shape.of(2, 2), 1, 0, 0, 1).toByteArray();
        var state = model.initialState(Map.of("cross/query/weight", identity, "cross/key/weight", identity,
                "cross/value/weight", identity, "cross/output/weight", identity));
        var revision = ModelRevision.open(ModelPreparation.inference(model, state));
        var source = revision.authoredSource().orElseThrow();
        var keyPort = source.graph().inputs().get(source.inputs().get(1).graphInputIndex());
        var changed = revision.withOperand(revision.definition().useId().orElseThrow(), 2,
                new ModelStructure.Anchor(List.of(), keyPort)).build(true).artifact();
        check(changed, List.of(new Sample(List.of(query, key, value, allowed),
                List.of(HostValue.floats(query.descriptor().shape(), 3, 6, 0, 0), expectedWeights))));
    }

    @Test void editedAuthoredPositionsExportTheRevisedBaseAndExactMaskPort() throws Exception {
        var shape = Shape.of(1, 1, 2, 4);
        var bt = Shape.of(1, 2);
        var input = HostValue.floats(shape, 1, 2, 3, 4, Float.NaN, Float.NaN, Float.NaN, Float.NaN);
        var positions = HostValue.longs(bt, -1, Long.MIN_VALUE);
        var mask = HostValue.copyOf(new TensorDescriptor(DataType.BOOL, bt), new byte[]{1, 0});
        var original = directory.resolve("rotary.synmodel");
        var model = Model.builder().inputExact(input.descriptor()).precision(PrecisionPolicy.FLOAT32)
                .input("positions", positions.descriptor()).input("mask", mask.descriptor())
                .named("rope").rotaryPositions(100, "positions", "mask").build();
        Artifacts.save(original, ModelPreparation.inference(model, model.initialState()));
        var revision = ModelRevision.open(Artifacts.load(original));
        var edited = revision.withRotaryBase(revision.definition().children().getFirst().useId().orElseThrow(), 4)
                .build(true).artifact();
        double c = Math.cos(-1), s = Math.sin(-1), c1 = Math.cos(-.5), s1 = Math.sin(-.5);
        var expected = HostValue.floats(shape, (float) (c - 2*s), (float) (s + 2*c),
                (float) (3*c1 - 4*s1), (float) (3*s1 + 4*c1), 0, 0, 0, 0);
        check(edited, List.of(new Sample(List.of(input, positions, mask), List.of(expected))), 2e-6f);
    }

    @Test void editedAuthoredBatchNormExportsTheRevisedInferenceStabilizer() throws Exception {
        var input = HostValue.floats(Shape.of(2, 2), 2, -4, 8, -2);
        var model = Model.builder().inputExact(input.descriptor()).named("norm").batchNorm(1, .25, 1).build();
        var original = directory.resolve("original.synmodel");
        Artifacts.save(original, ModelPreparation.inference(model, model.initialState()));
        var revision = ModelRevision.open(Artifacts.load(original));
        var id = revision.definition().children().getFirst().useId().orElseThrow();
        var edited = revision.withBatchNormMomentum(id, .5).withNormalizationEpsilon(id, 3).build(true).artifact();
        check(edited, List.of(new Sample(List.of(input), List.of(HostValue.floats(Shape.of(2, 2), 1, -2, 4, -1)))));
    }

    @Test void editedAuthoredConvolutionExportsGroupedWeightsAndTheRevisedStride() throws Exception {
        var input = HostValue.floats(Shape.of(1, 2, 5), 1, 2, 3, 4, 5, 10, 20, 30, 40, 50);
        var weights = HostValue.floats(Shape.of(2, 1, 2), 1, 2, -1, 3);
        var model = Model.builder().inputExact(input.descriptor()).named("filter")
                .conv1d(2, 2, new Conv1dAttrs(1, 0, 1, 2), false).build();
        var original = directory.resolve("original.synmodel");
        Artifacts.save(original, ModelPreparation.inference(model, model.initialState(Map.of("filter/weight", weights.toByteArray()))));
        var revision = ModelRevision.open(Artifacts.load(original));
        var id = revision.definition().children().getFirst().useId().orElseThrow();
        var edited = revision.withConvolutionStride(id, 2).build(true).artifact();
        check(edited, List.of(new Sample(List.of(input), List.of(HostValue.floats(Shape.of(1, 2, 2), 5, 11, 50, 90)))));
    }

    @Test void editedAuthoredWindowExportsTheRevisedStrideAndCeilOverhang() throws Exception {
        var input = HostValue.floats(Shape.of(1, 1, 7), 3, 6, 9, 12, 15, 18, 21);
        var model = Model.builder().inputExact(input.descriptor()).named("pool")
                .averagePool1d(new AveragePool1dAttrs(3, 2, 0, 1, true)).build();
        var original = directory.resolve("original.synmodel");
        Artifacts.save(original, ModelPreparation.inference(model, model.initialState()));
        var revision = ModelRevision.open(Artifacts.load(original));
        var window = revision.definition().children().getFirst().useId().orElseThrow();
        var edited = revision.withPoolingStride(window, 3).build(true).artifact();
        check(edited, List.of(new Sample(List.of(input), List.of(HostValue.floats(Shape.of(1, 1, 3), 6, 15, 7)))));
    }

    @Test void globalPoolingRetainsTheExpandedReluAsAnIndependentPoint() throws Exception {
        var sourceShape = Shape.of(2, 1, 2, 2);
        var repeatedShape = Shape.of(2, 3, 2, 2);
        var pooledShape = Shape.of(2, 3, 1, 1);
        var source = Tensor.input(DataType.FLOAT32, sourceShape);
        var weight = Tensor.input(DataType.FLOAT32, pooledShape);
        var activated = source.expand(repeatedShape).relu();
        var average = PoolingOps.global(activated, true);
        var maximum = PoolingOps.global(activated, false);
        var dx = Autograd.grad(average.mul(weight).sum(), source);
        var da = Autograd.vjp(average, weight, java.util.Set.of(activated)).get(activated);
        check(List.of(source, weight), List.of(average, maximum, dx, da), List.of(new Sample(List.of(
                HostValue.floats(sourceShape, -3, 1, 2, -4, 7, -1, 0, 3),
                HostValue.floats(pooledShape, 1, 2, 3, 4, 5, 6)), List.of(
                HostValue.floats(pooledShape, .75f, .75f, .75f, 2.5f, 2.5f, 2.5f),
                HostValue.floats(pooledShape, 2, 2, 2, 7, 7, 7),
                HostValue.floats(sourceShape, 0, 1.5f, 1.5f, 0, 3.75f, 0, 0, 3.75f),
                HostValue.floats(repeatedShape, .25f, .25f, .25f, .25f, .5f, .5f, .5f, .5f, .75f, .75f, .75f, .75f,
                        1, 1, 1, 1, 1.25f, 1.25f, 1.25f, 1.25f, 1.5f, 1.5f, 1.5f, 1.5f)))),
                List.of("source", "weight"), List.of("average", "maximum", "dx", "da"));
        OnnxConformance.checkNativeExport(directory.resolve("spatial.onnx"), "native-global-pool-repeated-adjoints");
    }

    @Test void nativeDescriptorConvolutionAdjointUsesTheActualSameLowerPadding() throws Exception {
        var one = new StaticDimension(1);
        var x = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(one, one, new DynamicDimension("width")));
        var w = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(one, one, new DynamicDimension("kernel")));
        var b = Tensor.input(DataType.FLOAT32, Shape.of(1));
        var geometry = new Convolution(List.of(new ConvolutionAxis(2, 1, 0, 0, 2)), PoolPadding.SAME_LOWER, 1, true);
        var y = ConvolutionOps.convolve(x, w, b, geometry);
        var seed = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(one, one, new DynamicDimension("positions")));
        var unit = Tensor.scalar(ScalarValue.int64(1));
        var count = new TensorProducer(ElementwiseOperation.NumericBinary.TRUNCATE_DIVIDE, List.of(
                RuntimeShapeOps.extent(x, 2).add(unit), Tensor.scalar(ScalarValue.int64(2)))).output(0);
        var sizes = RuntimeShapeOps.requireMatchingExtents(RuntimeShapeOps.shape(seed), Tensor.stack(0, unit, unit, count));
        var checked = RuntimeShapeOps.reshape(seed, sizes, true, y.descriptor().shape());
        var derivative = Autograd.vjp(y, checked);
        var filters = Shape.of(1, 1, 2);
        var shortShape = Shape.of(1, 1, 3);
        var longShape = Shape.of(1, 1, 4);
        var weight = HostValue.floats(filters, 2, 3);
        var bias = HostValue.floats(Shape.of(1), 9);
        var supplied = HostValue.floats(filters, 2, 5);
        var db = HostValue.floats(Shape.of(1), 7);
        check(List.of(x, w, b, seed), List.of(derivative.get(x), derivative.get(w), derivative.get(b)), List.of(
                new Sample(List.of(HostValue.floats(shortShape, 1, 2, 3), weight, bias, supplied), List.of(
                        HostValue.floats(shortShape, 6, 10, 15), HostValue.floats(filters, 10, 17), db)),
                new Sample(List.of(HostValue.floats(longShape, 1, 2, 3, 4), weight, bias, supplied), List.of(
                        HostValue.floats(longShape, 4, 6, 10, 15), HostValue.floats(filters, 17, 24), db))),
                List.of("x", "w", "bias", "seed"), List.of("dx", "dw", "db"));
        var wire = directory.resolve("spatial.onnx");
        var imported = Onnx.read(wire);
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                var session = Execution.on(runtime).load(imported).compileInference()) {
            assertThrows(IllegalArgumentException.class, () -> session.run(List.of(
                    HostValue.floats(shortShape, 1, 2, 3), HostValue.floats(Shape.of(1, 1, 3), 2, 3, 4), bias, supplied)), provider);
            assertThrows(IllegalArgumentException.class, () -> session.run(List.of(
                    HostValue.floats(shortShape, 1, 2, 3), weight, bias, HostValue.floats(Shape.of(1, 1, 1), 2))), provider);
        }
        OnnxConformance.checkNativeExport(wire, "native-descriptor-convolution-adjoint");
    }

    @Test void nativeIndexedPoolAdjointUsesTheSavedTieAndColumnMajorOffsets() throws Exception {
        var shape = Shape.of(1, 2, 2, 3);
        var data = Tensor.input(DataType.FLOAT32, shape);
        var seed = Tensor.input(data.descriptor());
        var geometry = new DescriptorPool(List.of(new PoolAxis(1, 1, 1, 0, 0), new PoolAxis(2, 1, 2, 1, 1)),
                PoolPadding.EXPLICIT, false, PoolReduction.MAX);
        var indexed = PoolingOps.maxPoolWithIndices(data, geometry, true);
        var plain = PoolingOps.pool(data, geometry);
        var dx = Autograd.vjp(indexed.values(), seed).get(data);
        var plainDx = Autograd.vjp(plain, seed).get(data);
        var input = HostValue.floats(shape, 4, -3, 4, 5, -0.0f, 5, 8, 2, 8, 3, 1, 3);
        var upstream = HostValue.floats(shape, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12);
        var gradient = HostValue.floats(shape, 2, 4, 0, 5, 10, 0, 8, 16, 0, 11, 22, 0);
        check(List.of(data, seed), List.of(indexed.values(), indexed.indices(), dx, plainDx), List.of(new Sample(
                List.of(input, upstream), List.of(HostValue.floats(shape, -3, 4, -3, -0.0f, 5, -0.0f, 2, 8, 2, 1, 3, 1),
                HostValue.longs(shape, 2, 0, 2, 3, 1, 3, 8, 6, 8, 9, 7, 9), gradient, gradient))),
                List.of("data", "seed"), List.of("values", "indices", "dx", "plain_dx"));
        OnnxConformance.checkNativeExport(directory.resolve("spatial.onnx"), "native-indexed-pool-adjoints");
    }

    @Test void descriptorPoolAdjointsExcludeImplicitCeilPaddingFromTheDivisor() throws Exception {
        var shape = Shape.of(1, 1, 5);
        var pooled = Shape.of(1, 1, 3);
        var x = Tensor.input(DataType.FLOAT32, shape);
        var seed = Tensor.input(DataType.FLOAT32, pooled);
        var axes = List.of(new PoolAxis(3, 2, 1, 1, 0));
        var derivatives = List.of(PoolReduction.AVERAGE_INCLUDE_PADDING, PoolReduction.AVERAGE_EXCLUDE_PADDING, PoolReduction.L1)
                .stream().map(reduction -> PoolingOps.pool(x, new DescriptorPool(axes, PoolPadding.EXPLICIT, true, reduction)))
                .map(output -> Autograd.vjp(output, seed).get(x)).toList();
        check(List.of(x, seed), derivatives, List.of(new Sample(
                List.of(HostValue.floats(shape, -1, 2, -3, 4, -5), HostValue.floats(pooled, 6, 9, 4)),
                List.of(HostValue.floats(shape, 2, 5, 3, 5, 2), HostValue.floats(shape, 3, 6, 3, 5, 2),
                        HostValue.floats(shape, -6, 15, -9, 13, -4)))),
                List.of("x", "seed"), List.of("included", "excluded", "l1"));
        OnnxConformance.checkNativeExport(directory.resolve("spatial.onnx"), "native-descriptor-pooling-adjoints");
    }

    @Test void nativeUnpoolAdjointKeepsOnlyFinalWritersAndRemapsExplicitShapes() throws Exception {
        var pooled = Shape.of(1, 2, 2);
        var x = Tensor.input(DataType.FLOAT32, pooled);
        var indices = Tensor.input(DataType.INT64, pooled);
        var cropped = Tensor.input(DataType.FLOAT32, Shape.of(1, 2, 3));
        var extended = Tensor.input(DataType.FLOAT32, Shape.of(1, 2, 5));
        var inferred = Tensor.input(DataType.FLOAT32, Shape.of(1, 2, 4));
        var axes = List.of(new PoolAxis(2, 2, 1, 0, 0));
        var explicit = new MaxUnpool(axes, true);
        var implicit = new MaxUnpool(axes, false);
        var dxCrop = Autograd.vjp(ExtraPoolingOps.maxUnpool(x, indices, cropped, explicit), cropped).get(x);
        var dxExtend = Autograd.vjp(ExtraPoolingOps.maxUnpool(x, indices, extended, explicit), extended).get(x);
        var dxInfer = Autograd.vjp(ExtraPoolingOps.maxUnpool(x, indices, null, implicit), inferred).get(x);
        var valid = List.of(HostValue.floats(pooled, 4, 5, 6, 7), HostValue.longs(pooled, 0, 0, 5, 7),
                HostValue.floats(cropped.descriptor().shape(), 2, 20, 21, 10, 3, 30),
                HostValue.floats(extended.descriptor().shape(), 4, 90, 91, 92, 93, 80, 5, 81, 6, 82),
                HostValue.floats(inferred.descriptor().shape(), 7, 40, 41, 42, 9, 8, 90, 10));
        check(List.of(x, indices, cropped, extended, inferred), List.of(dxCrop, dxExtend, dxInfer),
                List.of(new Sample(valid, List.of(HostValue.floats(pooled, 0, 2, 3, 0),
                        HostValue.floats(pooled, 0, 4, 5, 6), HostValue.floats(pooled, 0, 7, 8, 10)))),
                List.of("x", "indices", "crop", "extend", "infer"), List.of("dx_crop", "dx_extend", "dx_infer"));
        var wire = directory.resolve("spatial.onnx");
        OnnxConformance.checkNativeExport(wire, "native-max-unpool-adjoint");
        var invalid = new java.util.ArrayList<>(valid);
        invalid.set(1, HostValue.longs(pooled, 0, 0, 5, 8));
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                var session = Execution.on(runtime).load(Onnx.read(wire)).compileInference()) {
            assertThrows(IllegalArgumentException.class, () -> session.run(invalid), provider);
        }
    }

    @Test void runtimeRankedSliceComposesWithSpatialVjpAndJacobian() throws Exception {
        var dataShape = Shape.of(1, 1, 4);
        var x = Tensor.input(DataType.FLOAT32, dataShape);
        var end = Tensor.input(DataType.INT64, Shape.of(1));
        var sliceShape = Shape.ofDimensions(new StaticDimension(1), new StaticDimension(1), new DynamicDimension("cropped"));
        var crop = RuntimeShapeOps.slice(x, Tensor.full(Shape.of(1), ScalarValue.int64(0)), end,
                Tensor.full(Shape.of(1), ScalarValue.int64(2)), null, sliceShape);
        var pool = PoolingOps.pool(crop, new DescriptorPool(List.of(new PoolAxis(2, 1, 1, 0, 0)),
                PoolPadding.VALID, false, PoolReduction.AVERAGE_EXCLUDE_PADDING));
        var gradient = Autograd.grad(pool.sum(), x);
        var jacobian = Autograd.jacobian(pool, List.of(x), java.util.Set.of()).getFirst();
        var contents = HostValue.floats(dataShape, 1, 3, 2, 5);
        check(List.of(x, end), List.of(gradient, jacobian), List.of(
                new Sample(List.of(contents, HostValue.longs(Shape.of(1), 3)),
                        List.of(HostValue.floats(dataShape, .5f, 1, .5f, 0),
                                HostValue.floats(Shape.of(1, 1, 2, 1, 1, 4), .5f, .5f, 0, 0, 0, .5f, .5f, 0))),
                new Sample(List.of(contents, HostValue.longs(Shape.of(1), 4)),
                        List.of(HostValue.floats(dataShape, .5f, 1, 1, .5f),
                                HostValue.floats(Shape.of(1, 1, 3, 1, 1, 4), .5f, .5f, 0, 0, 0, .5f, .5f, 0, 0, 0, .5f, .5f))),
                new Sample(List.of(contents, HostValue.longs(Shape.of(1), 1)),
                        List.of(HostValue.floats(dataShape, 0, 0, 0, 0),
                                HostValue.floats(Shape.of(1, 1, 0, 1, 1, 4))))),
                List.of("x", "end"), List.of("dx", "jacobian"));
    }

    @Test void nativeConvolutionPullbacksComposeWithRuntimeTileAndDistinctJacobianRows() throws Exception {
        var shape = Shape.of(1, 1, 2);
        var data = Tensor.input(DataType.FLOAT32, shape);
        var weight = Tensor.input(DataType.FLOAT32, shape);
        var repeats = Tensor.input(DataType.INT64, Shape.of(3));
        var tiled = RuntimeShapeOps.tile(data, repeats);
        var operation = new Convolution(List.of(new ConvolutionAxis(1, 1, 0, 0, 2)), PoolPadding.VALID, 1, false);
        var y = ConvolutionOps.convolve(tiled, weight, null, operation);
        var gradients = y.sum().backward();
        var jacobian = Autograd.jacobian(y, List.of(data, weight), java.util.Set.of());
        var x = HostValue.floats(shape, 1, 4);
        var w = HostValue.floats(shape, 2, -1);
        check(List.of(data, weight, repeats), List.of(gradients.get(data), gradients.get(weight), jacobian.getFirst(), jacobian.getLast()),
                List.of(new Sample(List.of(x, w, HostValue.longs(Shape.of(3), 1, 1, 2)), List.of(
                                HostValue.floats(shape, 3, 0), HostValue.floats(shape, 6, 9),
                                HostValue.floats(Shape.of(1, 1, 3, 1, 1, 2), 2, -1, -1, 2, 2, -1),
                                HostValue.floats(Shape.of(1, 1, 3, 1, 1, 2), 1, 4, 4, 1, 1, 4))),
                        new Sample(List.of(x, w, HostValue.longs(Shape.of(3), 1, 1, 1)), List.of(
                                HostValue.floats(shape, 2, -1), HostValue.floats(shape, 1, 4),
                                HostValue.floats(Shape.of(1, 1, 1, 1, 1, 2), 2, -1),
                                HostValue.floats(Shape.of(1, 1, 1, 1, 1, 2), 1, 4))),
                        new Sample(List.of(x, w, HostValue.longs(Shape.of(3), 1, 1, 0)), List.of(
                                HostValue.floats(shape, 0, 0), HostValue.floats(shape, 0, 0),
                                HostValue.floats(Shape.of(1, 1, 0, 1, 1, 2)),
                                HostValue.floats(Shape.of(1, 1, 0, 1, 1, 2))))),
                List.of("data", "weight", "repeats"), List.of("dx", "dw", "jx", "jw"));
    }

    @Test void symbolicNativeCeilPoolPreservesFullDivisorAndNegativeMaxima() throws Exception {
        var one = new StaticDimension(1);
        var x = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(one, one, one, new DynamicDimension("width")));
        var average = x.averagePool2d(new AveragePool2dAttrs(1, 3, 1, 2, 0, 0, 1, 1, true));
        var maximum = x.maxPool2d(new MaxPool2dAttrs(1, 3, 1, 2, 0, 0, 1, 1, true));
        var output = Shape.of(1, 1, 1, 2);
        check(List.of(x), List.of(average, maximum), List.of(
                new Sample(List.of(HostValue.floats(Shape.of(1, 1, 1, 4), -3, -6, -9, -3)),
                        List.of(HostValue.floats(output, -6, -4), HostValue.floats(output, -3, -3))),
                new Sample(List.of(HostValue.floats(Shape.of(1, 1, 1, 5), -3, -6, -9, -3, -6)),
                        List.of(HostValue.floats(output, -6, -6), HostValue.floats(output, -3, -3))),
                new Sample(List.of(HostValue.floats(Shape.of(1, 1, 1, 3), -3, -6, -9)),
                        List.of(HostValue.floats(Shape.of(1, 1, 1, 1), -6),
                                HostValue.floats(Shape.of(1, 1, 1, 1), -3))),
                new Sample(List.of(HostValue.floats(Shape.of(1, 1, 1, 4), -0.0f, -0.0f, -0.0f, -0.0f)),
                        List.of(HostValue.floats(output, -0.0f, 0.0f), HostValue.floats(output, -0.0f, -0.0f)))),
                List.of("x"), List.of("average", "maximum"));
        OnnxConformance.checkNativeExport(directory.resolve("spatial.onnx"), "native-legacy-ceil-pool");
    }

    @Test void symbolicDescriptorCeilPoolTrimsOnlyRightPaddingWindowsAndKeepsMatchingIndices() throws Exception {
        var one = new StaticDimension(1);
        var x = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(one, one, new DynamicDimension("width")));
        var window = List.of(new PoolAxis(2, 3, 2, 1, 1));
        var maximum = PoolingOps.maxPoolWithIndices(x, new DescriptorPool(window, PoolPadding.EXPLICIT, true, PoolReduction.MAX), false);
        var average = PoolingOps.pool(x, new DescriptorPool(window, PoolPadding.EXPLICIT, true, PoolReduction.AVERAGE_INCLUDE_PADDING));
        var two = Shape.of(1, 1, 2);
        var three = Shape.of(1, 1, 3);
        check(List.of(x), List.of(maximum.values(), maximum.indices(), average), List.of(
                new Sample(List.of(HostValue.floats(three, -5, -2, -4)),
                        List.of(HostValue.floats(two, -2, -4), HostValue.longs(two, 1, 2), HostValue.floats(two, -1, -4))),
                new Sample(List.of(HostValue.floats(Shape.of(1, 1, 5), -5, -2, -4, -6, -1)),
                        List.of(HostValue.floats(two, -2, -1), HostValue.longs(two, 1, 4), HostValue.floats(two, -1, -2.5f))),
                new Sample(List.of(HostValue.floats(Shape.of(1, 1, 6), -5, -2, -4, -6, -1, -7)),
                        List.of(HostValue.floats(three, -2, -1, -7), HostValue.longs(three, 1, 4, 5),
                                HostValue.floats(three, -1, -2.5f, -7)))),
                List.of("x"), List.of("maximum", "indices", "average"));
        OnnxConformance.checkNativeExport(directory.resolve("spatial.onnx"), "native-symbolic-ceil-pool");
    }

    private record Sample(List<HostValue> input, List<HostValue> expected) {}

    private void check(List<Tensor> inputs, List<Tensor> outputs, List<Sample> samples) throws Exception {
        check(inputs, outputs, samples, List.of(), List.of());
    }

    private void check(List<Tensor> inputs, List<Tensor> outputs, List<Sample> samples,
                       List<String> inputNames, List<String> outputNames) throws Exception {
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs), schema, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of());
        if (!inputNames.isEmpty()) program = program.withPortNames(inputNames, outputNames);
        check(new ModelArtifact(program, StateSnapshot.of(schema, Map.of())), samples);
    }

    private void check(ModelArtifact artifact, List<Sample> samples) throws Exception {
        check(artifact, samples, 0);
    }

    private void check(ModelArtifact artifact, List<Sample> samples, float tolerance) throws Exception {
        var saved = directory.resolve("spatial.synmodel");
        Artifacts.save(saved, artifact);
        var nativeModel = Artifacts.load(saved);
        var onnx = directory.resolve("spatial.onnx");
        Onnx.write(onnx, nativeModel);
        var imported = Onnx.read(onnx);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : List.of(nativeModel, imported)) {
                    try (var session = Execution.on(runtime).load(model).compileInference()) {
                        for (var sample : samples) {
                            var actual = session.run(sample.input());
                            assertEquals(sample.expected().size(), actual.size(), provider);
                            for (int i = 0; i < actual.size(); i++) {
                                var expected = sample.expected().get(i);
                                var observed = actual.get(i);
                                String where = provider + (model == nativeModel ? " native " : " ONNX ") + "output " + i;
                                assertEquals(expected.descriptor(), observed.descriptor(), where);
                                if (tolerance > 0 && expected.descriptor().dataType() == DataType.FLOAT32) {
                                    assertArrayEquals(expected.toFloatArray(), observed.toFloatArray(), tolerance, where);
                                } else {
                                    assertArrayEquals(expected.data().toArray(ValueLayout.JAVA_BYTE),
                                            observed.data().toArray(ValueLayout.JAVA_BYTE), () -> where + " " + expected.descriptor()
                                                    + (expected.descriptor().dataType() == DataType.FLOAT32
                                                    ? ": " + java.util.Arrays.toString(observed.toFloatArray()) : ""));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
