package io.github.pho001.synaptik.nn.model;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.ReductionOperation;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.BiFunction;
import java.util.function.Supplier;
import java.util.function.UnaryOperator;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import static org.junit.jupiter.api.Assertions.*;

class FluentLayerBuilderTest {
    @Test void exactSelectAndGathersRetainTheInputElementType() {
        var shape = Shape.of(2, 3);
        var indices = new TensorDescriptor(DataType.INT64, Shape.of(2, 1));
        var descriptors = new ArrayList<TensorDescriptor>();
        for (var type : DataType.values()) descriptors.add(new TensorDescriptor(type, shape));
        descriptors.add(new TensorDescriptor(NarrowInteger.INT4, shape));
        descriptors.add(new TensorDescriptor(EncodedDataType.FLOAT4E2M1, shape));
        for (var descriptor : descriptors) {
            Supplier<ModelBuilder> exact = () -> Model.builder().inputExact(descriptor).precision(PrecisionPolicy.FLOAT64);
            assertEquals(descriptor.withShape(Shape.of(2)), exact.get().select(-1, -1).build().outputDescriptor());
            assertEquals(descriptor.withShape(Shape.of(2, 2, 1)),
                    exact.get().input("ids", indices).gather("ids", -1).build().outputDescriptor());
            assertEquals(descriptor.withShape(Shape.of(2, 1)),
                    exact.get().input("ids", indices).gatherElements("ids", -1).build().outputDescriptor());
            assertEquals(descriptor.withShape(Shape.of(2)),
                    exact.get().input("ids", indices).gatherNd("ids", 1).build().outputDescriptor());
        }
    }

    @Test void exactConstantFillsPreserveLogicalFormatsAndShape() {
        var descriptors = List.of(new TensorDescriptor(NarrowInteger.INT4, Shape.ofDimensions(new DynamicDimension("B"))),
                new TensorDescriptor(EncodedDataType.FLOAT4E2M1, Shape.scalar()),
                new TensorDescriptor(DataType.BOOL, Shape.of(2, 0)));
        for (var descriptor : descriptors) {
            var input = Tensor.input(descriptor);
            var zeros = Model.builder().inputExact(descriptor).precision(PrecisionPolicy.FLOAT64).zerosLike().build();
            var ones = Model.builder().inputExact(descriptor).precision(PrecisionPolicy.FLOAT64).onesLike().build();
            assertEquals(descriptor, zeros.forward(input).descriptor());
            assertEquals(descriptor, ones.forward(input).descriptor());
        }
    }

    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void exactInputIdentityReturnsTheSameTensorForEveryDtype(PrecisionPolicy policy) {
        var shapes = List.of(Shape.scalar(), Shape.of(2, 3), Shape.of(2, 0), Shape.ofDimensions(new DynamicDimension("batch")));
        for (var type : DataType.values()) {
            for (var shape : shapes) {
                var input = Tensor.input(type, shape);
                var model = Model.builder().inputExact(input.descriptor()).precision(policy).named("skip").identity().build();
                assertSame(input, model.forward(input));
            }
        }
    }

    @Test void integerDropoutIsInferenceOnlyWhileFloatingDropoutRemainsAuthored() {
        var integer = Tensor.input(DataType.INT64, Shape.of(4));
        var inferenceOnly = Model.builder().inputExact(integer.descriptor()).named("mask").dropout(.1).build();
        var inference = inferenceOnly.forward(integer, ForwardMode.INFERENCE);
        assertSame(integer, inference.output());
        assertTrue(inference.updates().isEmpty());
        assertTrue(inferenceOnly.source().isEmpty());
        var error = assertThrows(IllegalArgumentException.class,
                () -> inferenceOnly.forward(integer, ForwardMode.TRAINING));
        assertEquals("dropout input data type must be floating: " + DataType.INT64, error.getMessage());

        var floating = Tensor.input(DataType.FLOAT32, Shape.of(4));
        var authored = Model.builder().inputExact(floating.descriptor()).named("mask").dropout(.1).build();
        assertTrue(authored.source().orElseThrow().modeInputIndex().isPresent());
        var disabled = authored.forward(floating, ForwardMode.INFERENCE);
        assertSame(floating, disabled.output());
        assertTrue(disabled.updates().isEmpty());
        var training = authored.forward(floating, ForwardMode.TRAINING);
        assertEquals(floating.descriptor(), training.output().descriptor());
        assertEquals(new StructuredOperation.Dropout(.1), training.output().provenance().orElseThrow().producer().operation());
        assertEquals(Set.of("mask/rng"), training.updates().keySet());
    }

    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void exactInputReluReceivesTheOriginalTensorUnderEveryPolicy(PrecisionPolicy policy) {
        for (var type : DataType.values()) {
            if (type == DataType.BOOL) continue;
            for (var shape : List.of(Shape.of(2, 3), Shape.scalar(), Shape.of(2, 0))) {
                var x = Tensor.input(type, shape);
                var model = Model.builder().inputExact(x.descriptor()).precision(policy).named("gate").relu().build();
                var expected = x.relu().provenance().orElseThrow().producer().operation();
                var producer = model.forward(x).provenance().orElseThrow().producer();
                assertEquals(expected, producer.operation());
                assertSame(x, producer.inputs().getFirst());
                assertEquals(x.descriptor(), model.outputDescriptor());
                assertEquals(policy, model.precision());
            }
        }
    }

    @Test void exactInputKeepsOperationAutocastAndOrdinaryInputKeepsPolicyPreparation() {
        var narrow = new TensorDescriptor(DataType.BFLOAT16, Shape.of(2, 3));
        var softmax = Model.builder().precision(PrecisionPolicy.MIXED_BFLOAT16).inputExact(narrow).softmax(-1).build();
        assertEquals(DataType.FLOAT32, softmax.outputDescriptor().dataType());

        var x = Tensor.input(DataType.FLOAT32, Shape.of(3));
        var prepared = Model.builder().input(x.descriptor()).precision(PrecisionPolicy.FLOAT16).relu().build();
        assertEquals(DataType.FLOAT16, prepared.forward(x).descriptor().dataType());
        var wide = new TensorDescriptor(DataType.FLOAT64, Shape.of(3));
        assertThrows(IllegalArgumentException.class, () -> Model.builder().input(wide).precision(PrecisionPolicy.FLOAT32).relu().build());
    }

    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void exactInputActivationsPreserveFloatingTypesUnderEveryPolicy(PrecisionPolicy policy) {
        record Activation(UnaryOperator<ModelBuilder> step, UnaryOperator<Tensor> operation) {}
        var activations = List.of(new Activation(ModelBuilder::tanh, Tensor::tanh),
                new Activation(ModelBuilder::sigmoid, Tensor::sigmoid), new Activation(ModelBuilder::gelu, Tensor::gelu),
                new Activation(ModelBuilder::geluTanhApproximation, Tensor::geluTanhApproximation),
                new Activation(ModelBuilder::silu, Tensor::silu));
        for (var type : DataType.values()) {
            if (!type.isFloating()) continue;
            var x = Tensor.input(type, Shape.of(2, 3));
            for (var activation : activations) {
                var builder = Model.builder().inputExact(x.descriptor()).precision(policy).named("gate");
                var model = activation.step().apply(builder).build();
                var producer = model.forward(x).provenance().orElseThrow().producer();
                var expected = activation.operation().apply(x).provenance().orElseThrow().producer();
                assertEquals(expected.operation(), producer.operation());
                assertSame(x, producer.inputs().getFirst());
                assertEquals(x.descriptor(), model.outputDescriptor());
            }
        }
    }

    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void exactInputLeakyReluEluAndSoftplusKeepTheFloatingInputType(PrecisionPolicy policy) {
        for (var type : DataType.values()) {
            if (!type.isFloating()) continue;
            var x = Tensor.input(type, Shape.of(2, 3));
            var leaky = Model.builder().inputExact(x.descriptor()).precision(policy).leakyRelu(-0.125).build();
            var elu = Model.builder().inputExact(x.descriptor()).precision(policy).elu(1.25).build();
            var softplus = Model.builder().inputExact(x.descriptor()).precision(policy).softplus().build();
            for (var model : List.of(leaky, elu, softplus)) {
                assertEquals(x.descriptor(), model.outputDescriptor());
                assertEquals(x.descriptor(), model.forward(x).descriptor());
            }
        }
    }

    @Test void rejectsSoftplusOnAnExactIntegerInput() {
        var input = new TensorDescriptor(DataType.INT64, Shape.of(2, 3));
        var error = assertThrows(IllegalArgumentException.class,
                () -> Model.builder().inputExact(input).precision(PrecisionPolicy.FLOAT64).softplus().build());
        assertTrue(error.getMessage().contains("requires a floating input"));
    }

    @Test void exactInputUsesTheDescriptorBeforeCheckingTheOperation() {
        var descriptor = new TensorDescriptor(DataType.BOOL, Shape.scalar());
        var builder = Model.builder().inputExact(descriptor);
        assertThrows(IllegalStateException.class, () -> builder.inputExact(descriptor));
        assertThrows(IllegalStateException.class, () -> builder.input(descriptor));
        assertEquals(descriptor, builder.identity().build().outputDescriptor());
        assertThrows(IllegalArgumentException.class, () -> Model.builder().inputExact(descriptor).relu().build());
        for (var type : List.of(DataType.FLOAT8_E4M3, DataType.FLOAT8_E5M2)) {
            var input = new TensorDescriptor(type, Shape.of(1));
            var model = Model.builder().inputExact(input).relu().build();
            assertEquals(PrecisionPolicy.FLOAT32, model.precision());
            assertEquals(input, model.outputDescriptor());
        }
    }

    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void exactCastPreservesShapeAndConvertsTheOriginalInputToTheRequestedDtype(PrecisionPolicy policy) {
        var shape = Shape.ofDimensions(new DynamicDimension("batch"), new StaticDimension(3));
        for (var source : DataType.values()) {
            var input = Tensor.input(source, shape);
            for (var target : DataType.values()) {
                var model = Model.builder().inputExact(input.descriptor()).precision(policy).cast(target).build();
                var expected = new TensorDescriptor(target, shape);
                assertEquals(expected, model.outputDescriptor());
                var output = model.forward(input);
                assertEquals(expected, output.descriptor());
                assertSame(input, output.provenance().orElseThrow().producer().inputs().getFirst());
            }
        }
    }

    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void exactPadCopiesBothWidthsAtDeclarationAndPreservesTypedFill(PrecisionPolicy policy) {
        var fills = List.of(ScalarValue.bool(true), ScalarValue.int32(-7), ScalarValue.int64(9_007_199_254_740_993L),
                ScalarValue.float8E4m3(-.5f), ScalarValue.float8E5m2Bits((byte) 0x80), ScalarValue.bfloat16(-.75f),
                ScalarValue.float16(1.5f), ScalarValue.float32(-2.25f), ScalarValue.float64(1.0000000001));
        for (var fill : fills) {
            var input = Tensor.input(fill.dataType(), Shape.of(2, 3));
            long[] before = {1, 0};
            long[] after = {0, 3};
            var builder = Model.builder().inputExact(input.descriptor()).precision(policy).named("border")
                    .pad(before, after, fill);
            before[0] = 4;
            after[1] = 1;
            var model = builder.build();

            var expected = new TensorDescriptor(fill.dataType(), Shape.of(3, 6));
            assertEquals(expected, model.outputDescriptor());
            var output = model.forward(input);
            assertEquals(expected, output.descriptor());
            assertEquals(new IndexOperation.Pad(List.of(1L, 0L), List.of(0L, 3L), fill),
                    output.provenance().orElseThrow().producer().operation());
        }
    }

    @Test void reshapeAndTileSnapshotTheirDimensionsAtDeclaration() {
        var input = Tensor.input(DataType.FLOAT32, Shape.of(2, 3));
        long[] dimensions = {3, 2};
        long[] repeats = {2, 3};
        var builder = Model.builder().input(input.descriptor()).reshape(dimensions).tile(repeats);
        dimensions[0] = 1;
        repeats[1] = 4;

        assertEquals(new TensorDescriptor(DataType.FLOAT32, Shape.of(6, 6)), builder.build().forward(input).descriptor());
    }

    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void exactTileCopiesRepeatsAtDeclarationAndPreservesDtype(PrecisionPolicy policy) {
        for (var type : DataType.values()) {
            var input = Tensor.input(type, Shape.of(2, 3));
            long[] repeats = {2, 3};
            var builder = Model.builder().inputExact(input.descriptor()).precision(policy).named("copies").tile(repeats);
            repeats[0] = 0;
            var model = builder.build();

            var expected = new TensorDescriptor(type, Shape.of(4, 9));
            assertEquals(expected, model.outputDescriptor());
            assertEquals(expected, model.forward(input).descriptor());
            assertEquals("[2, 3]", model.structure().children().getFirst().attributes().get("repeats"));
            var empty = Model.builder().inputExact(input.descriptor()).precision(policy).tile(repeats).build();
            assertEquals(new TensorDescriptor(type, Shape.of(0, 9)), empty.outputDescriptor());
        }
    }

    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void exactSliceAxisPreservesDtypeForNegativeAxisAndStride(PrecisionPolicy policy) {
        for (var type : DataType.values()) {
            var input = Tensor.input(type, Shape.of(2, 5, 3));
            var model = Model.builder().inputExact(input.descriptor()).precision(policy)
                    .named("crop").sliceAxis(-2, 4, 0, -2).build();
            var expected = new TensorDescriptor(type, Shape.of(2, 2, 3));
            assertEquals(expected, model.outputDescriptor());
            var output = model.forward(input);
            assertEquals(expected, output.descriptor());
            var producer = output.provenance().orElseThrow().producer();
            assertSame(input, producer.inputs().getFirst());
            assertEquals(input.sliceAxis(1, 4, 0, -2).provenance().orElseThrow().producer().operation(), producer.operation());
        }
    }

    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void exactReshapeAndExpandPreserveDtypeForScalarAndSymbolicShapes(PrecisionPolicy policy) {
        var batch = new DynamicDimension("B");
        var three = new StaticDimension(3);
        var rows = Shape.ofDimensions(batch, three);
        var regrouped = Shape.ofDimensions(three, batch);
        for (var type : DataType.values()) {
            var vector = Tensor.input(type, Shape.of(1));
            var scalar = Model.builder().inputExact(vector.descriptor()).precision(policy)
                    .reshape(Shape.scalar()).build().forward(vector);
            assertEquals(new TensorDescriptor(type, Shape.scalar()), scalar.descriptor());
            var restored = Model.builder().inputExact(scalar.descriptor()).precision(policy)
                    .reshape(Shape.of(1)).build().forward(scalar);
            assertEquals(vector.descriptor(), restored.descriptor());

            var scalarExpansion = Model.builder().inputExact(scalar.descriptor()).precision(policy)
                    .expand(Shape.scalar()).build().forward(scalar);
            assertEquals(scalar.descriptor(), scalarExpansion.descriptor());
            var expanded = Model.builder().inputExact(scalar.descriptor()).precision(policy)
                    .expand(rows).build().forward(scalar);
            assertEquals(new TensorDescriptor(type, rows), expanded.descriptor());
            var reshaped = Model.builder().inputExact(expanded.descriptor()).precision(policy)
                    .reshape(regrouped).build().forward(expanded);
            assertEquals(new TensorDescriptor(type, regrouped), reshaped.descriptor());
        }
    }

    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void exactAxisTransformsPreserveScalarDtypes(PrecisionPolicy policy) {
        for (var type : DataType.values()) {
            var scalar = Tensor.input(type, Shape.scalar());
            var vector = Model.builder().inputExact(scalar.descriptor()).precision(policy)
                    .expandDims(-1).build().forward(scalar);
            assertEquals(new TensorDescriptor(type, Shape.of(1)), vector.descriptor());
            var squeezed = Model.builder().inputExact(vector.descriptor()).precision(policy)
                    .squeeze(-1).build().forward(vector);
            assertEquals(scalar.descriptor(), squeezed.descriptor());
            var permuted = Model.builder().inputExact(scalar.descriptor()).precision(policy)
                    .permute().build().forward(scalar);
            assertEquals(scalar.descriptor(), permuted.descriptor());
        }
    }

    @Test void axisTransformsRejectInvalidAxes() {
        var scalar = new TensorDescriptor(DataType.BOOL, Shape.scalar());
        assertThrows(IndexOutOfBoundsException.class, () -> Model.builder().inputExact(scalar).squeeze(0).build());
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1, 3));
        assertThrows(IllegalArgumentException.class, () -> Model.builder().inputExact(input).squeeze(-1).build());
        assertThrows(IndexOutOfBoundsException.class, () -> Model.builder().inputExact(input).expandDims(-5).build());
        assertThrows(IllegalArgumentException.class, () -> Model.builder().inputExact(input).permute(0, 0, 2).build());
        assertThrows(IllegalArgumentException.class, () -> Model.builder().inputExact(input).permute(-1, 0, 2).build());
    }

    @Test void permuteCopiesAxesInCallerOrderAtDeclaration() {
        var input = Tensor.input(DataType.FLOAT32, Shape.of(2, 3, 5));
        int[] axes = {-1, 0, 1};
        var builder = Model.builder().inputExact(input.descriptor()).precision(PrecisionPolicy.FLOAT64)
                .named("reorder").permute(axes);
        axes[0] = 0;
        axes[1] = -1;

        var expected = new TensorDescriptor(DataType.FLOAT32, Shape.of(5, 2, 3));
        var built = builder.build();
        assertEquals(expected, built.forward(input).descriptor());
        assertEquals("[-1, 0, 1]", built.structure().children().getFirst().attributes().get("axes"));
    }

    @Test void reductionsCopyAxesWhenDeclared() {
        var input = Tensor.input(DataType.FLOAT32, Shape.of(2, 3, 4));
        int[] axes = {0, -1};
        var builder = Model.builder().inputExact(input.descriptor()).precision(PrecisionPolicy.FLOAT64).sum(axes, true);
        var variance = Model.builder().inputExact(input.descriptor()).precision(PrecisionPolicy.FLOAT64)
                .named("variance").variance(axes, true);
        axes[0] = 1;

        var expected = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 3, 1));
        assertEquals(expected, builder.build().forward(input).descriptor());
        var output = variance.build().forward(input);
        assertEquals(expected, output.descriptor());
        var operation = output.provenance().orElseThrow().producer().operation();
        var reduction = assertInstanceOf(ReductionOperation.Variance.class, operation);
        assertEquals(List.of(0, 2), reduction.axes());
    }

    @Test void explicitEmptyReductionAxesKeepEveryDimension() {
        var input = Tensor.input(DataType.FLOAT32, Shape.of(2, 3, 4));
        var model = Model.builder().input(input.descriptor()).sum(new int[0], false).build();
        assertEquals(input.descriptor(), model.forward(input).descriptor());
        assertEquals("[]", model.structure().children().getFirst().attributes().get("axes"));
    }

    @Test void exactUnrankedSumAndMeanFollowTheirTensorAutocastRules() {
        var input = Tensor.input(DataType.BFLOAT16, Shape.unranked());
        var sum = Model.builder().inputExact(input.descriptor()).precision(PrecisionPolicy.MIXED_BFLOAT16)
                .sum(1, true).build().forward(input);
        var mean = Model.builder().inputExact(input.descriptor()).precision(PrecisionPolicy.MIXED_BFLOAT16)
                .mean(1, true).build().forward(input);
        assertEquals(input.descriptor(), sum.descriptor());
        assertEquals(new TensorDescriptor(DataType.FLOAT32, Shape.unranked()), mean.descriptor());
    }

    @Test void axisReductionsApplyTheirOwnAutocastRules() {
        assertMixedReduction(b -> b.sum(-1, false), Tensor::sum, DataType.FLOAT32);
        assertMixedReduction(b -> b.mean(-1, false), Tensor::mean, DataType.FLOAT32);
        assertMixedReduction(b -> b.min(-1, false), Tensor::min, DataType.BFLOAT16);
        assertMixedReduction(b -> b.max(-1, false), Tensor::max, DataType.BFLOAT16);
        assertMixedReduction(b -> b.prod(-1, false), Tensor::prod, DataType.BFLOAT16);
        assertMixedReduction(b -> b.logSumExp(-1, false), Tensor::logSumExp, DataType.FLOAT32);
        assertMixedReduction(b -> b.variance(-1, false), Tensor::variance, DataType.FLOAT32);
        assertMixedReduction(b -> b.standardDeviation(-1, false), Tensor::standardDeviation, DataType.FLOAT32);
        assertMixedReduction(b -> b.l1Norm(-1, false), Tensor::l1Norm, DataType.FLOAT32);
        assertMixedReduction(b -> b.l2Norm(-1, false), Tensor::l2Norm, DataType.FLOAT32);
    }

    private static void assertMixedReduction(UnaryOperator<ModelBuilder> append, BiFunction<Tensor, int[], Tensor> reduction,
                                             DataType type) {
        var input = Tensor.input(DataType.BFLOAT16, Shape.of(2, 3, 4));
        var builder = Model.builder().input(input.descriptor()).precision(PrecisionPolicy.MIXED_BFLOAT16);
        var output = append.apply(builder).build().forward(input);
        assertEquals(new TensorDescriptor(type, Shape.of(2, 3)), output.descriptor());
        var expected = reduction.apply(input, new int[] {-1});
        assertEquals(expected.provenance().orElseThrow().producer().operation(),
                output.provenance().orElseThrow().producer().operation());
    }

    @Test void configuredBranchesUseFinalDefaultsAndFreshParameterIdentities() {
        ModelBuilder builder = Model.builder().input(DataType.FLOAT32, 2, 3)
                .fork("features")
                    .branch("left", b -> b.named("projection").linear(2, false))
                    .branch("right", b -> b.named("projection").linear(2, false))
                .concat(-1)
                .precision(PrecisionPolicy.FLOAT64)
                .weights((fanIn, fanOut) -> Initializers.ones());
        Model first = builder.build();
        Model second = builder.build();
        assertEquals(Shape.of(2, 4), first.outputDescriptor().shape());
        assertEquals(DataType.FLOAT64, first.outputDescriptor().dataType());
        assertEquals(2, first.parameters().size());
        for (String name : first.parameters()) {
            assertNotSame(first.stateInputs().get(name), second.stateInputs().get(name));
            var data = ByteBuffer.wrap(first.initialState().data(name).toArray(ValueLayout.JAVA_BYTE))
                    .order(ByteOrder.nativeOrder()).asDoubleBuffer();
            while (data.hasRemaining()) assertEquals(1.0, data.get());
        }
        assertNotSame(first.stateInputs().get(first.parameters().getFirst()),
                first.stateInputs().get(first.parameters().getLast()));
    }

    @Test void branchesDoNotRecastAnExplicitlyConvertedActivation() {
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3).cast(DataType.FLOAT64)
                .fork("wide")
                    .branch("first", b -> b.identity())
                    .branch("second", b -> b.identity())
                .add().build();
        assertEquals(DataType.FLOAT64, model.outputDescriptor().dataType());
        assertEquals(Shape.of(2, 3), model.outputDescriptor().shape());
    }

    @Test void scalarAndBooleanIntermediateActivationsCanEnterConfiguredBranches() {
        Model scalar = Model.builder().input(DataType.FLOAT32, 2, 3)
                .sum(new int[]{0, 1}, false)
                .fork("scalar")
                    .branch("first", b -> b.identity())
                    .branch("second", b -> b.identity())
                .add().build();
        assertEquals(Shape.scalar(), scalar.outputDescriptor().shape());
        Model bool = Model.builder().input(DataType.FLOAT32, 2, 3).cast(DataType.BOOL)
                .fork("bool")
                    .branch("first", b -> b.cast(DataType.INT32))
                    .branch("second", b -> b.cast(DataType.INT32))
                .add().build();
        assertEquals(DataType.INT32, bool.outputDescriptor().dataType());
        assertEquals(Shape.of(2, 3), bool.outputDescriptor().shape());
    }

    @Test void unresolvedAndReusedForkHandlesCannotMutateACompletedRecipe() {
        ModelBuilder builder = Model.builder().input(DataType.FLOAT32, 2, 3);
        BranchBuilder fork = builder.fork("features");
        assertThrows(IllegalStateException.class, builder::build);
        assertThrows(IllegalStateException.class, builder::relu);
        assertThrows(IllegalStateException.class, () -> builder.named("other"));
        fork.branch("left", b -> b.identity()).branch("right", b -> b.identity()).concat(-1);
        Model before = builder.build();
        assertThrows(IllegalStateException.class, fork::add);
        assertThrows(IllegalStateException.class, () -> fork.branch("late", b -> b.identity()));
        assertEquals(before.outputDescriptor(), builder.build().outputDescriptor());
        assertEquals(Shape.of(2, 6), before.outputDescriptor().shape());
    }

    @Test void namedNestedInitializerOverridesReachTheIntendedBranchOnly() {
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .fork("features")
                    .branch("left", b -> b.named("projection").linear(2, false))
                    .branch("right", b -> b.named("projection").linear(2, false))
                .concat(-1)
                .weights((fanIn, fanOut) -> Initializers.zeros())
                .weights("features/left/projection", (fanIn, fanOut) -> Initializers.ones())
                .build();
        var state = model.initialState();
        for (String name : model.parameters()) {
            float expected = name.startsWith("features/left/") ? 1 : 0;
            var values = ByteBuffer.wrap(state.data(name).toArray(ValueLayout.JAVA_BYTE))
                    .order(ByteOrder.nativeOrder()).asFloatBuffer();
            while (values.hasRemaining()) assertEquals(expected, values.get());
        }
    }

    @Test void explicitModelLayerNamePreservesTheActivationKindForInspection() {
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3).named("model").relu().build();
        assertEquals("ReLU", model.layers().getFirst().kind());
        assertEquals("ReLU", model.structure().children().getFirst().layer().kind());
    }

    @Test void flattenRangePreservesBothOuterAxesAndAnEmptyProduct() {
        var batch = new DynamicDimension("batch");
        var tail = new StaticDimension(7);
        var input = new TensorDescriptor(DataType.FLOAT32,
                Shape.ofDimensions(batch, new StaticDimension(2), new StaticDimension(3), tail));
        var model = Model.builder().input(input).flatten(1, -2).build();
        assertEquals(Shape.ofDimensions(batch, new StaticDimension(6), tail), model.outputDescriptor().shape());

        var zero = new StaticDimension(0);
        var empty = new TensorDescriptor(DataType.FLOAT32,
                Shape.ofDimensions(batch, new DynamicDimension("width"), zero, tail));
        var emptyModel = Model.builder().inputExact(empty).precision(PrecisionPolicy.FLOAT64)
                .named("empty").flatten(-3, -2).build();
        assertEquals(new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(batch, zero, tail)),
                emptyModel.forward(Tensor.input(empty)).descriptor());
    }

    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void exactFlattenPreservesDtypeAndMultipliesTheSymbolicAxesInRange(PrecisionPolicy policy) {
        var batch = new DynamicDimension("B");
        var height = new DynamicDimension("H");
        var width = new DynamicDimension("W");
        var channels = new StaticDimension(3);
        var inputShape = Shape.ofDimensions(batch, height, width, channels);
        var outputShape = Shape.ofDimensions(batch, DimensionExpressions.multiply(height, width), channels);
        for (var type : DataType.values()) {
            var input = Tensor.input(type, inputShape);
            var model = Model.builder().inputExact(input.descriptor()).precision(policy)
                    .named("features").flatten(-3, -2).build();
            var expected = new TensorDescriptor(type, outputShape);
            assertEquals(expected, model.outputDescriptor());
            assertEquals(expected, model.forward(input).descriptor());
        }
    }

    @Test void flattenAcceptsASingleAxisAndRejectsAReversedRange() {
        var vector = Tensor.input(DataType.FLOAT32, Shape.of(7));
        assertEquals(vector.descriptor(), Model.builder().input(vector.descriptor()).flatten(0, -1)
                .build().forward(vector).descriptor());
        assertThrows(IllegalArgumentException.class, () -> Model.builder().input(vector.descriptor()).flatten().build());
        assertThrows(IllegalArgumentException.class, () -> Model.builder().input(DataType.FLOAT32, 2, 3, 4)
                .flatten(-1, 0).build());
    }

    @Test void globalPoolingRemovesSpatialAxesButKeepsSymbolicBatchAndChannels() {
        var batch = new DynamicDimension("batch");
        var channels = new StaticDimension(3);
        var input = new TensorDescriptor(DataType.FLOAT32,
                Shape.ofDimensions(batch, channels, new DynamicDimension("height"), new StaticDimension(5)));
        assertEquals(Shape.ofDimensions(batch, channels),
                Model.builder().input(input).globalAveragePool2d().build().outputDescriptor().shape());
    }
}
