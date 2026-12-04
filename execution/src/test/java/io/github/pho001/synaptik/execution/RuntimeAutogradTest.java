package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StructuredAdjoints;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.capture.StateBinding;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.GraphRngState;
import io.github.pho001.synaptik.tensor.Scan;
import io.github.pho001.synaptik.tensor.ScanBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorExpressions;
import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.autograd.RuntimeAutograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.ScatterReduction;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.ops.ConvolutionOps;
import io.github.pho001.synaptik.tensor.ops.IfOps;
import io.github.pho001.synaptik.tensor.ops.PoolingOps;
import io.github.pho001.synaptik.tensor.ops.RandomOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeControlOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.lang.foreign.ValueLayout;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.Set;
import java.util.stream.IntStream;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class RuntimeAutogradTest {
    @Test void rankChangingClosedBranchesAgreeWithPurePullbacksOnBothCpus() {
        var choose = Tensor.input(DataType.BOOL, Shape.scalar());
        var matrix = Shape.of(2, 2);
        var vector = Shape.of(4);
        var input = Tensor.input(DataType.FLOAT32, matrix);
        var yes = Tensor.input(input.descriptor());
        var no = Tensor.input(input.descriptor());
        var three = ScalarValue.float32(3);
        var selected = RuntimeControlOps.conditional(choose, List.of(input),
                FunctionBody.recomputing(List.of(yes), List.of(yes.mul(yes))),
                FunctionBody.recomputing(List.of(no), List.of(no.mul(three).reshape(vector)))).getFirst();
        var doubled = selected.mul(ScalarValue.float32(2));
        var seed = Tensor.input(DataType.FLOAT32, Shape.unranked());
        var derivatives = Autograd.vjp(doubled, seed);
        var runtimeVjp = derivatives.get(input);
        var intermediate = derivatives.get(selected);
        var runtimeJacobian = Autograd.jacobian(selected, List.of(input), Set.of()).getFirst();

        var matrixSeed = Tensor.input(DataType.FLOAT32, matrix);
        var pureSquare = Autograd.vjp(input.mul(input), matrixSeed).get(input);
        var pureLinear = Autograd.vjp(input.mul(three), matrixSeed).get(input);
        var data = HostValue.floats(matrix, 1, -2, 4, 5);
        var weights = new float[]{2, 1, -1, 3};
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var ranked = Execution.on(runtime).function(pureSquare, pureLinear).inputs(input, matrixSeed)
                         .compilePolymorphic();
                 var varying = Execution.on(runtime).function(selected, runtimeVjp, runtimeJacobian, intermediate)
                         .inputs(choose, input, seed).compilePolymorphic()) {
                var pure = ranked.run(List.of(data, HostValue.floats(matrix, weights)));
                for (boolean square : new boolean[]{true, false, true}) {
                    var shape = square ? matrix : vector;
                    var values = varying.run(List.of(predicate(square), data, HostValue.floats(shape, weights)));
                    assertEquals(shape, values.get(0).descriptor().shape(), provider);
                    assertEquals(matrix, values.get(1).descriptor().shape(), provider);
                    var want = pure.get(square ? 0 : 1).toFloatArray();
                    for (int lane = 0; lane < want.length; lane++) want[lane] *= 2;
                    assertArrayEquals(want, values.get(1).toFloatArray(), 0, provider);
                    assertEquals(shape, values.getLast().descriptor().shape(), provider);
                    assertArrayEquals(new float[]{4, 2, -2, 6}, values.getLast().toFloatArray(), 0, provider);
                    assertEquals(square ? Shape.of(2, 2, 2, 2) : Shape.of(4, 2, 2),
                            values.get(2).descriptor().shape(), provider);
                    var diagonal = square ? new float[]{2, -4, 8, 10} : new float[]{3, 3, 3, 3};
                    var expected = new float[16];
                    for (int i = 0; i < diagonal.length; i++) expected[i * 5] = diagonal[i];
                    assertArrayEquals(expected, values.get(2).toFloatArray(), 0, provider);
                }
                assertThrows(IllegalArgumentException.class,
                        () -> varying.run(List.of(predicate(true), data, HostValue.floats(vector, weights))), provider);
            }
        }
    }

    @Test void cumulativePullbacksUseTheActualSignedAxisAndPreserveZeroCases() {
        var input = Tensor.input(DataType.FLOAT64, Shape.unranked());
        var axis = Tensor.input(DataType.INT64, Shape.scalar());
        var seed = Tensor.input(DataType.FLOAT64, Shape.unranked());
        var product = RuntimeShapeOps.cumulative(input, axis, true, false, false);
        var sum = RuntimeShapeOps.cumulative(input, axis, false, true, true);
        var productVjp = Autograd.vjp(product, seed).get(input);
        var sumVjp = Autograd.vjp(sum, seed).get(input);
        for (String provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                var f = Execution.on(runtime).function(productVjp, sumVjp).inputs(input, axis, seed).compilePolymorphic()) {
            var matrix = Shape.of(2, 3);
            var x = HostValue.doubles(matrix, 2, 0, 3, 5, 7, 11);
            var weights = HostValue.doubles(matrix, 1, 2, 3, 4, 5, 6);
            var last = f.run(List.of(x, HostValue.longs(Shape.scalar(), -1), weights));
            assertEquals(matrix, last.getFirst().descriptor().shape(), provider);
            assertArrayEquals(new double[]{1, 22, 0, 501, 355, 210}, last.getFirst().toDoubleArray(), 0, provider);
            assertArrayEquals(new double[]{0, 1, 3, 0, 4, 9}, last.getLast().toDoubleArray(), 0, provider);
            var first = f.run(List.of(x, HostValue.longs(Shape.scalar(), 0), weights));
            assertArrayEquals(new double[]{21, 37, 69, 8, 0, 18}, first.getFirst().toDoubleArray(), 0, provider);
            assertArrayEquals(new double[]{0, 0, 0, 1, 2, 3}, first.getLast().toDoubleArray(), 0, provider);
            var empty = HostValue.doubles(Shape.of(2, 0));
            var omitted = f.run(List.of(empty, HostValue.longs(Shape.scalar(), -1), empty));
            assertEquals(empty.descriptor(), omitted.getFirst().descriptor(), provider);
            assertThrows(IllegalArgumentException.class, () -> f.run(List.of(empty, HostValue.longs(Shape.scalar(), -3), empty)), provider);
            var vector = Shape.of(2);
            var differentRank = f.run(List.of(HostValue.doubles(vector, 0, 5), HostValue.longs(Shape.scalar(), -1),
                    HostValue.doubles(vector, 2, 7)));
            assertEquals(vector, differentRank.getFirst().descriptor().shape(), provider);
            assertArrayEquals(new double[]{37, 0}, differentRank.getFirst().toDoubleArray(), 0, provider);
            assertArrayEquals(new double[]{0, 2}, differentRank.getLast().toDoubleArray(), 0, provider);
        }
    }

    @Test void runtimeScatterExtremaShareWinnersAcrossIndependentSeedRows() {
        var unknown = Shape.unranked();
        var data = Tensor.input(DataType.FLOAT32, unknown);
        var locations = Tensor.input(DataType.INT32, unknown);
        var updates = Tensor.input(DataType.FLOAT32, unknown);
        var seed = Tensor.input(DataType.FLOAT32, unknown);
        var maximum = data.scatterElements(locations, updates, -1, ScatterReduction.MAX);
        var minimum = data.scatterElements(locations, updates, -1, ScatterReduction.MIN);
        var vjp = Autograd.vjp(maximum, seed);
        var jacobian = Autograd.jacobian(minimum, List.of(data, updates), Set.of());
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                var pullback = Execution.on(runtime).function(vjp.get(data), vjp.get(updates))
                        .inputs(data, locations, updates, seed).compilePolymorphic();
                var linearization = Execution.on(runtime).function(jacobian.getFirst(), jacobian.getLast())
                        .inputs(data, locations, updates).compilePolymorphic()) {
            var shape = Shape.of(2, 3);
            var grads = pullback.run(List.of(HostValue.floats(shape, 5, 2, 7, 1, 4, 8),
                    HostValue.ints(shape, 0, 0, 2, 1, 0, 1), HostValue.floats(shape, 5, 5, 9, 3, -1, 4),
                    HostValue.floats(shape, 6, 8, 10, 12, 14, 16)));
            assertArrayEquals(new float[]{2, 8, 0, 12, 7, 16}, grads.getFirst().toFloatArray(), 0, provider);
            assertArrayEquals(new float[]{2, 2, 10, 0, 0, 7}, grads.getLast().toFloatArray(), 0, provider);

            var vector = Shape.of(2);
            var patch = Shape.of(3);
            var input = HostValue.floats(vector, 4, 3);
            var rows = linearization.run(List.of(input, HostValue.ints(patch, 0, 0, 1), HostValue.floats(patch, 4, 4, 1)));
            assertEquals(Shape.of(2, 2), rows.getFirst().descriptor().shape(), provider);
            assertEquals(Shape.of(2, 3), rows.getLast().descriptor().shape(), provider);
            assertArrayEquals(new float[]{1f / 3, 0, 0, 0}, rows.getFirst().toFloatArray(), 0, provider);
            assertArrayEquals(new float[]{1f / 3, 1f / 3, 0, 0, 0, 1}, rows.getLast().toFloatArray(), 0, provider);
            rows = linearization.run(List.of(input, HostValue.ints(Shape.of(0)), HostValue.floats(Shape.of(0))));
            assertArrayEquals(new float[]{1, 0, 0, 1}, rows.getFirst().toFloatArray(), 0, provider);
            assertEquals(Shape.of(2, 0), rows.getLast().descriptor().shape(), provider);
        }
    }

    @Test void runtimeScatterNdCotangentsTreatEmptyTuplesAsWholeSlices() {
        var shape = Shape.unranked();
        var data = Tensor.input(DataType.FLOAT32, shape);
        var indices = Tensor.input(DataType.INT32, shape);
        var updates = Tensor.input(DataType.FLOAT32, shape);
        var seed = Tensor.input(DataType.FLOAT32, shape);
        var maximum = data.scatterNd(indices, updates, ScatterReduction.MAX, 1);
        var vjp = Autograd.vjp(maximum, seed);
        var base = HostValue.floats(Shape.of(2, 2), 4, 1, 0, 5);
        var weights = HostValue.floats(Shape.of(2, 2), 6, 8, 10, 12);
        var whole = HostValue.floats(Shape.of(2, 2, 2), 4, 3, 4, 1, 1, 5, 2, 5);
        var lanes = HostValue.floats(Shape.of(2, 2), 3, 1, 1, 4);
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                var pullback = Execution.on(runtime).function(vjp.get(data), vjp.get(updates))
                        .inputs(data, indices, updates, seed).compilePolymorphic()) {
            var gradients = pullback.run(List.of(base, HostValue.ints(Shape.of(2, 2, 0)), whole, weights));
            assertArrayEquals(new float[]{2, 0, 0, 4}, gradients.getFirst().toFloatArray(), 0, provider);
            assertEquals(whole.descriptor().shape(), gradients.getLast().descriptor().shape(), provider);
            assertArrayEquals(new float[]{2, 8, 2, 0, 0, 4, 10, 4}, gradients.getLast().toFloatArray(), 0, provider);
            gradients = pullback.run(List.of(base, HostValue.ints(Shape.of(2, 2, 1), 1, 1, 0, 1), lanes, weights));
            assertArrayEquals(new float[]{6, 0, 0, 12}, gradients.getFirst().toFloatArray(), 0, provider);
            assertArrayEquals(new float[]{8, 0, 10, 0}, gradients.getLast().toFloatArray(), 0, provider);
            assertThrows(IllegalArgumentException.class, () -> pullback.run(
                    List.of(base, HostValue.ints(Shape.of(2, 2, 1), 1, -1, 0, 1), lanes, weights)), provider);
        }
    }

    @Test void runtimeReplacementScatterPullbacksValidateEvenWhenOnlyAnEmptyPatchIsRequested() {
        var unknown = Shape.unranked();
        var data = Tensor.input(DataType.FLOAT32, unknown);
        var indices = Tensor.input(DataType.INT32, unknown);
        var patch = Tensor.input(DataType.FLOAT32, unknown);
        var seed = Tensor.input(DataType.FLOAT32, unknown);
        var elementWrites = data.scatterElements(indices, patch, -1);
        var tupleWrites = data.scatterNd(indices, patch);
        var elements = Autograd.vjp(elementWrites, seed);
        var tuples = Autograd.vjp(tupleWrites, seed);
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                var elementPullback = Execution.on(runtime).function(elements.get(data), elements.get(patch))
                        .inputs(data, indices, patch, seed).compilePolymorphic();
                var patchOnly = Execution.on(runtime).function(tuples.get(patch)).inputs(data, indices, patch, seed)
                        .compilePolymorphic()) {
            var vector = Shape.of(3);
            var values = HostValue.floats(vector, 2, 5, 7);
            var updates = HostValue.floats(Shape.of(2), 11, 13);
            var weights = HostValue.floats(vector, 17, 19, 23);
            var result = elementPullback.run(List.of(values, HostValue.ints(Shape.of(2), 2, 0), updates, weights));
            assertArrayEquals(new float[]{0, 19, 0}, result.getFirst().toFloatArray(), 0, provider);
            assertArrayEquals(new float[]{23, 17}, result.getLast().toFloatArray(), 0, provider);
            var tupleShape = Shape.of(2, 1);
            assertArrayEquals(new float[]{23, 17}, patchOnly.run(List.of(values, HostValue.ints(tupleShape, 2, 0), updates,
                    weights)).getFirst().toFloatArray(), 0, provider);
            var empty = HostValue.floats(Shape.of(2, 0));
            var validEmpty = patchOnly.run(List.of(empty, HostValue.ints(tupleShape, 1, 0), empty, empty));
            assertEquals(empty.descriptor(), validEmpty.getFirst().descriptor(), provider);
            assertThrows(IllegalArgumentException.class,
                    () -> patchOnly.run(List.of(empty, HostValue.ints(tupleShape, 1, 1), empty, empty)), provider);
        }
    }

    @Test void runtimeScatterProductsDifferentiateZeroMultiplicityWithoutDividingByZero() {
        var unknown = Shape.unranked();
        var data = Tensor.input(DataType.FLOAT32, unknown);
        var indices = Tensor.input(DataType.INT32, unknown);
        var updates = Tensor.input(DataType.FLOAT32, unknown);
        var seed = Tensor.input(DataType.FLOAT32, unknown);
        var elements = Autograd.vjp(data.scatterElements(indices, updates, -1, ScatterReduction.MUL), seed);
        var tuples = Autograd.vjp(data.scatterNd(indices, updates, ScatterReduction.MUL), seed);
        var base = HostValue.floats(Shape.of(4), 2, 3, 5, 7);
        var weights = HostValue.floats(Shape.of(4), 1, 2, 3, 4);
        var arguments = List.of(base, HostValue.ints(Shape.of(6), 0, 0, 1, 1, 2, 2),
                HostValue.floats(Shape.of(6), 4, -2, 0, 3, 0, 0), weights);
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                var vjp = Execution.on(runtime).function(elements.get(data), elements.get(updates))
                        .inputs(data, indices, updates, seed).compilePolymorphic();
                var sliceVjp = Execution.on(runtime).function(tuples.get(data), tuples.get(updates))
                        .inputs(data, indices, updates, seed).compilePolymorphic()) {
            var result = vjp.run(arguments);
            assertArrayEquals(new float[]{-8, 0, 0, 4}, result.getFirst().toFloatArray(), 0, provider);
            assertArrayEquals(new float[]{-4, 8, 18, 0, 0, 0}, result.getLast().toFloatArray(), 0, provider);
            var patch = HostValue.floats(Shape.of(2, 2), 0, 3, 5, 0);
            result = sliceVjp.run(List.of(HostValue.floats(Shape.of(2), 2, 7), HostValue.ints(Shape.of(2, 0)),
                    patch, HostValue.floats(Shape.of(2), 2, 3)));
            assertArrayEquals(new float[]{0, 0}, result.getFirst().toFloatArray(), 0, provider);
            assertEquals(patch.descriptor().shape(), result.getLast().descriptor().shape(), provider);
            assertArrayEquals(new float[]{20, 0, 0, 63}, result.getLast().toFloatArray(), 0, provider);
        }
    }

    @Test void runtimeExtremaReductionsShareTiesAndHonorEmptyAxes() {
        var input = Tensor.input(DataType.FLOAT32, Shape.unranked());
        var axes = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("axis_count")));
        var seed = Tensor.input(DataType.FLOAT32, Shape.unranked());
        var min = RuntimeShapeOps.reduce(input, axes, Operation.ReduceKind.MIN, false, true);
        var max = RuntimeShapeOps.reduce(input, axes, Operation.ReduceKind.MAX, false, true);
        var maxAll = RuntimeShapeOps.reduce(input, axes, Operation.ReduceKind.MAX, false, false);
        var minGradient = Autograd.vjp(min, seed).get(input);
        var maxGradient = Autograd.vjp(max, seed).get(input);
        var allGradient = Autograd.vjp(maxAll, seed).get(input);
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                var keep = Execution.on(runtime).function(minGradient, maxGradient).inputs(input, axes, seed).compilePolymorphic();
                var every = Execution.on(runtime).function(allGradient).inputs(input, axes, seed).compilePolymorphic()) {
            var matrix = HostValue.floats(Shape.of(2, 3), 3, 3, 1, -2, 5, -2);
            var result = keep.run(List.of(matrix, HostValue.longs(Shape.of(1), -1), HostValue.floats(Shape.of(2), 6, 10)));
            assertArrayEquals(new float[]{0, 0, 6, 5, 0, 5}, result.getFirst().toFloatArray(), 0, provider);
            assertArrayEquals(new float[]{3, 3, 0, 0, 10, 0}, result.getLast().toFloatArray(), 0, provider);
            var noAxis = HostValue.longs(Shape.of(0));
            var raw = HostValue.floats(Shape.of(2), Float.NaN, 2);
            var cotangent = HostValue.floats(Shape.of(2), -7, 9);
            result = keep.run(List.of(raw, noAxis, cotangent));
            for (var unchanged : result) assertArrayEquals(cotangent.toFloatArray(), unchanged.toFloatArray(), 0, provider);
            var reduced = every.run(List.of(HostValue.floats(Shape.of(3), 5, 5, 1), noAxis,
                    HostValue.floats(Shape.scalar(), 14))).getFirst();
            assertArrayEquals(new float[]{7, 7, 0}, reduced.toFloatArray(), 0, provider);
        }
    }

    @Test void runtimeProductReductionExcludesTheSelectedFactorEvenWhenItIsInfinite() {
        var unknown = Shape.unranked();
        var input = Tensor.input(DataType.FLOAT32, unknown);
        var axes = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("product_axes")));
        var seed = Tensor.input(DataType.FLOAT32, unknown);
        var product = RuntimeShapeOps.reduce(input, axes, Operation.ReduceKind.PROD, false, false);
        var gradient = Autograd.vjp(product, seed).get(input);
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                var pullback = Execution.on(runtime).function(gradient).inputs(input, axes, seed).compilePolymorphic()) {
            var values = HostValue.floats(Shape.of(3, 2), Float.POSITIVE_INFINITY, 0, 2, 4, 3, 7);
            var result = pullback.run(List.of(values, HostValue.longs(Shape.of(1), 0),
                    HostValue.floats(Shape.of(2), 5, -2))).getFirst();
            assertArrayEquals(new float[]{30, -56, Float.POSITIVE_INFINITY, 0, Float.POSITIVE_INFINITY, 0},
                    result.toFloatArray(), 0, provider);
            var global = pullback.run(List.of(HostValue.floats(Shape.of(2, 2), 2, 0, 3, 4),
                    HostValue.longs(Shape.of(2), -1, 0), HostValue.floats(Shape.scalar(), 3))).getFirst();
            assertArrayEquals(new float[]{0, 72, 0, 0}, global.toFloatArray(), 0, provider);
            var empty = HostValue.floats(Shape.of(2, 0));
            var unchangedShape = pullback.run(List.of(empty, HostValue.longs(Shape.of(1), -1),
                    HostValue.floats(Shape.of(2), 3, 4))).getFirst();
            assertEquals(empty.descriptor(), unchangedShape.descriptor(), provider);
        }
    }

    @Test void singletonRuntimeLogSumExpCopiesCotangentAtInfinity() {
        var data = Tensor.input(DataType.FLOAT32, Shape.of(2, 1));
        var axes = Tensor.input(DataType.INT64, Shape.of(1));
        var reduced = RuntimeShapeOps.reduce(data, axes, Operation.ReduceKind.LOG_SUM_EXP, false, true);
        var seed = Tensor.input(reduced.descriptor());
        var gradient = Autograd.vjp(reduced, seed).get(data);
        var input = HostValue.floats(Shape.of(2, 1), Float.NEGATIVE_INFINITY, Float.POSITIVE_INFINITY);
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                var pullback = Execution.on(runtime).function(gradient).inputs(data, axes, seed).compilePolymorphic()) {
            var actual = pullback.run(List.of(input, HostValue.longs(Shape.of(1), -1),
                    HostValue.floats(Shape.of(2), -2, 5))).getFirst();
            assertEquals(input.descriptor(), actual.descriptor(), provider);
            assertArrayEquals(new float[]{-2, 5}, actual.toFloatArray(), 0, provider);
        }
    }

    @Test void runtimeSoftmaxPullbacksKeepSeedRowsOutsideTheSignedAxis() {
        var unknown = Shape.unranked();
        var input = Tensor.input(DataType.FLOAT32, unknown);
        var seed = Tensor.input(DataType.FLOAT32, unknown);
        var normalized = input.softmax(-1);
        var log = input.logSoftmax(-1);
        var soft = Autograd.vjp(normalized, seed).get(input);
        var logarithm = Autograd.vjp(log, seed).get(input);
        var jacobian = Autograd.jacobian(normalized, List.of(input), Set.of()).getFirst();
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var pullback = Execution.on(runtime).function(soft, logarithm).inputs(input, seed).compilePolymorphic();
                var linearization = Execution.on(runtime).function(jacobian).inputs(input).compilePolymorphic()) {
            var vector = HostValue.floats(Shape.of(2), 0, 0);
            var vectorSeed = HostValue.floats(Shape.of(2), 2, 6);
            var result = pullback.run(List.of(vector, vectorSeed));
            assertArrayEquals(new float[]{-1, 1}, result.getFirst().toFloatArray(), 1e-6f, backend);
            assertArrayEquals(new float[]{-2, 2}, result.getLast().toFloatArray(), 1e-6f, backend);
            assertArrayEquals(new float[]{.25f, -.25f, -.25f, .25f},
                    linearization.run(List.of(vector)).getFirst().toFloatArray(), 1e-6f, backend);
            var matrix = Shape.of(2, 2);
            result = pullback.run(List.of(HostValue.floats(matrix, 0, 0, (float) Math.log(3), 0),
                    HostValue.floats(matrix, 2, 6, 4, 2)));
            assertArrayEquals(new float[]{-1, 1, .375f, -.375f}, result.getFirst().toFloatArray(), 1e-6f, backend);
            assertArrayEquals(new float[]{-2, 2, -.5f, .5f}, result.getLast().toFloatArray(), 1e-6f, backend);
            var empty = HostValue.floats(Shape.of(2, 0));
            for (var gradient : pullback.run(List.of(empty, empty))) assertEquals(empty.descriptor(), gradient.descriptor(), backend);
            var scalar = HostValue.floats(Shape.scalar(), 0);
            assertThrows(IllegalArgumentException.class, () -> pullback.run(List.of(scalar, scalar)), backend);
        }
    }

    @Test void dropoutAfterRankChangeUsesThePublishedMaskForAllCotangentsOnBothCpus() {
        var choose = Tensor.input(DataType.BOOL, Shape.scalar());
        var mode = Tensor.input(DataType.BOOL, Shape.scalar());
        var matrix = Shape.of(2, 3);
        var input = Tensor.input(DataType.FLOAT32, matrix);
        var start = Tensor.input(DataType.INT64, Shape.of(2));
        var yes = Tensor.input(input.descriptor());
        var no = Tensor.input(input.descriptor());
        var selected = RuntimeControlOps.conditional(choose, List.of(input),
                FunctionBody.recomputing(List.of(yes), List.of(yes.mul(ScalarValue.float32(3)))),
                FunctionBody.recomputing(List.of(no), List.of(no.reshape(Shape.of(6))))).getFirst();
        var drop = RandomOps.dropoutWithMode(selected, Tensor.scalar(ScalarValue.float32(.5f)), mode,
                GraphRngState.fromTensor(start), Optional.empty());
        var seed = Tensor.input(drop.output().descriptor());
        var derivative = Autograd.vjp(drop.output(), seed).get(input);
        var jacobian = Autograd.jacobian(drop.output(), List.of(input), Set.of()).getFirst();
        var data = HostValue.floats(matrix, 2, 3, 4, 5, 6, 7);
        var weights = new float[]{4, -3, 1, 0, 2, -1};
        for (var backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var function = Execution.on(runtime).function(drop.mask(), derivative, jacobian, drop.nextState().tensor())
                         .inputs(choose, mode, input, start, seed).compilePolymorphic()) {
                for (boolean rankedMatrix : new boolean[]{true, false}) {
                    var resultShape = rankedMatrix ? matrix : Shape.of(6);
                    for (boolean active : new boolean[]{true, false}) {
                        var result = function.run(List.of(predicate(rankedMatrix), predicate(active), data,
                                HostValue.longs(Shape.of(2), 19, 32), HostValue.floats(resultShape, weights)));
                        var keep = result.getFirst().toByteArray();
                        var expected = new float[6];
                        var j = new float[36];
                        for (int i = 0; i < 6; i++) {
                            var scale = (rankedMatrix ? 3 : 1) * (active ? 2 * keep[i] : 1);
                            expected[i] = scale * weights[i];
                            j[7 * i] = scale;
                        }
                        assertArrayEquals(expected, result.get(1).toFloatArray(), 0, backend);
                        assertArrayEquals(j, result.get(2).toFloatArray(), 0, backend);
                        assertArrayEquals(new long[]{19, active ? 38 : 32}, result.getLast().toLongArray(), backend);
                    }
                }
            }
        }
    }

    @Test void rankChangingConditionalReusesTheActualBranchMaskAndCounterOnBothCpus() {
        var choose = Tensor.input(DataType.BOOL, Shape.scalar());
        var matrix = Shape.of(2, 3);
        var vector = Shape.of(6);
        var input = Tensor.input(DataType.FLOAT32, matrix);
        var start = Tensor.input(DataType.INT64, Shape.of(2));
        var yes = Tensor.input(input.descriptor());
        var yesState = Tensor.input(start.descriptor());
        var drop = RandomOps.dropoutWithMode(yes, Tensor.scalar(ScalarValue.float32(.5f)),
                Tensor.scalar(ScalarValue.bool(true)), GraphRngState.fromTensor(yesState), Optional.empty());
        var no = Tensor.input(input.descriptor());
        var noState = Tensor.input(start.descriptor());
        var selected = RuntimeControlOps.conditional(choose, List.of(input, start),
                FunctionBody.recomputing(List.of(yes, yesState), List.of(drop.output(), drop.mask(), drop.nextState().tensor())),
                FunctionBody.recomputing(List.of(no, noState), List.of(no.reshape(vector).mul(ScalarValue.float32(3)),
                        Tensor.full(vector, ScalarValue.bool(true)), noState)));
        var seed = Tensor.input(selected.getFirst().descriptor());
        var derivative = Autograd.vjp(selected.getFirst(), seed).get(input);
        var jacobian = Autograd.jacobian(selected.getFirst(), List.of(input), Set.of()).getFirst();
        var data = HostValue.floats(matrix, 2, 3, 4, 5, 6, 7);
        var weights = new float[]{-3, 2, 7, -1, 0, 4};
        for (var backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var function = Execution.on(runtime).function(selected.get(0), selected.get(1), selected.get(2),
                         derivative, jacobian).inputs(choose, input, start, seed).compilePolymorphic()) {
                for (boolean active : new boolean[]{true, false, true}) {
                    var shape = active ? matrix : vector;
                    var result = function.run(List.of(predicate(active), data,
                            HostValue.longs(Shape.of(2), 43, 24), HostValue.floats(shape, weights)));
                    var mask = result.get(1).toByteArray();
                    var forward = data.toFloatArray();
                    var vjp = new float[6];
                    var jac = new float[36];
                    for (int i = 0; i < 6; i++) {
                        var scale = active ? 2 * mask[i] : 3;
                        forward[i] *= scale;
                        vjp[i] = scale * weights[i];
                        jac[7 * i] = scale;
                    }
                    assertEquals(shape, result.getFirst().descriptor().shape(), backend);
                    assertArrayEquals(forward, result.getFirst().toFloatArray(), 0, backend);
                    assertArrayEquals(new long[]{43, active ? 30 : 24}, result.get(2).toLongArray(), backend);
                    assertArrayEquals(vjp, result.get(3).toFloatArray(), 0, backend);
                    assertArrayEquals(jac, result.get(4).toFloatArray(), 0, backend);
                }
            }
        }
    }

    @Test void usesADWhenOnlyADiscreteResultDependsOnTheRuntimeBranch() {
        var choose = Tensor.input(DataType.BOOL, Shape.scalar());
        var x = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var scale = RuntimeControlOps.conditional(choose, List.of(),
                FunctionBody.recomputing(List.of(), List.of(Tensor.scalar(ScalarValue.int64(3)))),
                FunctionBody.recomputing(List.of(), List.of(Tensor.scalar(ScalarValue.int64(5))))).getFirst();
        var loss = x.mul(x).mul(scale.cast(DataType.FLOAT32));
        var body = FunctionBody.recomputing(List.of(choose, x), List.of(loss));
        var jacobian = Autograd.jacobianAt(body, 0, List.of(choose, x), List.of(1)).getFirst();
        var vjp = Autograd.vjp(loss, Tensor.scalar(ScalarValue.float32(2))).get(x);
        for (var backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var function = Execution.on(runtime).function(jacobian, vjp).inputs(choose, x).compilePolymorphic()) {
                for (boolean selected : new boolean[]{true, false}) {
                    var result = function.run(List.of(predicate(selected), scalar(2)));
                    float expected = selected ? 12 : 20;
                    assertArrayEquals(new float[]{expected}, result.getFirst().toFloatArray(), 0, backend);
                    assertArrayEquals(new float[]{2 * expected}, result.getLast().toFloatArray(), 0, backend);
                }
            }
        }
    }

    @Test void hiddenConditionalDropoutUsesActualPrimalStatesAndRoundTripsOnBothCpus(@TempDir Path directory) throws Exception {
        var matrix = Shape.of(2, 3);
        var vector = Shape.of(6);
        var stateShape = Shape.of(2);
        var choose = Tensor.input(DataType.BOOL, Shape.scalar());
        var input = Tensor.input(DataType.FLOAT32, matrix);
        var ratio = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var start = Tensor.input(DataType.INT64, stateShape);
        var yes = Tensor.input(input.descriptor());
        var yesRatio = Tensor.input(ratio.descriptor());
        var yesState = Tensor.input(start.descriptor());
        var no = Tensor.input(input.descriptor());
        var noRatio = Tensor.input(ratio.descriptor());
        var noState = Tensor.input(start.descriptor());
        var training = Tensor.scalar(ScalarValue.bool(true));
        var first = RandomOps.dropoutWithMode(yes, yesRatio, training, GraphRngState.fromTensor(yesState), Optional.empty());
        var second = RandomOps.dropoutWithMode(first.output().mul(first.output()), yesRatio, training,
                first.nextState(), Optional.empty());
        var counter = first.nextState().tensor().gather(Tensor.scalar(ScalarValue.int64(1)), 0).cast(DataType.FLOAT32);
        var selected = RuntimeControlOps.conditional(choose, List.of(input, ratio, start),
                FunctionBody.recomputing(List.of(yes, yesRatio, yesState),
                        List.of(second.output().add(yes).mul(counter), second.nextState().tensor())),
                FunctionBody.recomputing(List.of(no, noRatio, noState),
                        List.of(Tensor.full(vector, ScalarValue.float32(0)), noState)));
        assertEquals(2, selected.size());
        var formals = List.of(choose, input, ratio, start);
        var modelBody = FunctionBody.recomputing(formals, selected);
        var root = selected.getFirst();
        var seed = Tensor.input(root.descriptor());
        var vjp = Autograd.vjp(root, seed).get(input);
        var jacobian = Autograd.jacobian(root, List.of(input), Set.of()).getFirst();
        var chooseAt = Tensor.input(choose.descriptor());
        var inputAt = Tensor.input(input.descriptor());
        var ratioAt = Tensor.input(ratio.descriptor());
        var startAt = Tensor.input(start.descriptor());
        var replacement = Autograd.jacobianAt(modelBody, 0, List.of(chooseAt, inputAt, ratioAt, startAt), List.of(1)).getFirst();
        var inferenceOnly = GraphCapture.capture(CaptureRequest.forward(selected).withInputs(formals));
        assertEquals(2, inferenceOnly.graph().nodes().getLast().outputs().size(), "unused residuals must not change forward capture");
        var captured = GraphCapture.capture(CaptureRequest.forward(List.of(root, vjp, jacobian, replacement, selected.get(1)))
                .withInputs(List.of(choose, input, ratio, seed, chooseAt, inputAt, ratioAt, startAt, start)));
        // Each point has one selected two-draw primal. Neither VJP nor either Jacobian adds a reverse draw.
        assertEquals(4, dropoutOccurrences(captured.graph()));
        var schema = new StateSchema(List.of(new StateEntry("rng", StateRole.RNG, start.descriptor())));
        var graph = new StatefulGraph(captured, schema, List.of(new StateBinding(8, OptionalInt.of(4))), 4);
        var initial = HostValue.longs(stateShape, 19, 24);
        var otherState = HostValue.longs(stateShape, 43, 8);
        var artifact = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()),
                StateSnapshot.of(schema, Map.of("rng", initial.toByteArray())));
        var file = directory.resolve("conditional-adjoint.synmodel");
        Artifacts.save(file, artifact);
        var restored = Artifacts.loadCurrent(file);
        assertEquals(4, dropoutOccurrences(restored.program().inference().graph().graph()));

        var directFirst = RandomOps.dropoutWithMode(input, ratio, training, GraphRngState.fromTensor(start), Optional.empty());
        var directSecond = RandomOps.dropoutWithMode(directFirst.output().mul(directFirst.output()), ratio, training,
                directFirst.nextState(), Optional.empty());
        var data = new float[]{2, 3, 4, 5, 6, 7};
        var other = new float[]{7, 6, 5, 4, 3, 2};
        var weights = new float[]{-3, 2, 7, -1, 0, 4};
        for (var backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var oracle = Execution.on(runtime).function(directFirst.mask(), directSecond.mask())
                         .inputs(input, ratio, start).compilePolymorphic();
                 var session = Execution.on(runtime).load(restored).polymorphic().compileInference()) {
                var replayMasks = oracle.run(List.of(HostValue.floats(matrix, other), scalar(.5f), otherState));
                var expectedReplay = conditionalDropout(other, replayMasks, 14, .5f).jacobian();
                long position = 24;
                for (int call = 0; call < 3; call++) {
                    boolean originalActive = call != 0, replacementActive = call != 1;
                    float probability = call == 2 ? 0f : .5f;
                    var originalShape = originalActive ? matrix : vector;
                    var observed = session.run(List.of(predicate(originalActive), HostValue.floats(matrix, data),
                            scalar(originalActive ? probability : Float.NaN), HostValue.floats(originalShape, weights),
                            predicate(replacementActive), HostValue.floats(matrix, other),
                            scalar(replacementActive ? .5f : Float.NaN), otherState));
                    assertEquals(4, observed.size(), backend);
                    assertEquals(originalShape, observed.getFirst().descriptor().shape(), backend);
                    assertEquals(originalActive ? Shape.of(2, 3, 2, 3) : Shape.of(6, 2, 3), observed.get(2).descriptor().shape(), backend);
                    assertEquals(replacementActive ? Shape.of(2, 3, 2, 3) : Shape.of(6, 2, 3), observed.get(3).descriptor().shape(), backend);
                    var expected = new DropoutExpectation(new float[6], new float[36]);
                    if (originalActive) {
                        var startOfCall = HostValue.longs(stateShape, 19, position);
                        var masks = oracle.run(List.of(HostValue.floats(matrix, data), scalar(probability), startOfCall));
                        expected = conditionalDropout(data, masks, position + (probability == 0f ? 0 : 6), probability);
                        if (probability != 0f) position += 12;
                    }
                    var expectedVjp = new float[6];
                    for (int lane = 0; lane < 6; lane++) expectedVjp[lane] = expected.jacobian()[7 * lane] * weights[lane];
                    assertArrayEquals(expected.value(), observed.getFirst().toFloatArray(), 0, backend);
                    assertArrayEquals(expectedVjp, observed.get(1).toFloatArray(), 0, backend);
                    assertArrayEquals(expected.jacobian(), observed.get(2).toFloatArray(), 0, backend);
                    assertArrayEquals(replacementActive ? expectedReplay : new float[36], observed.get(3).toFloatArray(), 0, backend);
                    assertArrayEquals(HostValue.longs(stateShape, 19, position).toByteArray(),
                            session.snapshot().data("rng").toArray(ValueLayout.JAVA_BYTE), backend);
                    if (call == 1) {
                        var beforeFailure = session.snapshot().data("rng").toArray(ValueLayout.JAVA_BYTE);
                        assertThrows(IllegalArgumentException.class, () -> session.run(List.of(predicate(true),
                                HostValue.floats(matrix, data), scalar(.5f), HostValue.floats(matrix, weights),
                                predicate(true), HostValue.floats(matrix, other), scalar(Float.NaN), otherState)), backend);
                        assertArrayEquals(beforeFailure, session.snapshot().data("rng").toArray(ValueLayout.JAVA_BYTE), backend);
                    }
                }
            }
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void stochasticNestedConditionalsInsideRuntimeLoopRetainExecutedChoicesAndMasks(boolean explicit) {
        var vector = Shape.of(2);
        var steps = Tensor.input(DataType.INT64, Shape.scalar());
        var drawAt = Tensor.input(steps.descriptor());
        var input = Tensor.input(DataType.FLOAT32, vector);
        var start = Tensor.input(DataType.INT64, Shape.of(2));
        var iteration = Tensor.input(steps.descriptor());
        var keepGoing = Tensor.input(DataType.BOOL, Shape.scalar());
        var carry = Tensor.input(input.descriptor());
        var state = Tensor.input(start.descriptor());
        var location = Tensor.input(drawAt.descriptor());
        var yes = Tensor.input(input.descriptor());
        var yesState = Tensor.input(start.descriptor());
        var chooseDraw = Tensor.input(keepGoing.descriptor());
        var no = Tensor.input(input.descriptor());
        var noState = Tensor.input(start.descriptor());
        var unused = Tensor.input(keepGoing.descriptor());
        var value = Tensor.input(input.descriptor());
        var rng = Tensor.input(start.descriptor());
        var scale = Tensor.input(input.descriptor());
        var pass = Tensor.input(start.descriptor());
        var dropout = GraphRngState.fromTensor(rng).dropout(value, .5);
        var yesInputs = List.of(value, rng);
        var yesOutputs = List.of(dropout.output(), dropout.nextState().tensor());
        var noInputs = List.of(scale, pass);
        var noOutputs = List.of(scale.mul(ScalarValue.float32(5)), pass);
        var inner = IfOps.apply(chooseDraw, List.of(yes, yesState),
                explicit ? new FunctionBody(yesInputs, yesOutputs) : FunctionBody.recomputing(yesInputs, yesOutputs),
                explicit ? new FunctionBody(noInputs, noOutputs) : FunctionBody.recomputing(noInputs, noOutputs));
        var selected = RuntimeControlOps.conditional(iteration.notEqualTo(Tensor.scalar(ScalarValue.int64(1))),
                List.of(carry, state, iteration.equalTo(location)),
                FunctionBody.recomputing(List.of(yes, yesState, chooseDraw), inner),
                FunctionBody.recomputing(List.of(no, noState, unused), List.of(no.mul(ScalarValue.float32(3)), noState)));
        var step = FunctionBody.recomputing(List.of(iteration, keepGoing, carry, state, location),
                List.of(keepGoing, selected.getFirst(), selected.getLast()));
        var loop = RuntimeControlOps.loop(steps, Tensor.scalar(ScalarValue.bool(true)),
                List.of(input, start), List.of(drawAt), step, true, false);
        var root = loop.getFirst();
        var seed = Tensor.input(input.descriptor());
        var atSteps = Tensor.input(steps.descriptor());
        var atDraw = Tensor.input(drawAt.descriptor());
        var atInput = Tensor.input(input.descriptor());
        var atStart = Tensor.input(start.descriptor());
        var vjp = Autograd.vjp(root, seed).get(input);
        var jacobian = Autograd.jacobian(root, List.of(input), Set.of()).getFirst();
        var replacement = Autograd.jacobianAt(FunctionBody.recomputing(List.of(steps, drawAt, input, start), loop),
                0, List.of(atSteps, atDraw, atInput, atStart), List.of(2)).getFirst();
        var outputs = List.of(root, loop.getLast(), vjp, jacobian, replacement);
        var inputs = List.of(steps, drawAt, input, start, seed, atSteps, atDraw, atInput, atStart);
        var graph = GraphCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs));
        assertEquals(2, dropoutOccurrences(graph.graph()), "one draw site per forward, none in the prefix or reverse");
        var atRng = HostValue.longs(Shape.of(2), 43, 8);
        var direct = GraphRngState.fromTensor(atStart).dropout(atInput, .5);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var function = Execution.on(runtime).function(outputs).inputs(inputs).compilePolymorphic();
                var oracle = Execution.on(runtime).function(direct.output()).inputs(atInput, atStart).compilePolymorphic()) {
            var atData = HostValue.floats(vector, 1, 1);
            var singleDraw = oracle.run(List.of(atData, atRng)).getFirst().toFloatArray();
            for (int count : new int[]{0, 2, 3}) {
                var actual = function.run(List.of(HostValue.longs(Shape.scalar(), count), HostValue.longs(Shape.scalar(), 0),
                        HostValue.floats(vector, 4, 8), HostValue.longs(Shape.of(2), 23, 24), HostValue.floats(vector, -1, 3),
                        HostValue.longs(Shape.scalar(), 3), HostValue.longs(Shape.scalar(), 2), atData, atRng));
                var primal = actual.getFirst().toFloatArray();
                var left = primal[0] / 4;
                var right = primal[1] / 8;
                if (count == 0) assertArrayEquals(new float[]{4, 8}, primal);
                assertArrayEquals(new long[]{23, 24 + (count == 0 ? 0 : 2)}, actual.get(1).toLongArray());
                assertArrayEquals(new float[]{-left, 3 * right}, actual.get(2).toFloatArray(), 0);
                assertArrayEquals(new float[]{left, 0, 0, right}, actual.get(3).toFloatArray(), 0);
                assertArrayEquals(new float[]{15 * singleDraw[0], 0, 0, 15 * singleDraw[1]}, actual.get(4).toFloatArray(), 0);
            }
        }
    }

    @Test void conditionalRetainsTheExecutedTapeOfItsStochasticLoop() {
        var shape = Shape.of(2);
        var choose = Tensor.input(DataType.BOOL, Shape.scalar());
        var count = Tensor.input(DataType.INT64, Shape.scalar());
        var x = Tensor.input(DataType.FLOAT32, shape);
        var rng = Tensor.input(DataType.INT64, shape);
        var yesCount = Tensor.input(count.descriptor());
        var yesX = Tensor.input(x.descriptor());
        var yesRng = Tensor.input(rng.descriptor());
        var iteration = Tensor.input(count.descriptor());
        var condition = Tensor.input(choose.descriptor());
        var carry = Tensor.input(x.descriptor());
        var state = Tensor.input(rng.descriptor());
        var draw = GraphRngState.fromTensor(state).dropout(carry, .5);
        var body = FunctionBody.recomputing(List.of(iteration, condition, carry, state),
                List.of(condition, carry.add(draw.output()), draw.nextState().tensor()));
        var loop = RuntimeControlOps.loop(yesCount, Tensor.scalar(ScalarValue.bool(true)),
                List.of(yesX, yesRng), List.of(), body, true, false);
        var noCount = Tensor.input(count.descriptor());
        var noX = Tensor.input(x.descriptor());
        var noRng = Tensor.input(rng.descriptor());
        var result = RuntimeControlOps.conditional(choose, List.of(count, x, rng),
                FunctionBody.recomputing(List.of(yesCount, yesX, yesRng), loop),
                FunctionBody.recomputing(List.of(noCount, noX, noRng), List.of(noX.mul(ScalarValue.float32(7)), noRng)));
        var seed = Tensor.input(x.descriptor());
        var root = result.getFirst();
        var outputs = List.of(root, result.getLast(), Autograd.vjp(root, seed).get(x),
                Autograd.jacobian(root, List.of(x), Set.of()).getFirst());
        var inputs = List.of(choose, count, x, rng, seed);
        var captured = GraphCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs));
        assertEquals(1, dropoutOccurrences(captured.graph()), "only the selected forward may draw");
        var initial = HostValue.longs(shape, 13, 8);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var fn = Execution.on(runtime).function(outputs).inputs(inputs).compilePolymorphic()) {
            for (var active : List.of(true, false)) {
                for (var steps : new long[]{0, 2, 3}) {
                    var values = fn.run(List.of(predicate(active), HostValue.longs(Shape.scalar(), steps),
                            HostValue.floats(shape, 2, 4), initial, HostValue.floats(shape, -3, 5)));
                    var primal = values.getFirst().toFloatArray();
                    if (!active) assertArrayEquals(new float[]{14, 28}, primal);
                    if (active && steps == 0) assertArrayEquals(new float[]{2, 4}, primal);
                    assertArrayEquals(new long[]{13, 8 + (active ? 2 * steps : 0)}, values.get(1).toLongArray());
                    var left = primal[0] / 2;
                    var right = primal[1] / 4;
                    assertArrayEquals(new float[]{-3 * left, 5 * right}, values.get(2).toFloatArray());
                    assertArrayEquals(new float[]{left, 0, 0, right}, values.get(3).toFloatArray());
                }
            }
        }
    }

    private static int dropoutOccurrences(Graph graph) {
        int count = 0;
        for (var node : graph.nodes()) {
            if (node.operation() instanceof GraphOperation.RuntimeIf conditional) {
                count += dropoutOccurrences(conditional.whenTrue().graph()) + dropoutOccurrences(conditional.whenFalse().graph());
            } else if (node.operation() instanceof GraphOperation.If conditional) {
                count += dropoutOccurrences(conditional.whenTrue().graph()) + dropoutOccurrences(conditional.whenFalse().graph());
            } else if (node.operation() instanceof GraphOperation.RuntimeLoop loop) {
                count += dropoutOccurrences(loop.body().graph());
            } else if (node.operation() instanceof GraphOperation.Primitive primitive
                    && (primitive.operation() instanceof StructuredOperation.DropoutWithMode
                    || primitive.operation() instanceof StructuredOperation.Dropout)) {
                count++;
            }
        }
        return count;
    }

    private record DropoutExpectation(float[] value, float[] jacobian) {}

    private static DropoutExpectation conditionalDropout(float[] data, List<HostValue> masks, long firstCounter, float ratio) {
        var first = masks.get(0).toByteArray();
        var second = masks.get(1).toByteArray();
        var expected = new DropoutExpectation(new float[6], new float[36]);
        for (int lane = 0; lane < 6; lane++) {
            var scale1 = first[lane] / (1f - ratio);
            var scale2 = second[lane] / (1f - ratio);
            var dropWeight = scale1 * scale1 * scale2;
            expected.value()[lane] = (data[lane] * data[lane] * dropWeight + data[lane]) * firstCounter;
            expected.jacobian()[7 * lane] = (2 * data[lane] * dropWeight + 1) * firstCounter;
        }
        return expected;
    }

    private static HostValue scalar(float value) {
        return HostValue.floats(Shape.scalar(), value);
    }

    @Test void stochasticLoopReadsOnlyExecutedMaskHistoryAndReplaysAtAnExplicitStartingState() {
        var vector = Shape.of(4);
        var stateShape = Shape.of(2);
        var max = Tensor.input(DataType.INT64, Shape.scalar());
        var early = Tensor.input(max.descriptor());
        var input = Tensor.input(DataType.FLOAT32, vector);
        var start = Tensor.input(DataType.INT64, stateShape);
        var i = Tensor.input(max.descriptor());
        var keep = Tensor.input(DataType.BOOL, Shape.scalar());
        var state = Tensor.input(start.descriptor());
        var carry = Tensor.input(input.descriptor());
        var stop = Tensor.input(early.descriptor());
        var next = RandomOps.dropoutWithMode(carry, Tensor.scalar(ScalarValue.float32(.5f)),
                keep, GraphRngState.fromTensor(state), Optional.empty());
        var nextState = next.nextState().tensor();
        var step = FunctionBody.recomputing(List.of(i, keep, carry, state, stop),
                List.of(i.add(ScalarValue.int64(1)).lessThan(stop), next.output(), nextState,
                        next.output(), next.mask(), nextState));
        var outputs = RuntimeControlOps.loop(max, Tensor.scalar(ScalarValue.bool(true)),
                List.of(input, start), List.of(early), step, true, true);
        var formals = List.of(max, early, input, start);
        var replay = FunctionBody.recomputing(formals, outputs);
        var replayStop = Tensor.input(early.descriptor());
        var replayStart = Tensor.input(start.descriptor());
        var jacobian = Autograd.jacobian(outputs.getFirst(), List.of(input), Set.of()).getFirst();
        var other = Autograd.jacobianAt(replay, 0, List.of(max, replayStop, input, replayStart), List.of(2)).getFirst();
        var replayed = RuntimeControlOps.loop(max, Tensor.scalar(ScalarValue.bool(true)),
                List.of(input, replayStart), List.of(replayStop), step, true, true);
        var data = HostValue.floats(vector, 2, 3, 4, 5);
        for (var backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var function = Execution.on(runtime).function(outputs.get(0), outputs.get(1), outputs.get(3), jacobian,
                         replayed.get(3), other).inputs(max, early, input, start, replayStop, replayStart).compilePolymorphic()) {
                for (int limit : new int[]{0, 3, 3}) {
                    var result = function.run(List.of(HostValue.longs(Shape.scalar(), limit), HostValue.longs(Shape.scalar(), 2),
                            data, HostValue.longs(stateShape, 19, 24), HostValue.longs(Shape.scalar(), 1),
                            HostValue.longs(stateShape, 43, 8)));
                    int executed = Math.min(limit, 2);
                    assertEquals(Shape.of(executed, 4), result.get(2).descriptor().shape(), backend);
                    assertEquals(Shape.of(Math.min(limit, 1), 4), result.get(4).descriptor().shape(), backend);
                    assertArrayEquals(new long[]{19, 24 + 4L * executed}, result.get(1).toLongArray(), backend);
                    var expected = dropoutDiagonal(result.get(2), executed);
                    assertArrayEquals(expected, result.get(3).toFloatArray(), 0, backend);
                    assertArrayEquals(dropoutDiagonal(result.get(4), Math.min(limit, 1)), result.get(5).toFloatArray(), 0, backend);
                    var forward = data.toFloatArray();
                    for (int lane = 0; lane < forward.length; lane++) forward[lane] *= expected[lane * 5];
                    assertArrayEquals(forward, result.get(0).toFloatArray(), 0, backend);
                }
            }
        }
    }

    @Test void reInfersInvariantLoopCarriesAndTheirMaskHistoryAtAnotherRank() {
        var old = Tensor.input(DataType.FLOAT32, Shape.of(2));
        var point = Tensor.input(DataType.FLOAT32, Shape.of(1, 3));
        var count = Tensor.input(DataType.INT64, Shape.scalar());
        var cursor = Tensor.input(DataType.INT64, Shape.of(2));
        var iteration = Tensor.input(count.descriptor());
        var condition = Tensor.input(DataType.BOOL, Shape.scalar());
        var carry = Tensor.input(old.descriptor());
        var state = Tensor.input(cursor.descriptor());
        var draw = RandomOps.dropoutWithMode(carry, Tensor.scalar(ScalarValue.float32(.5f)),
                condition, GraphRngState.fromTensor(state), Optional.empty());
        var body = FunctionBody.recomputing(List.of(iteration, condition, carry, state),
                List.of(condition, draw.output(), draw.nextState().tensor(), draw.mask()));
        var loop = RuntimeControlOps.loop(count, Tensor.scalar(ScalarValue.bool(true)), List.of(old, cursor), List.of(),
                body, true, true);
        var outputs = TensorExpressions.reinfer(RuntimeControlOps.primalResults(loop.getFirst()), Map.of(old, point));
        var jacobian = Autograd.jacobian(outputs.getFirst(), List.of(point), Set.of()).getFirst();
        var data = HostValue.floats(Shape.of(1, 3), 5, 7, 11);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var function = Execution.on(runtime).function(outputs.getFirst(), outputs.get(1), outputs.get(2), jacobian)
                        .inputs(count, point, cursor).compilePolymorphic()) {
            for (int steps : List.of(0, 2)) {
                var result = function.run(List.of(HostValue.longs(Shape.scalar(), steps), data,
                        HostValue.longs(Shape.of(2), 17, 8)));
                assertEquals(Shape.of(steps, 1, 3), result.get(2).descriptor().shape(), backend);
                assertArrayEquals(new long[]{17, 8 + 3L * steps}, result.get(1).toLongArray(), backend);
                var mask = result.get(2).toByteArray();
                var derivative = new float[9];
                var value = data.toFloatArray();
                for (int lane = 0; lane < 3; lane++) {
                    float gain = 1;
                    for (int step = 0; step < steps; step++) gain *= 2 * mask[3 * step + lane];
                    derivative[4 * lane] = gain;
                    value[lane] *= gain;
                }
                assertArrayEquals(derivative, result.getLast().toFloatArray(), 0, backend);
                assertArrayEquals(value, result.getFirst().toFloatArray(), 0, backend);
            }
        }
    }

    @Test void reInfersIndependentRankedGrowingCarryWithoutReplayingDropout() {
        var one = new StaticDimension(1);
        var old = Tensor.input(DataType.FLOAT32, Shape.of(1, 3));
        var point = Tensor.input(DataType.FLOAT32, Shape.of(1, 2));
        var limit = Tensor.input(DataType.INT64, Shape.scalar());
        var cursor = Tensor.input(DataType.INT64, Shape.of(2));
        var iteration = Tensor.input(limit.descriptor());
        var active = Tensor.input(DataType.BOOL, Shape.scalar());
        var carry = Tensor.input(DataType.FLOAT32,
                Shape.ofDimensions(one, DimensionExpressions.unknown(0, Optional.empty())));
        var state = Tensor.input(cursor.descriptor());
        var draw = GraphRngState.fromTensor(state).dropout(carry, .5);
        var next = Tensor.concat(1, draw.output(), Tensor.full(Shape.of(1, 1), ScalarValue.float32(1)));
        var again = iteration.lessThan(Tensor.scalar(ScalarValue.int64(1)));
        var body = FunctionBody.recomputing(List.of(iteration, active, carry, state),
                List.of(again, next, draw.nextState().tensor()));
        var start = Tensor.scalar(ScalarValue.bool(true));
        var loop = RuntimeControlOps.loop(limit, start, List.of(old, cursor), List.of(), body, true, true);
        var primal = RuntimeControlOps.primalResults(loop.getFirst());
        var ports = TensorExpressions.reinfer(primal, Map.of(old, point));
        var producer = ports.getFirst().provenance().orElseThrow().producer();
        assertSame(body, ((StructuredOperation.RuntimeLoop) producer.operation()).body());
        assertEquals(primal.size(), ports.size());
        for (int i = 0; i < ports.size(); i++) assertSame(producer.output(i), ports.get(i));

        assertThrows(IllegalArgumentException.class, () -> TensorExpressions.reinfer(primal,
                Map.of(old, Tensor.input(DataType.FLOAT32, Shape.of(2, 2)))));
        assertThrows(IllegalArgumentException.class, () -> TensorExpressions.reinfer(primal,
                Map.of(old, Tensor.input(carry.descriptor()))));
        var linked = Tensor.input(carry.descriptor());
        var linkedBody = FunctionBody.recomputing(List.of(iteration, active, carry, state, linked),
                List.of(again, next, draw.nextState().tensor()));
        var linkedLoop = RuntimeControlOps.loop(limit, start, List.of(old, cursor),
                List.of(Tensor.input(linked.descriptor())), linkedBody, true, true);
        assertThrows(IllegalArgumentException.class, () -> TensorExpressions.reinfer(linkedLoop, Map.of(old, point)));

        var arguments = List.of(limit, point, cursor);
        var jacobian = Autograd.jacobian(ports.getFirst(), List.of(point), Set.of()).getFirst();
        var captured = GraphCapture.capture(CaptureRequest.forward(List.of(ports.getFirst(), ports.get(1), jacobian))
                .withInputs(arguments));
        assertEquals(1, dropoutOccurrences(captured.graph()), "the Jacobian uses the recorded tape");
        var data = HostValue.floats(Shape.of(1, 2), 5, 7);
        // Key zero at counters -1 and 1 keeps lanes [0,1] and [0,0,1], respectively.
        var rng = HostValue.longs(Shape.of(2), 0, -1);
        float[][] values = {{5, 7}, {0, 14, 1}, {0, 0, 2, 1}};
        float[][] derivatives = {{1, 0, 0, 1}, {0, 0, 0, 2, 0, 0}, new float[8]};
        long[] counters = {-1, 1, 4};
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).function(ports.getFirst(), ports.get(1), jacobian)
                        .inputs(arguments).compilePolymorphic()) {
            for (int max : new int[]{0, 1, 5}) {
                int steps = Math.min(max, 2), width = 2 + steps;
                var result = session.run(List.of(HostValue.longs(Shape.scalar(), max), data, rng));
                assertEquals(Shape.of(1, width), result.getFirst().descriptor().shape(), backend);
                assertArrayEquals(values[steps], result.getFirst().toFloatArray(), 0, backend);
                assertArrayEquals(new long[]{0, counters[steps]}, result.get(1).toLongArray(), backend);
                assertEquals(Shape.of(1, width, 1, 2), result.getLast().descriptor().shape(), backend);
                assertArrayEquals(derivatives[steps], result.getLast().toFloatArray(), 0, backend);
            }
        }
    }

    @Test void hiddenLoopDropoutUsesActualStepTapeAndRoundTripsOnBothCpus(@TempDir Path directory) throws Exception {
        hiddenLoopDropout(directory.resolve("fixed-loop-adjoint.synmodel"), Shape.of(4));
        hiddenLoopDropout(directory.resolve("ranked-loop-adjoint.synmodel"),
                Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty())));
    }

    private static void hiddenLoopDropout(Path file, Shape ranked) throws Exception {
        var stateShape = Shape.of(2);
        var max = Tensor.input(DataType.INT64, Shape.scalar());
        var initialCondition = Tensor.input(DataType.BOOL, Shape.scalar());
        var early = Tensor.input(max.descriptor());
        var input = Tensor.input(DataType.FLOAT32, ranked);
        var start = Tensor.input(DataType.INT64, stateShape);
        var i = Tensor.input(max.descriptor());
        var keep = Tensor.input(initialCondition.descriptor());
        var carry = Tensor.input(input.descriptor());
        var state = Tensor.input(start.descriptor());
        var stop = Tensor.input(early.descriptor());
        var ratio = Tensor.scalar(ScalarValue.float32(.5f));
        var draw = RandomOps.dropoutWithMode(carry, ratio, keep, GraphRngState.fromTensor(state), Optional.empty());
        var ignored = RandomOps.dropoutWithMode(carry, ratio, Tensor.scalar(ScalarValue.bool(false)),
                GraphRngState.fromTensor(state), Optional.empty());
        var nextState = draw.nextState().tensor();
        var factor = nextState.gather(Tensor.scalar(ScalarValue.int64(1)), 0).lessThan(Tensor.scalar(ScalarValue.int64(30)))
                .cast(DataType.FLOAT32).add(ScalarValue.float32(1));
        var nextCarry = carry.add(draw.output().mul(draw.output()).mul(factor));
        var step = FunctionBody.recomputing(List.of(i, keep, carry, state, stop),
                List.of(i.add(ScalarValue.int64(1)).lessThan(stop), nextCarry, nextState, ignored.output()));
        var outputs = RuntimeControlOps.loop(max, initialCondition, List.of(input, start), List.of(early), step, true, true);
        assertEquals(3, outputs.size());
        var formals = List.of(max, initialCondition, early, input, start);
        var forward = GraphCapture.capture(CaptureRequest.forward(outputs).withInputs(formals));
        assertEquals(3, forward.graph().nodes().getLast().outputs().size(), "unused tape is not captured for inference");

        var replayInput = Tensor.input(input.descriptor());
        var replayStop = Tensor.input(early.descriptor());
        var replayStart = Tensor.input(start.descriptor());
        var jacobian = Autograd.jacobian(outputs.getFirst(), List.of(input), Set.of()).getFirst();
        var replacement = Autograd.jacobianAt(FunctionBody.recomputing(formals, outputs), 0,
                List.of(max, initialCondition, replayStop, replayInput, replayStart), List.of(3)).getFirst();
        var captured = GraphCapture.capture(CaptureRequest.forward(List.of(outputs.getFirst(), jacobian, replacement, outputs.get(1)))
                .withInputs(List.of(max, initialCondition, early, input, replayStop, replayInput, replayStart, start)));
        var primalLoops = captured.graph().nodes().stream()
                .filter(node -> node.operation() instanceof GraphOperation.RuntimeLoop loop && dropoutOccurrences(loop.body().graph()) != 0)
                .toList();
        assertEquals(2, primalLoops.size());
        for (var loop : primalLoops)
            assertEquals(ranked.isFullyStatic() ? 6 : 12, loop.outputs().size(),
                    "only needed value, mask and RNG histories are appended");
        assertEquals(4, dropoutOccurrences(captured.graph()), "neither prefix replay nor reverse redraws");
        var schema = new StateSchema(List.of(new StateEntry("rng", StateRole.RNG, start.descriptor())));
        var graph = new StatefulGraph(captured, schema, List.of(new StateBinding(7, OptionalInt.of(3))), 3);
        var initial = HostValue.longs(stateShape, 19, 24);
        var replacementStart = HostValue.longs(stateShape, 43, 8);
        var artifact = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()),
                StateSnapshot.of(schema, Map.of("rng", initial.toByteArray())));
        Artifacts.save(file, artifact);
        try (var header = new java.io.DataInputStream(java.nio.file.Files.newInputStream(file))) {
            header.readLong();
            assertEquals(ranked.isFullyStatic() ? 5 : 16, header.readInt());
        }
        var restored = Artifacts.loadCurrent(file);
        assertEquals(4, dropoutOccurrences(restored.program().inference().graph().graph()));

        var direct = RandomOps.dropoutWithMode(input, ratio, Tensor.scalar(ScalarValue.bool(true)),
                GraphRngState.fromTensor(start), Optional.empty());
        for (var backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var oracle = Execution.on(runtime).function(direct.mask()).inputs(input, start).compilePolymorphic();
                 var session = Execution.on(runtime).load(restored).polymorphic().compileInference()) {
                assertArrayEquals(initial.toByteArray(), session.snapshot().data("rng").toArray(ValueLayout.JAVA_BYTE), backend);
                long position = 24;
                for (int call = 0; call < 5; call++) {
                    int width = call == 3 && !ranked.isFullyStatic() ? 7 : 4;
                    var concrete = Shape.of(width);
                    var values = new float[width];
                    var otherValues = new float[width];
                    for (int lane = 0; lane < width; lane++) {
                        values[lane] = lane + 1;
                        otherValues[lane] = width - lane;
                    }
                    var data = HostValue.floats(concrete, values);
                    var other = HostValue.floats(concrete, otherValues);
                    int limit = call == 0 ? 0 : 4;
                    boolean active = call != 4;
                    int steps = active ? Math.min(limit, 2) : 0;
                    int replaySteps = active ? Math.min(limit, 1) : 0;
                    var original = loopDropout(oracle, data, 19, position, steps);
                    var replayed = loopDropout(oracle, other, 43, 8, replaySteps);
                    var observed = session.run(List.of(HostValue.longs(Shape.scalar(), limit), predicate(active),
                            HostValue.longs(Shape.scalar(), 2), data, HostValue.longs(Shape.scalar(), 1), other, replacementStart));
                    assertEquals(3, observed.size(), backend);
                    assertEquals(concrete, observed.getFirst().descriptor().shape(), backend);
                    assertEquals(Shape.of(width, width), observed.get(1).descriptor().shape(), backend);
                    assertEquals(Shape.of(width, width), observed.get(2).descriptor().shape(), backend);
                    assertArrayEquals(original.value(), observed.getFirst().toFloatArray(), 0, backend);
                    assertArrayEquals(original.jacobian(), observed.get(1).toFloatArray(), 0, backend);
                    assertArrayEquals(replayed.jacobian(), observed.get(2).toFloatArray(), 0, backend);
                    position += (long) steps * width;
                    assertArrayEquals(HostValue.longs(stateShape, 19, position).toByteArray(),
                            session.snapshot().data("rng").toArray(ValueLayout.JAVA_BYTE), backend);
                }
            }
        }
    }

    private static DropoutExpectation loopDropout(PolymorphicFunction oracle, HostValue data, long key, long position, int steps) {
        var value = data.toFloatArray();
        int width = value.length;
        var diagonal = new float[width * width];
        for (int lane = 0; lane < width; lane++) diagonal[lane * (width + 1)] = 1;
        for (int step = 0; step < steps; step++) {
            var mask = oracle.run(List.of(data, HostValue.longs(Shape.of(2), key, position))).getFirst().toByteArray();
            position += width;
            int factor = position < 30 ? 2 : 1;
            for (int lane = 0; lane < width; lane++) {
                float scale = 2 * mask[lane], dropped = value[lane] * scale;
                value[lane] += dropped * dropped * factor;
                diagonal[lane * (width + 1)] *= 1 + 2 * dropped * scale * factor;
            }
        }
        return new DropoutExpectation(value, diagonal);
    }

    @Test void automaticDropoutTapeRetainsChangingStepDescriptorsOnBothCpus(@TempDir Path directory) throws Exception {
        var ranked = Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty()));
        var max = Tensor.input(DataType.INT64, Shape.scalar());
        var input = Tensor.input(DataType.FLOAT32, ranked);
        var i = Tensor.input(max.descriptor());
        var keep = Tensor.input(DataType.BOOL, Shape.scalar());
        var carry = Tensor.input(DataType.FLOAT32, Shape.unranked());
        var dropout = GraphRngState.fromTensor(Tensor.stack(0, Tensor.scalar(ScalarValue.int64(19)), i))
                .dropout(carry, .5);
        var flat = RuntimeShapeOps.reshape(dropout.output(), RuntimeAutograd.elements(dropout.output()).expandDims(0), true);
        var growing = Tensor.concat(0, flat, Tensor.full(Shape.of(1), ScalarValue.float32(1)));
        var matrix = Tensor.input(growing.descriptor());
        var vector = Tensor.input(growing.descriptor());
        var next = RuntimeControlOps.conditional(i.equalTo(Tensor.scalar(ScalarValue.int64(0))), List.of(growing),
                FunctionBody.recomputing(List.of(matrix), List.of(matrix.expandDims(0))),
                FunctionBody.recomputing(List.of(vector), List.of(vector))).getFirst();
        var step = FunctionBody.recomputing(List.of(i, keep, carry), List.of(keep, next));
        var result = RuntimeControlOps.loop(max, Tensor.scalar(ScalarValue.bool(true)),
                List.of(input), List.of(), step, true, false).getFirst();
        var jacobian = Autograd.jacobian(result, List.of(input), Set.of()).getFirst();
        var captured = GraphCapture.capture(CaptureRequest.forward(List.of(result, jacobian)).withInputs(List.of(max, input)));
        assertEquals(1, dropoutOccurrences(captured.graph()));
        var schema = new StateSchema(List.of());
        var model = new ModelArtifact(new ModelProgram(new StatefulGraph(captured, schema, List.of(), 2),
                Optional.empty(), Map.of()), StateSnapshot.of(schema, Map.of()));
        var file = directory.resolve("ragged-tape.synmodel");
        Artifacts.save(file, model);
        try (var header = new java.io.DataInputStream(java.nio.file.Files.newInputStream(file))) {
            header.readLong();
            assertEquals(16, header.readInt());
        }
        var restored = Artifacts.loadCurrent(file);
        assertEquals(Artifacts.programFingerprint(model.program()), Artifacts.programFingerprint(restored.program()));
        var oracleInput = Tensor.input(DataType.FLOAT32, ranked);
        var oracleState = Tensor.input(DataType.INT64, Shape.of(2));
        var isolated = GraphRngState.fromTensor(oracleState).dropout(oracleInput, .5).output();
        for (var backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var oracle = Execution.on(runtime).function(isolated).inputs(oracleInput, oracleState).compilePolymorphic();
                 var session = Execution.on(runtime).load(restored).polymorphic().compileInference()) {
                var sample = HostValue.floats(Shape.of(2), 1, 2);
                var zero = session.run(List.of(HostValue.longs(Shape.scalar(), 0), sample));
                assertArrayEquals(new float[]{1, 2}, zero.getFirst().toFloatArray(), backend);
                assertArrayEquals(new float[]{1, 0, 0, 1}, zero.getLast().toFloatArray(), backend);
                var first = oracle.run(List.of(HostValue.floats(Shape.of(2), 1, 1),
                        HostValue.longs(Shape.of(2), 19, 0))).getFirst().toFloatArray();
                var once = session.run(List.of(HostValue.longs(Shape.scalar(), 1), sample));
                assertEquals(Shape.of(1, 3), once.getFirst().descriptor().shape(), backend);
                assertArrayEquals(new float[]{first[0], 2 * first[1], 1}, once.getFirst().toFloatArray(), backend);
                assertEquals(Shape.of(1, 3, 2), once.getLast().descriptor().shape(), backend);
                assertArrayEquals(new float[]{first[0], 0, 0, first[1], 0, 0}, once.getLast().toFloatArray(), backend);
                var last = oracle.run(List.of(HostValue.floats(Shape.of(3), 1, 1, 1),
                        HostValue.longs(Shape.of(2), 19, 1))).getFirst().toFloatArray();
                var actual = session.run(List.of(HostValue.longs(Shape.scalar(), 2), sample));
                float left = first[0] * last[0], right = first[1] * last[1];
                assertEquals(Shape.of(4), actual.getFirst().descriptor().shape(), backend);
                assertArrayEquals(new float[]{left, 2 * right, last[2], 1}, actual.getFirst().toFloatArray(), backend);
                assertEquals(Shape.of(4, 2), actual.getLast().descriptor().shape(), backend);
                assertArrayEquals(new float[]{left, 0, 0, right, 0, 0, 0, 0}, actual.getLast().toFloatArray(), backend);
            }
        }
    }

    @Test void nestedStochasticLoopsRetainDifferentNumbersOfInnerSteps() {
        var shape = Shape.of(2);
        var count = Tensor.input(DataType.INT64, Shape.scalar());
        var x = Tensor.input(DataType.FLOAT32, shape);
        var rng = Tensor.input(DataType.INT64, shape);
        var outerIndex = Tensor.input(count.descriptor());
        var outerCondition = Tensor.input(DataType.BOOL, Shape.scalar());
        var outerCarry = Tensor.input(x.descriptor());
        var outerState = Tensor.input(rng.descriptor());
        var innerIndex = Tensor.input(count.descriptor());
        var innerCondition = Tensor.input(outerCondition.descriptor());
        var innerCarry = Tensor.input(x.descriptor());
        var innerState = Tensor.input(rng.descriptor());
        var draw = GraphRngState.fromTensor(innerState).dropout(innerCarry, .5);
        var go = Tensor.scalar(ScalarValue.bool(true));
        var inner = RuntimeControlOps.loop(outerIndex, outerCondition, List.of(outerCarry, outerState), List.of(),
                FunctionBody.recomputing(List.of(innerIndex, innerCondition, innerCarry, innerState),
                        List.of(innerCondition, innerCarry.add(draw.output()), draw.nextState().tensor())), true, false);
        var outer = RuntimeControlOps.loop(count, go, List.of(x, rng), List.of(),
                FunctionBody.recomputing(List.of(outerIndex, outerCondition, outerCarry, outerState),
                        List.of(outerCondition, inner.getFirst(), inner.getLast())), true, false);
        var root = outer.getFirst();
        var jacobian = Autograd.jacobian(root, List.of(x), Set.of()).getFirst();
        var outputs = List.of(root, outer.getLast(), jacobian);
        var inputs = List.of(count, x, rng);
        assertEquals(1, dropoutOccurrences(GraphCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs)).graph()));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).function(outputs).inputs(inputs).compilePolymorphic()) {
            for (int steps : new int[]{0, 1, 3}) {
                var result = session.run(List.of(HostValue.longs(Shape.scalar(), steps),
                        HostValue.floats(shape, 2, 4), HostValue.longs(shape, 53, 17)));
                var primal = result.getFirst().toFloatArray();
                if (steps < 2) assertArrayEquals(new float[]{2, 4}, primal);
                assertArrayEquals(new long[]{53, 17L + steps * (steps - 1)}, result.get(1).toLongArray());
                assertArrayEquals(new float[]{primal[0] / 2, 0, 0, primal[1] / 4}, result.getLast().toFloatArray());
            }
        }
    }

    @Test void reverseMaskedBatchedScanUsesActualDropoutMasksAndSkipsPadding() {
        var data = Tensor.input(DataType.FLOAT32, Shape.of(2, 3, 2));
        var lengths = Tensor.input(DataType.INT64, Shape.of(2));
        var rng = Tensor.input(DataType.INT64, Shape.of(2));
        var rowState = Tensor.input(rng.descriptor());
        var sample = Tensor.input(DataType.FLOAT32, Shape.of(2));
        var drop = GraphRngState.fromTensor(rowState).dropout(sample, .5);
        var step = FunctionBody.recomputing(List.of(rowState, sample), List.of(drop.nextState().tensor(), drop.output()));
        var scan = Scan.applyBatchedRuntime(List.of(), List.of(data), List.of(), Optional.of(lengths),
                List.of(true), step, Optional.of(rng));
        var history = scan.getLast();
        var seed = Tensor.full(history.descriptor().shape(), ScalarValue.float32(1));
        var vjp = Autograd.vjp(history, seed).get(data);
        var rngInput = HostValue.longs(Shape.of(2), 53, 17);
        var input = HostValue.floats(Shape.of(2, 3, 2), Float.NaN, Float.NaN, Float.NaN, Float.NaN, Float.NaN, Float.NaN,
                5, 7, 11, 13, Float.NaN, Float.NaN);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).function(List.of(history, scan.getFirst(), vjp))
                        .inputs(data, lengths, rng).compilePolymorphic()) {
            var results = session.run(List.of(input, HostValue.longs(Shape.of(2), 0, 2), rngInput));
            var primal = results.getFirst().toFloatArray();
            assertArrayEquals(new long[]{53, 21}, results.get(1).toLongArray(), backend);
            assertArrayEquals(new float[]{0, 0, 0, 0, 0, 0, primal[6], primal[7], primal[8], primal[9], 0, 0}, primal, backend);
            assertArrayEquals(new float[]{0, 0, 0, 0, 0, 0, primal[8] / 5, primal[9] / 7, primal[6] / 11, primal[7] / 13, 0, 0},
                    results.getLast().toFloatArray(), backend);
            var inactive = session.run(List.of(input, HostValue.longs(Shape.of(2), 0, 0), rngInput));
            assertArrayEquals(new long[]{53, 17}, inactive.get(1).toLongArray(), backend);
            assertArrayEquals(new float[12], inactive.getFirst().toFloatArray(), backend);
            assertArrayEquals(new float[12], inactive.getLast().toFloatArray(), backend);
        }
    }

    @Test void batchedScanChecksIndependentActualAxesEvenWithoutActiveSteps() {
        var initial = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("state_batch")));
        var first = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("first_batch"), new DynamicDimension("first_time")));
        var second = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("second_batch"), new DynamicDimension("second_time")));
        var lengths = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("length_batch")));
        var carry = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var left = Tensor.input(carry.descriptor());
        var right = Tensor.input(carry.descriptor());
        var sum = carry.add(left.mul(right));
        var body = FunctionBody.recomputing(List.of(carry, left, right), List.of(sum));
        var states = List.of(initial);
        var streams = List.of(first, second);
        var reverse = List.of(true, false);
        var fixed = Scan.applyBatched(states, streams, List.of(), Optional.of(lengths), reverse, body).getFirst();
        var dynamic = Scan.applyBatchedRuntime(states, streams, List.of(), Optional.of(lengths), reverse, body, Optional.empty()).getFirst();
        var initialValue = HostValue.floats(Shape.of(1), 7);
        var a = HostValue.floats(Shape.of(1, 3), 2, 5, Float.NaN);
        var b = HostValue.floats(Shape.of(1, 3), 3, 4, Float.NaN);
        var prefix = HostValue.longs(Shape.of(1), 2);
        var empty = HostValue.floats(Shape.of(1, 0));
        var noSteps = HostValue.longs(Shape.of(1), 0);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var result : List.of(fixed, dynamic))
                try (var session = Execution.on(runtime).function(result).inputs(initial, first, second, lengths).compilePolymorphic()) {
                    assertArrayEquals(new float[]{30}, session.run(List.of(initialValue, a, b, prefix)).getFirst().toFloatArray(), backend);
                    assertArrayEquals(new float[]{7}, session.run(List.of(initialValue, empty, empty, noSteps)).getFirst().toFloatArray(), backend);
                    assertThrows(IllegalArgumentException.class, () -> session.run(List.of(initialValue, a,
                            HostValue.floats(Shape.of(3, 1), 3, 4, 0), prefix)), backend);
                    assertThrows(IllegalArgumentException.class, () -> session.run(List.of(initialValue, empty,
                            HostValue.floats(Shape.of(1, 1), 3), noSteps)), backend);
                    assertThrows(IllegalArgumentException.class, () -> session.run(List.of(HostValue.floats(Shape.of(0)),
                            HostValue.floats(Shape.of(0, 3)), HostValue.floats(Shape.of(0, 2)), HostValue.longs(Shape.of(0)))), backend);
                }
        }
    }

    @Test void timeMajorRuntimeScanReusesItsBodyAndKeepsZeroStepGeometry() {
        var time = new DynamicDimension("time");
        var rows = Shape.ofDimensions(time, new StaticDimension(3));
        var left = Tensor.input(DataType.FLOAT32, rows);
        var right = Tensor.input(DataType.FLOAT32, rows);
        var lengths = Tensor.input(DataType.INT64, Shape.ofDimensions(time));
        var row = Tensor.input(DataType.FLOAT32, Shape.of(3));
        var length = Tensor.input(DataType.INT64, Shape.scalar());
        var zero = Tensor.scalar(ScalarValue.int64(0)).expandDims(0);
        var total = RuntimeShapeOps.slice(row, zero, length.expandDims(0), null, null).sum();
        var body = FunctionBody.recomputing(List.of(row, length), List.of(total));
        var a = Scan.applyRuntime(List.of(), List.of(left, lengths), List.of(), body).getFirst();
        var b = Scan.applyRuntime(List.of(), List.of(right, lengths), List.of(), body).getFirst();
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).function(a, b).inputs(left, right, lengths).compilePolymorphic()) {
            var actual = session.run(List.of(HostValue.floats(Shape.of(2, 3), 3, 90, 101, 5, 7, 102),
                    HostValue.floats(Shape.of(2, 3), 13, 103, 104, 17, 19, 105), HostValue.longs(Shape.of(2), 1, 2)));
            assertArrayEquals(new float[]{3, 12}, actual.getFirst().toFloatArray(), backend);
            assertArrayEquals(new float[]{13, 36}, actual.getLast().toFloatArray(), backend);
            var empty = HostValue.floats(Shape.of(0, 3));
            for (var result : session.run(List.of(empty, empty, HostValue.longs(Shape.of(0)))))
                assertEquals(Shape.of(0), result.descriptor().shape(), backend);
        }
    }

    @Test void timeMajorRuntimeScanDifferentiatesRankChangingCarryAndChecksEmptyStreamLengths() {
        var initial = Tensor.input(DataType.FLOAT32, Shape.of(1));
        var stream = Tensor.input(DataType.FLOAT32, Shape.unranked());
        var flags = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("flag_time")));
        var previous = Tensor.input(DataType.FLOAT32, Shape.unranked());
        var sample = Tensor.input(stream.descriptor());
        var flag = Tensor.input(DataType.INT64, Shape.scalar());
        var total = sumLanes(previous).add(sumLanes(sample));
        var scalar = Tensor.input(total.descriptor());
        var vector = Tensor.input(total.descriptor());
        var next = RuntimeControlOps.conditional(flag.greaterThan(Tensor.scalar(ScalarValue.int64(0))), List.of(total),
                FunctionBody.recomputing(List.of(vector), List.of(vector.expandDims(0))),
                FunctionBody.recomputing(List.of(scalar), List.of(scalar))).getFirst();
        var body = FunctionBody.recomputing(List.of(previous, sample, flag), List.of(next, total));
        var primal = Scan.applyRuntime(List.of(initial), List.of(stream, flags), List.of(), body);
        var loss = sumLanes(primal.getFirst()).add(primal.getLast().sum(0));
        var inputs = List.of(initial, stream, flags);
        var reverse = RuntimeAutograd.vjp(FunctionBody.recomputing(inputs, List.of(loss)), 0, inputs,
                Tensor.scalar(ScalarValue.float32(1)), List.of(0, 1));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).function(primal.getFirst(), primal.getLast(), reverse.getFirst(), reverse.getLast())
                        .inputs(initial, stream, flags).compilePolymorphic()) {
            var start = HostValue.floats(Shape.of(1), 2);
            var rows = HostValue.floats(Shape.of(3, 2), 1, 2, 3, 4, 5, 6);
            var first = session.run(List.of(start, rows, HostValue.longs(Shape.of(3), 1, 1, 0)));
            assertEquals(Shape.scalar(), first.getFirst().descriptor().shape(), backend);
            assertArrayEquals(new float[]{23}, first.getFirst().toFloatArray(), backend);
            assertArrayEquals(new float[]{5, 12, 23}, first.get(1).toFloatArray(), backend);
            assertArrayEquals(new float[]{4}, first.get(2).toFloatArray(), backend);
            assertArrayEquals(new float[]{4, 4, 3, 3, 2, 2}, first.getLast().toFloatArray(), backend);

            var tiles = HostValue.floats(Shape.of(2, 2, 1), 2, 3, 4, 5);
            var second = session.run(List.of(start, tiles, HostValue.longs(Shape.of(2), 0, 1)));
            assertEquals(Shape.of(1), second.getFirst().descriptor().shape(), backend);
            assertArrayEquals(new float[]{16}, second.getFirst().toFloatArray(), backend);
            assertEquals(tiles.descriptor(), second.getLast().descriptor(), backend);
            assertArrayEquals(new float[]{3, 3, 2, 2}, second.getLast().toFloatArray(), backend);

            var empty = HostValue.floats(Shape.of(0, 2));
            var zero = session.run(List.of(start, empty, HostValue.longs(Shape.of(0))));
            assertArrayEquals(new float[]{2}, zero.getFirst().toFloatArray(), backend);
            assertEquals(Shape.of(0), zero.get(1).descriptor().shape(), backend);
            assertArrayEquals(new float[]{1}, zero.get(2).toFloatArray(), backend);
            assertEquals(empty.descriptor(), zero.getLast().descriptor(), backend);
            assertThrows(IllegalArgumentException.class, () -> session.run(
                    List.of(start, empty, HostValue.longs(Shape.of(1), 0))), backend);
        }
    }

    @Test void fixedRuntimeScanRejectsShapeChangesWithoutAHistoryConsumer() {
        var rows = new DynamicDimension("scan_rows");
        var columns = new DynamicDimension("scan_columns");
        var shape = Shape.ofDimensions(rows, columns);
        var start = Tensor.input(DataType.FLOAT32, shape);
        var stream = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("scan_time")));
        var carry = Tensor.input(start.descriptor());
        var tick = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var body = FunctionBody.recomputing(List.of(carry, tick), List.of(carry.permute(1, 0).add(tick)));
        var result = Scan.applyRuntimeFixed(List.of(start), List.of(stream), List.of(), body).getFirst();
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).function(result).inputs(start, stream).compilePolymorphic()) {
            var square = HostValue.floats(Shape.of(2, 2), 1, 2, 3, 4);
            var rectangle = HostValue.floats(Shape.of(2, 3), 1, 2, 3, 4, 5, 6);
            var steps = HostValue.floats(Shape.of(1), 10);
            var transposed = session.run(List.of(square, steps)).getFirst();
            assertArrayEquals(new float[]{11, 13, 12, 14}, transposed.toFloatArray(), backend);
            assertThrows(IllegalArgumentException.class, () -> session.run(List.of(rectangle, steps)), backend);
            var unchanged = session.run(List.of(rectangle, HostValue.floats(Shape.of(0)))).getFirst();
            assertEquals(rectangle.descriptor(), unchanged.descriptor(), backend);
            assertArrayEquals(rectangle.toFloatArray(), unchanged.toFloatArray(), backend);
        }
    }

    @Test void scanTimeLayoutMovesAndReversesTheActualAxisAtDifferentRanks() {
        var input = Tensor.input(DataType.FLOAT32, Shape.unranked());
        var traversal = Scan.toTimeMajor(input, -1, true);
        var history = Scan.fromTimeMajor(traversal, 1, false);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).function(traversal, history).inputs(input).compilePolymorphic()) {
            var result = session.run(List.of(HostValue.floats(Shape.of(2, 3), 1, 2, 3, 4, 5, 6)));
            assertEquals(Shape.of(3, 2), result.getFirst().descriptor().shape(), backend);
            assertArrayEquals(new float[]{3, 6, 2, 5, 1, 4}, result.getFirst().toFloatArray(), backend);
            assertEquals(Shape.of(2, 3), result.getLast().descriptor().shape(), backend);
            assertArrayEquals(new float[]{3, 2, 1, 6, 5, 4}, result.getLast().toFloatArray(), backend);
            result = session.run(List.of(HostValue.floats(Shape.of(2, 2, 3), 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)));
            assertEquals(Shape.of(2, 3, 2), result.getLast().descriptor().shape(), backend);
            assertArrayEquals(new float[]{3, 6, 2, 5, 1, 4, 9, 12, 8, 11, 7, 10}, result.getLast().toFloatArray(), backend);
            result = session.run(List.of(HostValue.floats(Shape.of(2, 2, 0))));
            assertEquals(Shape.of(0, 2, 2), result.getFirst().descriptor().shape(), backend);
            assertEquals(Shape.of(2, 0, 2), result.getLast().descriptor().shape(), backend);
            assertThrows(IllegalArgumentException.class, () -> session.run(List.of(HostValue.floats(Shape.of(1), 1))), backend);
            assertThrows(IllegalArgumentException.class, () -> session.run(List.of(HostValue.floats(Shape.scalar(), 1))), backend);
        }
    }

    @Test void runtimeScanPullbackUsesEachReversedTimeSliceExactlyOnce() {
        var x = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new StaticDimension(2), new DynamicDimension("time")));
        var scale = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var stream = Scan.toTimeMajor(x, -1, true);
        var column = Tensor.input(DataType.FLOAT32, Shape.of(2));
        var factor = Tensor.input(scale.descriptor());
        var step = FunctionBody.recomputing(List.of(column, factor), List.of(column.mul(factor)));
        var history = Scan.applyRuntimeFixed(List.of(), List.of(stream), List.of(scale), step).getFirst();
        var loss = Scan.fromTimeMajor(history, 1, false).sum();
        var inputs = List.of(x, scale);
        var one = Tensor.scalar(ScalarValue.float32(1));
        var layout = RuntimeAutograd.vjp(FunctionBody.recomputing(inputs, List.of(stream.sum())), 0, inputs, one, List.of(0)).getFirst();
        var gradient = RuntimeAutograd.vjp(FunctionBody.recomputing(inputs, List.of(loss)), 0, inputs, one, List.of(0, 1));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).function(layout, gradient.getFirst(), gradient.getLast()).inputs(inputs).compilePolymorphic()) {
            var result = session.run(List.of(HostValue.floats(Shape.of(2, 2), 1, 2, 3, 4), HostValue.floats(Shape.scalar(), 3)));
            assertArrayEquals(new float[]{1, 1, 1, 1}, result.getFirst().toFloatArray(), backend + " layout");
            assertArrayEquals(new float[]{3, 3, 3, 3}, result.get(1).toFloatArray(), backend + " samples");
            assertArrayEquals(new float[]{10}, result.getLast().toFloatArray(), backend + " shared factor");
        }
    }

    @Test void jacobianAtUsesIndependentFormalsAtAnAliasedPointWithTwoDynamicAxes() {
        var shape = Shape.ofDimensions(new DynamicDimension("rows"), new DynamicDimension("columns"));
        var x = Tensor.input(DataType.FLOAT32, shape);
        var z = Tensor.input(x.descriptor());
        var point = Tensor.input(x.descriptor());
        var output = x.mul(x).mul(z);
        var jacobians = Autograd.jacobianAt(FunctionBody.recomputing(List.of(x, z), List.of(output)), 0,
                List.of(point, point), List.of(1, 0));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).function(jacobians).inputs(point).compilePolymorphic()) {
            for (var dimensions : List.of(Shape.of(1, 2), Shape.of(2, 1))) {
                var results = session.run(List.of(HostValue.floats(dimensions, -2, 3)));
                var sizes = dimensions.toLongArray();
                var expected = Shape.of(sizes[0], sizes[1], sizes[0], sizes[1]);
                assertEquals(expected, results.getFirst().descriptor().shape(), backend);
                assertArrayEquals(new float[]{4, 0, 0, 9}, results.getFirst().toFloatArray(), backend);
                assertArrayEquals(new float[]{8, 0, 0, 18}, results.getLast().toFloatArray(), backend);
            }
            var empty = session.run(List.of(HostValue.floats(Shape.of(2, 0))));
            for (var jacobian : empty) assertEquals(Shape.of(2, 0, 2, 0), jacobian.descriptor().shape(), backend);
        }
    }

    @Test void evaluatesAnExpressionJacobianWithAnIntermediateCutAndFrozenCapture() {
        var x = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var z = Tensor.input(x.descriptor()).neg();
        var scale = Tensor.input(x.descriptor());
        var point = Tensor.input(x.descriptor());
        var target = x.mul(x).add(z.mul(ScalarValue.float32(3))).mul(scale);
        var coordinates = List.of(x, z);
        var arguments = List.of(point, point);
        var indices = List.of(1, 0);
        assertThrows(IllegalArgumentException.class,
                () -> Autograd.jacobianAt(target, coordinates, arguments, indices, Set.of(), Optional.empty()));
        var jacobians = Autograd.jacobianAt(target, coordinates, arguments, indices, Set.of(scale), Optional.empty());
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).function(jacobians).inputs(point, scale).compilePolymorphic()) {
            var result = session.run(List.of(HostValue.floats(Shape.scalar(), 2), HostValue.floats(Shape.scalar(), 5)));
            assertArrayEquals(new float[]{15}, result.getFirst().toFloatArray(), backend);
            assertArrayEquals(new float[]{20}, result.getLast().toFloatArray(), backend);
        }
    }

    @Test void reInfersSharedPointwiseAndMatmulShapesAtANewPoint() {
        var original = Tensor.input(DataType.FLOAT32, Shape.of(1, 2));
        var replacement = Tensor.input(DataType.FLOAT32, Shape.of(3, 2));
        var weights = Tensor.full(Shape.of(2, 1), ScalarValue.float32(2));
        var squares = original.mul(original);
        var bindings = Map.of(original, replacement);
        var rebound = TensorExpressions.reinfer(List.of(squares.matmul(weights)), bindings).getFirst();
        var derivative = Autograd.grad(rebound.sum(), replacement);
        assertThrows(IllegalArgumentException.class,
                () -> TensorExpressions.reinfer(List.of(squares.reshape(2)), bindings));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).function(rebound, derivative).inputs(replacement).compilePolymorphic()) {
            var output = session.run(List.of(HostValue.floats(Shape.of(3, 2), 1, 2, 3, 4, 5, 6)));
            assertEquals(Shape.of(3, 1), output.getFirst().descriptor().shape(), backend);
            assertArrayEquals(new float[]{10, 50, 122}, output.getFirst().toFloatArray(), backend);
            assertArrayEquals(new float[]{4, 8, 12, 16, 20, 24}, output.getLast().toFloatArray(), backend);
        }
    }

    @Test void reInfersConvolutionAndIndexedPoolInAClosedBranch() {
        var old = Tensor.input(DataType.FLOAT32, Shape.of(1, 1, 4));
        var point = Tensor.input(DataType.FLOAT32, Shape.of(1, 1, 5));
        var weights = Tensor.input(DataType.FLOAT32, Shape.of(1, 1, 2));
        var choose = Tensor.input(DataType.BOOL, Shape.scalar());
        var dataFormal = Tensor.input(old.descriptor());
        var weightsFormal = Tensor.input(weights.descriptor());
        var convolution = new SpatialOperation.Convolution(List.of(new SpatialOperation.ConvolutionAxis(2, 1, 0, 0, 0)),
                SpatialOperation.PoolPadding.SAME_LOWER, 1, false);
        var pool = new SpatialOperation.DescriptorPool(List.of(new SpatialOperation.PoolAxis(2, 1, 1, 0, 0)),
                SpatialOperation.PoolPadding.EXPLICIT, false, SpatialOperation.PoolReduction.MAX);
        var convolved = ConvolutionOps.convolve(dataFormal, weightsFormal, null, convolution);
        var pooled = PoolingOps.maxPoolWithIndices(convolved, pool, false);
        var branch = FunctionBody.recomputing(List.of(dataFormal, weightsFormal), List.of(pooled.values(), pooled.indices()));
        var roots = RuntimeControlOps.conditional(choose, List.of(old, weights), branch, branch);
        var rebound = TensorExpressions.reinfer(roots, Map.of(old, point));
        var derivative = Autograd.grad(rebound.getFirst().sum(), point);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).function(rebound.getFirst(), rebound.get(1), derivative)
                        .inputs(choose, point, weights).compilePolymorphic()) {
            var outputs = session.run(List.of(predicate(true),
                    HostValue.floats(Shape.of(1, 1, 5), 5, 6, 7, 8, 9), HostValue.floats(Shape.of(1, 1, 2), 2, 3)));
            assertArrayEquals(new float[]{33, 43}, outputs.getFirst().toFloatArray(), backend);
            assertArrayEquals(new long[]{1, 2}, outputs.get(1).toLongArray(), backend);
            assertArrayEquals(new float[]{0, 2, 3, 2, 3}, outputs.getLast().toFloatArray(), backend);
        }
    }

    @Test void reInfersARecordedRandomBranchAtAnotherRankWithoutReusingOldPrimalPorts() {
        var old = Tensor.input(DataType.FLOAT32, Shape.of(2));
        var point = Tensor.input(DataType.FLOAT32, Shape.of(1, 2));
        var choose = Tensor.input(DataType.BOOL, Shape.scalar());
        var cursor = Tensor.input(DataType.INT64, Shape.of(2));
        var yes = Tensor.input(old.descriptor());
        var no = Tensor.input(old.descriptor());
        var yesCursor = Tensor.input(cursor.descriptor());
        var noCursor = Tensor.input(cursor.descriptor());
        var draw = RandomOps.draw(yes.descriptor().shape(), DataType.FLOAT32, false, 2, 3, Optional.empty(),
                yes, GraphRngState.fromTensor(yesCursor));
        var whenTrue = FunctionBody.recomputing(List.of(yes, yesCursor),
                List.of(yes.mul(draw.output()), draw.nextState().tensor()));
        var whenFalse = FunctionBody.recomputing(List.of(no, noCursor), List.of(no.neg(), noCursor));
        var oldOutput = RuntimeControlOps.conditional(choose, List.of(old, cursor), whenTrue, whenFalse).getFirst();
        var oldPorts = RuntimeControlOps.primalResults(oldOutput);
        var ports = TensorExpressions.reinfer(oldPorts, Map.of(old, point));
        assertEquals(3, ports.size());
        assertEquals(point.descriptor(), ports.getFirst().descriptor());
        var rebound = RuntimeControlOps.primalResults(ports.getFirst());
        for (int i = 0; i < ports.size(); i++) assertSame(rebound.get(i), ports.get(i));

        var savedOutput = Tensor.input(ports.getFirst().descriptor());
        var savedSample = Tensor.input(ports.getLast().descriptor());
        assertThrows(IllegalArgumentException.class, () -> TensorExpressions.reinfer(oldPorts,
                Map.of(old, point, oldPorts.getLast(), Tensor.input(oldPorts.getLast().descriptor()))));
        var embedded = RuntimeControlOps.conditional(choose, List.of(old, cursor), whenTrue,
                FunctionBody.recomputing(List.of(no, noCursor), List.of(no.reshape(2, 1), noCursor))).getFirst();
        assertThrows(IllegalArgumentException.class, () -> TensorExpressions.reinfer(List.of(embedded), Map.of(old, point)));

        var objective = FunctionBody.recomputing(List.of(choose, point, cursor), List.of(ports.getFirst()));
        var jacobian = RuntimeAutograd.jacobianFromRecorded(objective, 0, List.of(1),
                Map.of(ports.getFirst(), savedOutput, ports.getLast(), savedSample)).getFirst();
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var forward = Execution.on(runtime).function(ports).inputs(choose, point, cursor).compilePolymorphic();
                var backward = Execution.on(runtime).function(jacobian)
                        .inputs(choose, point, savedOutput, savedSample).compilePolymorphic()) {
            var data = HostValue.floats(Shape.of(1, 2), 5, -7);
            var selected = predicate(true);
            var result = forward.run(List.of(selected, data, HostValue.longs(Shape.of(2), 17, 8)));
            var sample = result.getLast().toFloatArray();
            assertEquals(Shape.of(1, 2), result.getLast().descriptor().shape(), backend);
            assertArrayEquals(new long[]{17, 10}, result.get(1).toLongArray(), backend);
            assertArrayEquals(new float[]{5 * sample[0], -7 * sample[1]}, result.getFirst().toFloatArray(), 0, backend);
            var derivative = backward.run(List.of(selected, data, result.getFirst(), result.getLast())).getFirst();
            assertEquals(Shape.of(1, 2, 1, 2), derivative.descriptor().shape(), backend);
            assertArrayEquals(new float[]{sample[0], 0, 0, sample[1]}, derivative.toFloatArray(), 0, backend);
        }
    }

    @Test void zipMapProjectionDifferentiatesTheSelectedRowWithRuntimeRanks() {
        var scores = Tensor.input(DataType.FLOAT32, Shape.unranked());
        var position = Tensor.input(DataType.INT64, Shape.unranked());
        var columns = Tensor.iota(Shape.of(2), 0, DataType.INT64).flip(0);
        var output = StructuredAdjoints.projectZipMap(scores, position, columns, -1, false, false);
        var seed = Tensor.input(output.descriptor());
        var gradient = Autograd.vjp(output, seed).get(scores);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).function(output, gradient).inputs(scores, position, seed).compilePolymorphic()) {
            var cotangent = HostValue.floats(Shape.of(2), 13, 17);
            var vector = HostValue.floats(Shape.of(2), 5, 7);
            var row = session.run(List.of(vector, HostValue.longs(Shape.of(1), -1), cotangent));
            assertArrayEquals(new float[]{7, 5}, row.getFirst().toFloatArray(), backend);
            assertArrayEquals(new float[]{17, 13}, row.getLast().toFloatArray(), backend);
            var matrix = HostValue.floats(Shape.of(2, 2), 1, 3, 19, 23);
            var batched = session.run(List.of(matrix, HostValue.longs(Shape.scalar(), 1), cotangent));
            assertArrayEquals(new float[]{23, 19}, batched.getFirst().toFloatArray(), backend);
            assertEquals(matrix.descriptor(), batched.getLast().descriptor(), backend);
            assertArrayEquals(new float[]{0, 0, 17, 13}, batched.getLast().toFloatArray(), backend);
            assertThrows(IllegalArgumentException.class, () -> session.run(
                    List.of(matrix, HostValue.longs(Shape.of(1, 1), 0), cotangent)), backend);
        }
    }

    private static Tensor sumLanes(Tensor value) {
        return RuntimeShapeOps.reshape(value, RuntimeAutograd.elements(value).expandDims(0), true).sum(0);
    }

    private static float[] dropoutDiagonal(HostValue history, int count) {
        var masks = history.toByteArray();
        var diagonal = new float[16];
        for (int lane = 0; lane < 4; lane++) {
            float scale = 1;
            for (int step = 0; step < count; step++) scale *= 2 * masks[4 * step + lane];
            diagonal[lane * 5] = scale;
        }
        return diagonal;
    }

    @Test void historyPullbackUsesAnUnpublishedCarryOnBothCpus() {
        var steps = Tensor.input(DataType.INT64, Shape.scalar());
        var vector = Shape.of(2);
        var input = Tensor.input(DataType.FLOAT32, vector);
        var index = Tensor.input(steps.descriptor());
        var predicate = Tensor.input(DataType.BOOL, Shape.scalar());
        var carry = Tensor.input(input.descriptor());
        var next = carry.mul(ScalarValue.float32(2));
        var step = FunctionBody.recomputing(List.of(index, predicate, carry), List.of(predicate, next, next));
        var history = RuntimeControlOps.loop(steps, Tensor.scalar(ScalarValue.bool(true)), List.of(input),
                List.of(), step, true, false).getLast();
        var operands = List.of(steps, input);
        var body = FunctionBody.recomputing(operands, List.of(history));
        var seed = Tensor.input(history.descriptor());
        var gradient = RuntimeAutograd.vjp(body, 0, operands, seed, List.of(1)).getFirst();
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var function = Execution.on(runtime).function(gradient).inputs(steps, input, seed).compilePolymorphic()) {
                var result = function.run(List.of(HostValue.longs(Shape.scalar(), 2), HostValue.floats(vector, 2, 7),
                        HostValue.floats(Shape.of(2, 2), 1, 2, 3, 4))).getFirst();
                assertEquals(vector, result.descriptor().shape(), provider);
                assertArrayEquals(new float[]{14, 20}, result.toFloatArray(), 0, provider);
            }
        }
    }

    @Test void hiddenSamplesUseTheExecutedUniformNormalAndParameterizedDrawsOnBothCpus() {
        var scalar = Shape.scalar();
        var stateShape = Shape.of(2);
        var steps = Tensor.input(DataType.INT64, scalar);
        var input = Tensor.input(DataType.FLOAT32, scalar);
        var initial = Tensor.input(DataType.INT64, stateShape);
        var step = Tensor.input(steps.descriptor());
        var go = Tensor.input(DataType.BOOL, scalar);
        var carry = Tensor.input(input.descriptor());
        var state = Tensor.input(initial.descriptor());
        var uniform = RandomOps.uniform(scalar, DataType.FLOAT32, GraphRngState.fromTensor(state));
        var normal = RandomOps.normal(scalar, DataType.FLOAT32, uniform.nextState());
        var shifted = RandomOps.draw(scalar, DataType.FLOAT32, false, 2, 3, Optional.of(11f), null, normal.nextState());
        var next = carry.mul(uniform.output().add(normal.output()).add(shifted.output()));
        var body = FunctionBody.recomputing(List.of(step, go, carry, state), List.of(go, next, shifted.nextState().tensor()));
        var loop = RuntimeControlOps.loop(steps, Tensor.scalar(ScalarValue.bool(true)), List.of(input, initial),
                List.of(), body, true, false);
        var root = loop.getFirst();
        var vjp = Autograd.vjp(root, Tensor.scalar(ScalarValue.float32(-3))).get(input);
        var jacobian = Autograd.jacobian(root, List.of(input), Set.of()).getFirst();
        for (var backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var function = Execution.on(runtime).function(root, loop.getLast(), vjp, jacobian)
                         .inputs(steps, input, initial).compilePolymorphic()) {
                for (int count : new int[]{0, 2}) {
                    var outputs = function.run(List.of(HostValue.longs(scalar, count), HostValue.floats(scalar, 4),
                            HostValue.longs(stateShape, 23, 8)));
                    var multiplier = outputs.getFirst().toFloatArray()[0] / 4;
                    if (count == 0) assertEquals(1f, multiplier, 0, backend);
                    assertArrayEquals(new long[]{23, 8 + 4L * count}, outputs.get(1).toLongArray(), backend);
                    assertArrayEquals(new float[]{-3 * multiplier}, outputs.get(2).toFloatArray(), 1e-5f, backend);
                    assertArrayEquals(new float[]{multiplier}, outputs.get(3).toFloatArray(), 1e-5f, backend);
                }
            }
        }
    }

    @Test void symbolicMaskedScanPullbackReplaysOnlyValidPrefixLanes() {
        var stream = Tensor.input(DataType.FLOAT32,
                Shape.ofDimensions(new DynamicDimension("time"), new StaticDimension(2), new StaticDimension(3)));
        var lengths = Tensor.input(DataType.INT64, Shape.of(3));
        var step = Tensor.input(DataType.FLOAT32, Shape.of(2, 3));
        var body = new ScanBody(List.of(), List.of(step), List.of(), List.of(), List.of(step.mul(step).permute(1, 0)));
        var scan = Scan.apply(List.of(), List.of(stream), List.of(), lengths, 0, List.of(OptionalInt.of(1)), body, true);
        var gradient = Autograd.vjp(scan.outputs().getFirst().sum(), Tensor.scalar(ScalarValue.float32(1))).get(stream);
        var nan = Float.NaN;
        var values = HostValue.floats(Shape.of(2, 2, 3), nan, 2, 3, nan, 4, 5, nan, 6, nan, nan, 7, nan);
        var empty = HostValue.floats(Shape.of(0, 2, 3));
        for (var backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var function = Execution.on(runtime).function(gradient).inputs(stream, lengths).compilePolymorphic()) {
                var full = function.run(List.of(values, HostValue.longs(Shape.of(3), 0, 2, 1))).getFirst();
                assertArrayEquals(new float[]{0, 4, 6, 0, 8, 10, 0, 12, 0, 0, 14, 0}, full.toFloatArray(), backend);
                assertEquals(empty.descriptor(),
                        function.run(List.of(empty, HostValue.longs(Shape.of(3), 0, 0, 0))).getFirst().descriptor(), backend);
                assertThrows(IllegalArgumentException.class,
                        () -> function.run(List.of(empty, HostValue.longs(Shape.of(3), 0, 0, 1))), backend);
            }
        }
    }

    @Test void aRecordedFixedScanUsesSavedDropoutMasksWithoutACursorForBackward() {
        var stream = Tensor.input(DataType.FLOAT32,
                Shape.ofDimensions(new DynamicDimension("time"), new StaticDimension(2)));
        var cursor = Tensor.input(DataType.INT64, Shape.of(2));
        var state = Tensor.input(cursor.descriptor());
        var sample = Tensor.input(DataType.FLOAT32, Shape.of(2));
        var draw = RandomOps.dropoutWithMode(sample, Tensor.scalar(ScalarValue.float32(.5f)),
                Tensor.scalar(ScalarValue.bool(true)), GraphRngState.fromTensor(state), Optional.of(71L));
        var body = new ScanBody(List.of(state), List.of(sample), List.of(), List.of(draw.nextState().tensor()), List.of(draw.output()));
        var scan = Scan.apply(List.of(cursor), List.of(stream), List.of(), body, false);
        var output = scan.outputs().getFirst();
        var mask = scan.residuals().get(body.retainedValues().indexOf(draw.mask()));
        var exposed = new ArrayList<>(scan.finalCarry());
        exposed.addAll(scan.outputs());
        exposed.addAll(scan.residuals());
        var objective = FunctionBody.recomputing(List.of(stream, cursor), List.of(output.mul(output).sum()));
        var saved = new IdentityHashMap<Tensor, Tensor>();
        var backwardInputs = new ArrayList<>(List.of(stream));
        for (var value : exposed) {
            var observation = Tensor.input(value.descriptor());
            saved.put(value, observation);
            backwardInputs.add(observation);
        }
        java.util.function.IntFunction<Shape> runtimeShape = rank -> rank < 0 ? Shape.unranked()
                : Shape.ofDimensions(IntStream.range(0, rank).mapToObj(i -> DimensionExpressions.unknown(0, Optional.empty()))
                        .toArray(Dimension[]::new));
        var gradient = RuntimeAutograd.jacobianFromRecorded(objective, 0, List.of(0), saved, ignored -> -1, runtimeShape).getFirst();
        var incomplete = new IdentityHashMap<>(saved);
        incomplete.remove(mask);
        assertTrue(assertThrows(IllegalArgumentException.class, () -> RuntimeAutograd.jacobianFromRecorded(
                objective, 0, List.of(0), incomplete, ignored -> -1, runtimeShape)).getMessage().contains("stochastic Scan"));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var forward = Execution.on(runtime).function(exposed).inputs(stream, cursor).compilePolymorphic();
                var backward = Execution.on(runtime).function(gradient).inputs(backwardInputs).compilePolymorphic()) {
            for (var data : List.of(HostValue.floats(Shape.of(2, 2), 2, -3, 5, -7), HostValue.floats(Shape.of(0, 2)))) {
                var results = forward.run(List.of(data, HostValue.longs(Shape.of(2), 29, 19)));
                var maskLanes = results.get(exposed.indexOf(mask)).toByteArray();
                var expected = data.toFloatArray();
                for (int i = 0; i < expected.length; i++) expected[i] = maskLanes[i] != 0 ? 8 * expected[i] : 0;
                assertArrayEquals(new long[]{29, 19 + expected.length}, results.getFirst().toLongArray(), backend);
                var observations = new ArrayList<>(List.of(data));
                observations.addAll(results);
                for (int call = 0; call < 2; call++) {
                    var actual = backward.run(observations).getFirst();
                    assertEquals(data.descriptor(), actual.descriptor(), backend);
                    assertArrayEquals(expected, actual.toFloatArray(), 0, backend);
                }
            }
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void differentiatesARecordedStochasticPrimalInAKernelWithoutACursorInput(boolean conditional) {
        var x = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("lanes")));
        var state = Tensor.input(DataType.INT64, Shape.of(2));
        var mode = Tensor.input(DataType.BOOL, Shape.scalar());
        var ratio = Tensor.scalar(ScalarValue.float32(.5f));
        List<Tensor> semantic;
        if (conditional) {
            var trueValue = Tensor.input(x.descriptor());
            var trueState = Tensor.input(state.descriptor());
            var falseValue = Tensor.input(x.descriptor());
            var falseState = Tensor.input(state.descriptor());
            var drop = RandomOps.dropoutWithMode(trueValue, ratio, Tensor.scalar(ScalarValue.bool(true)),
                    GraphRngState.fromTensor(trueState), Optional.empty());
            var all = Tensor.full(falseValue.descriptor().shape(), ScalarValue.bool(true));
            semantic = RuntimeControlOps.conditional(mode, List.of(x, state), FunctionBody.recomputing(List.of(trueValue, trueState),
                    List.of(drop.output(), drop.mask(), drop.nextState().tensor())),
                    FunctionBody.recomputing(List.of(falseValue, falseState), List.of(falseValue, all, falseState)));
        } else {
            var drop = RandomOps.dropoutWithMode(x, ratio, mode, GraphRngState.fromTensor(state), Optional.empty());
            semantic = List.of(drop.output(), drop.mask(), drop.nextState().tensor());
        }
        var exposed = conditional ? RuntimeControlOps.primalResults(semantic.getFirst()) : semantic;
        var root = semantic.getFirst().mul(semantic.getFirst()).sum();
        var body = FunctionBody.recomputing(List.of(x, mode, state), List.of(root));
        var recorded = new IdentityHashMap<Tensor, Tensor>();
        var backwardFormals = new ArrayList<>(List.of(x, mode));
        for (int i = 0; i < exposed.size(); i++) {
            if (i == 2) continue; // Neither view of the cursor is available to the pullback.
            var value = exposed.get(i);
            var observation = Tensor.input(value.descriptor());
            recorded.put(value, observation);
            backwardFormals.add(observation);
        }
        var gradient = RuntimeAutograd.jacobianFromRecorded(body, 0, List.of(0),
                recorded, ignored -> -1,
                rank -> rank < 0 ? Shape.unranked() : Shape.ofDimensions(IntStream.range(0, rank)
                        .mapToObj(i -> DimensionExpressions.unknown(0, Optional.empty())).toArray(Dimension[]::new)))
                .getFirst();
        for (var backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var forward = Execution.on(runtime).function(exposed)
                         .inputs(x, mode, state).compilePolymorphic();
                 var backward = Execution.on(runtime).function(gradient).inputs(backwardFormals).compilePolymorphic()) {
                var values = HostValue.floats(Shape.of(4), 2, -3, 5, 7);
                for (boolean active : List.of(true, false)) {
                    var start = 113L;
                    var flag = predicate(active);
                    var saved = forward.run(List.of(values, flag, HostValue.longs(Shape.of(2), 29, start)));
                    var expected = values.toFloatArray();
                    var keep = saved.get(1).toByteArray();
                    for (int i = 0; i < expected.length; i++) expected[i] =
                            active ? (keep[i] == 0 ? 0 : 8 * expected[i]) : 2 * expected[i];
                    var arguments = new ArrayList<>(List.of(values, flag));
                    arguments.addAll(saved.subList(0, 2));
                    arguments.addAll(saved.subList(3, saved.size()));
                    var actual = backward.run(arguments).getFirst();
                    assertArrayEquals(expected, actual.toFloatArray(), backend);
                    assertArrayEquals(new long[]{29, start + (active ? 4 : 0)}, saved.get(2).toLongArray(), backend);
                }
            }
        }
    }

    private static HostValue predicate(boolean value) {
        return HostValue.copyOf(new TensorDescriptor(DataType.BOOL, Shape.scalar()), new byte[]{(byte) (value ? 1 : 0)});
    }
}
