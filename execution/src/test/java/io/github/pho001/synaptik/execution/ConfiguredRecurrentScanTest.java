package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.ConfiguredRecurrentScan;
import io.github.pho001.synaptik.tensor.ConfiguredRecurrentScan.*;
import io.github.pho001.synaptik.tensor.RecurrentActivation;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.lang.foreign.ValueLayout;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.junit.jupiter.api.Test;

import static io.github.pho001.synaptik.tensor.RecurrentActivation.Kind.AFFINE;
import static org.junit.jupiter.api.Assertions.*;

class ConfiguredRecurrentScanTest {
    private static final List<String> CPU = List.of("xla", "iree");
    private static final float INF = Float.POSITIVE_INFINITY;
    private static final RecurrentActivation IDENTITY = new RecurrentActivation(AFFINE, 1, 0);

    @Test void symbolicBatchMajorBidirectionalRnnAlignsHistoriesAndRetainsEmptyPrefixes() {
        var batch = new DynamicDimension("B");
        var time = new DynamicDimension("T");
        var feature = new DynamicDimension("F");
        var x = Tensor.input(DataType.FLOAT64, Shape.ofDimensions(batch, time, feature));
        var initial = Tensor.input(DataType.FLOAT64, Shape.ofDimensions(batch, new StaticDimension(2), new StaticDimension(1)));
        var lengths = Tensor.input(DataType.INT64, Shape.ofDimensions(batch));
        var w = Tensor.input(DataType.FLOAT64, Shape.ofDimensions(new StaticDimension(2), new StaticDimension(1), feature));
        var r = input(2, 1, 1);
        var result = ConfiguredRecurrentScan.apply(x, lengths, initial, null, new Weights(w, r, null, null, null),
                new Options(Layout.BATCH_MAJOR, Direction.BIDIRECTIONAL,
                        List.of(new Rnn(new RecurrentActivation(AFFINE, 1, 1)), new Rnn(new RecurrentActivation(AFFINE, 1, -1))),
                        INF, Set.of(Output.SEQUENCE, Output.FINAL_HIDDEN)));
        assertNull(result.finalCell());
        var wArg = doubles(Shape.of(2, 1, 1), 2, 3);
        var rArg = doubles(Shape.of(2, 1, 1), 1, -1);
        var hArg = doubles(Shape.of(3, 2, 1), 5, 7, 15, 17, 25, 27);
        var nan = Double.NaN;
        var nonempty = doubles(Shape.of(3, 3, 1), nan, nan, nan, 1, 2, nan, 3, 4, 5);
        var empty = doubles(Shape.of(3, 0, 1));
        for (var provider : CPU) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var function = Execution.on(runtime).function(result.sequence(), result.finalHidden())
                         .inputs(x, lengths, initial, w, r).compilePolymorphic()) {
                var actual = function.run(List.of(nonempty, lengths(0, 2, 3), hArg, wArg, rArg));
                assertValue(actual.getFirst(), Shape.of(3, 3, 2, 1),
                        0, 0, 0, 0, 0, 0, 18, 14, 23, -12, 0, 0, 32, -16, 41, 24, 52, -13);
                assertValue(actual.getLast(), Shape.of(3, 2, 1), 5, 7, 23, 14, 52, -16);
                var noTime = function.run(List.of(empty, lengths(0, 0, 0), hArg, wArg, rArg));
                assertValue(noTime.getFirst(), Shape.of(3, 0, 2, 1));
                assertValue(noTime.getLast(), Shape.of(3, 2, 1), 5, 7, 15, 17, 25, 27);
                for (int bad : new int[]{-1, 4}) {
                    assertThrows(IllegalArgumentException.class,
                            () -> function.run(List.of(nonempty, lengths(0, bad, 3), hArg, wArg, rArg)));
                }
                assertThrows(IllegalArgumentException.class,
                        () -> function.run(List.of(empty, lengths(0, 1, 0), hArg, wArg, rArg)));
            }
        }
    }

    @Test void reverseRnnPullbackIgnoresNanPaddingAndDifferentiatesRetainedInitialState() {
        var x = input(3, 2, 1);
        var initial = input(1, 2, 1);
        var w = input(1, 1, 1);
        var r = input(1, 1, 1);
        var lengths = Tensor.input(DataType.INT64, Shape.of(2));
        var result = ConfiguredRecurrentScan.apply(x, lengths, initial, null, new Weights(w, r, null, null, null),
                new Options(Layout.TIME_MAJOR, Direction.REVERSE, List.of(new Rnn(IDENTITY)), INF,
                        Set.of(Output.SEQUENCE, Output.FINAL_HIDDEN)));
        var nan = Double.NaN;
        var bindings = Map.of(x, data(x, 1, nan, 2, nan, nan, nan), initial, data(initial, 3, 7),
                w, data(w, 2), r, data(r, .5), lengths, lengths(2, 0));
        for (var provider : CPU) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var execution = Execution.on(runtime);
                var actual = execution.backward(result.sequence().sum().add(result.finalHidden().sum()),
                        List.of(x, initial, w, r), bindings);
                assertValue(actual.objective(), Shape.scalar(), 22);
                assertValue(actual.gradients().get(0), Shape.of(3, 2, 1), 4, 0, 4, 0, 0, 0);
                assertValue(actual.gradients().get(1), Shape.of(1, 2, 1), 1, 1);
                assertValue(actual.gradients().get(2), Shape.of(1, 1, 1), 6);
                assertValue(actual.gradients().get(3), Shape.of(1, 1, 1), 17);
            }
        }
    }

    @Test void gruResetModesPlaceRecurrentBiasAndDifferentiateTerminalOutputOnly() {
        var x = input(1, 1, 1);
        var initial = input(1, 1, 2);
        var w = input(1, 6, 1);
        var r = input(1, 6, 2);
        var rb = input(1, 6);
        var weights = new Weights(w, r, null, rb, null);
        var packed = new PackedWeights(swapGruGates(w), swapGruGates(r),
                Tensor.concat(1, Tensor.full(Shape.of(1, 6), ScalarValue.float64(0)), swapGruGates(rb)),
                null, 2, List.of(1, 0, 2), List.of());
        var bindings = Map.of(x, data(x, 1), initial, data(initial, 2, 4),
                w, data(w, .5, .75, .25, .5, 1, 2), r, data(r, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0),
                rb, data(rb, 0, 0, 0, 0, 2, -1));
        for (var provider : CPU) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var execution = Execution.on(runtime);
                for (var mode : ResetMode.values()) {
                    boolean before = mode == ResetMode.BEFORE_LINEAR;
                    var options = new Options(Layout.TIME_MAJOR, Direction.FORWARD, List.of(new Gru(IDENTITY, IDENTITY, mode)),
                            INF, Set.of(Output.FINAL_HIDDEN));
                    for (var result : List.of(ConfiguredRecurrentScan.apply(x, null, initial, null, weights, options),
                            ConfiguredRecurrentScan.applyPacked(x, null, initial, null, packed, options))) {
                        assertNull(result.sequence());
                        assertNull(result.finalCell());
                        assertValue(execution.compute(List.of(result.finalHidden()), bindings).getFirst(), Shape.of(1, 1, 2),
                                before ? new double[]{5, 3} : new double[]{3.5, 3.375});
                        var derivative = execution.backward(result.finalHidden().sum(), List.of(x, initial, rb), bindings).gradients();
                        assertValue(derivative.get(0), Shape.of(1, 1, 1), 4.5);
                        assertValue(derivative.get(1), Shape.of(1, 1, 2), before ? new double[]{.5, 1.0625} : new double[]{.625, .875});
                        assertValue(derivative.get(2), Shape.of(1, 6), before ? new double[]{1, 3, -4, 2, .75, .5}
                                : new double[]{4.5, .5, -2, 1.25, .375, .375});
                    }
                }
            }
        }
    }

    @Test void lstmDifferentiatesPeepholesAndCouplingWithoutClippingCellOutputActivation() {
        var x = input(1, 1, 1);
        var initialC = input(1, 1, 1);
        var w = input(1, 4, 1);
        var r = input(1, 4, 1);
        var p = input(1, 3);
        var weights = new Weights(w, r, null, null, p);
        var bindings = Map.of(x, data(x, 1), initialC, data(initialC, 1), w, data(w, .125, .25, 2, -.25),
                r, data(r, 0, 0, 0, 0), p, data(p, .25, -.25, .5));
        for (var provider : CPU) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var execution = Execution.on(runtime);
                for (boolean coupled : new boolean[]{false, true}) {
                    var result = ConfiguredRecurrentScan.apply(x, null, null, initialC, weights,
                            new Options(Layout.TIME_MAJOR, Direction.FORWARD,
                                    List.of(new Lstm(IDENTITY, IDENTITY, new RecurrentActivation(AFFINE, 2, 1), coupled)),
                                    .5f, Set.of(Output.FINAL_HIDDEN, Output.FINAL_CELL)));
                    assertNull(result.sequence());
                    var actual = execution.compute(List.of(result.finalHidden(), result.finalCell()), bindings);
                    assertValue(actual.getFirst(), Shape.of(1, 1, 1), coupled ? .41015625 : -.21484375);
                    assertValue(actual.getLast(), Shape.of(1, 1, 1), coupled ? .8125 : .1875);
                    var derivative = execution.backward(result.finalHidden().sum().add(result.finalCell().sum()),
                            List.of(x, initialC, p), bindings).gradients();
                    assertValue(derivative.get(0), Shape.of(1, 1, 1), coupled ? -.8203125 : .0859375);
                    assertValue(derivative.get(1), Shape.of(1, 1, 1), coupled ? 1.3125 : -.171875);
                    assertValue(derivative.get(2), Shape.of(1, 3), coupled ? new double[]{-1.3125, 0, 2.1328125}
                            : new double[]{.6875, 1.375, .2578125});
                }
            }
        }
    }

    @Test void narrowStorageRoundsOnlyPublishedValuesAndPreservesUntouchedBits() {
        for (var provider : CPU) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var execution = Execution.on(runtime);
                for (var type : List.of(DataType.FLOAT16, DataType.BFLOAT16)) {
                    boolean half = type == DataType.FLOAT16;
                    float beta = half ? 0x1p-12f : 0x1p-10f;
                    var x = Tensor.full(Shape.of(5, 2, 1), ScalarValue.zero(type));
                    var w = Tensor.full(Shape.of(1, 1, 1), ScalarValue.zero(type));
                    var r = Tensor.full(Shape.of(1, 1, 1), ScalarValue.one(type));
                    var lengths = Tensor.input(DataType.INT64, Shape.of(2));
                    var initial = Tensor.input(type, Shape.of(1, 2, 1));
                    var result = ConfiguredRecurrentScan.apply(x, lengths, initial, null, new Weights(w, r, null, null, null),
                            new Options(Layout.TIME_MAJOR, Direction.REVERSE, List.of(new Rnn(new RecurrentActivation(AFFINE, 1, beta))),
                                    INF, Set.of(Output.FINAL_HIDDEN)));
                    var hArg = HostValue.fromNestedArray(type, new float[][][] {{{1}, {-0.0f}}});
                    var actual = execution.compute(List.of(result.finalHidden()), Map.of(initial, hArg, lengths, lengths(5, 0))).getFirst();
                    assertEquals(initial.descriptor(), actual.descriptor());
                    assertArrayEquals(new short[]{(short) (half ? 0x3c01 : 0x3f81), (short) 0x8000},
                            actual.data().toArray(ValueLayout.JAVA_SHORT_UNALIGNED));
                }
            }
        }
    }

    @Test void staticallyEmptyTimeChecksLengthsEvenWhenOnlyAnEmptyHistoryIsRequested() {
        var x = input(0, 1, 1);
        var lengths = Tensor.input(DataType.INT64, Shape.of(1));
        var initial = input(1, 1, 1);
        var weight = Tensor.full(Shape.of(1, 1, 1), ScalarValue.float64(1));
        var weights = new Weights(weight, weight, null, null, null);
        var cells = List.of(new Rnn(IDENTITY));
        var sequence = ConfiguredRecurrentScan.apply(x, lengths, initial, null, weights,
                new Options(Layout.TIME_MAJOR, Direction.FORWARD, cells, INF, Set.of(Output.SEQUENCE)));
        assertNull(sequence.finalHidden());
        var retained = ConfiguredRecurrentScan.apply(x, lengths, initial, null, weights,
                new Options(Layout.TIME_MAJOR, Direction.FORWARD, cells, INF, Set.of(Output.FINAL_HIDDEN)));
        var zeroed = ConfiguredRecurrentScan.apply(x, lengths, initial, null, weights,
                new Options(Layout.TIME_MAJOR, Direction.FORWARD, cells, INF, Set.of(Output.FINAL_HIDDEN), EmptyPrefix.ZERO));
        for (var provider : CPU) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var execution = Execution.on(runtime);
                var actual = execution.compute(List.of(sequence.sequence(), retained.finalHidden(), zeroed.finalHidden()),
                        Map.of(lengths, lengths(0), initial, data(initial, 9)));
                assertValue(actual.get(0), Shape.of(0, 1, 1, 1));
                assertValue(actual.get(1), Shape.of(1, 1, 1), 9);
                assertValue(actual.get(2), Shape.of(1, 1, 1), 0);
                assertThrows(IllegalArgumentException.class,
                        () -> execution.compute(List.of(sequence.sequence()), Map.of(lengths, lengths(1))));
            }
        }
    }

    private static Tensor swapGruGates(Tensor value) {
        return Tensor.concat(1, value.sliceAxis(1, 2, 4), value.sliceAxis(1, 0, 2), value.sliceAxis(1, 4, 6));
    }

    private static Tensor input(long... shape) { return Tensor.input(DataType.FLOAT64, Shape.of(shape)); }
    private static HostValue lengths(long... lengths) { return HostValue.longs(Shape.of(lengths.length), lengths); }
    private static HostValue doubles(Shape shape, double... values) { return HostValue.doubles(shape, values); }
    private static HostValue data(Tensor tensor, double... values) { return doubles(tensor.descriptor().shape(), values); }

    private static void assertValue(HostValue value, Shape shape, double... expected) {
        assertEquals(shape, value.descriptor().shape());
        assertArrayEquals(expected, value.toDoubleArray(), 1e-12);
    }
}
