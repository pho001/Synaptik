package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.capture.GradientRequest;
import io.github.pho001.synaptik.tensor.RecurrentScan;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.*;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.RecurrentDirection;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class NativeRecurrentLoweringTest {
    private static final int TIME = 3, BATCH = 3, FEATURES = 3, WIDTH = 2;
    private static final long[] LENGTHS = {2, 1, 0};


    @Test
    void packedBiasedAndUnbiasedFamiliesHaveMaskedDirectionAlignedValuesAndDerivatives() {
        for (int gates : List.of(1, 3, 4)) for (boolean biased : List.of(false, true)) {
            for (RecurrentDirection direction : RecurrentDirection.values()) {
                checkValuesAndDerivatives(fixture(DataType.FLOAT64, gates, biased, direction), true);
            }
        }
    }

    @Test
    void everyFloatingDtypeKeepsPackedGatesAndMaskedGradients() {
        for (DataType type : DataType.values()) {
            if (!type.isFloating() || type == DataType.FLOAT64) continue;
            for (int gates : List.of(1, 3, 4)) {
                checkValuesAndDerivatives(fixture(type, gates, true, RecurrentDirection.REVERSE), false);
            }
        }
    }

    private static void checkValuesAndDerivatives(Fixture fixture, boolean tight) {
        var targets = new ArrayList<>(fixture.inputs());
        targets.remove(1);
        Tensor loss = fixture.outputs().getFirst().sum().add(fixture.outputs().get(1).sum().mul(scalar(2, fixture.type())));
        if (fixture.gates() == 4) loss = loss.sub(fixture.outputs().get(2).sum());
        var module = lower(CaptureRequest.withGradients(fixture.outputs(), loss, targets).withInputs(fixture.inputs()));
        if (fixture.type() == DataType.FLOAT32 && fixture.gates() > 1) {
            String packed = "tensor<" + BATCH + "x" + fixture.gates() * WIDTH;
            String gate = "tensor<" + BATCH + "x" + WIDTH;
            assertTrue(module.text().lines().anyMatch(line -> line.contains("\"stablehlo.slice\"")
                    && line.contains(packed + "xf32>) -> (" + gate + "xf32>)")));
            assertFalse(module.text().lines().anyMatch(line -> line.contains("\"stablehlo.slice\"")
                    && line.contains(packed + "xi32>) -> (" + gate + "xi32>)")),
                    "The saved GRU candidate and the other arithmetic-only gates should not require bitcasts");
        }
        var result = NativeExecution.execute(module, fixture.arguments());
        var expected = reference(fixture);
        double absolute = switch (fixture.type()) {
            case FLOAT64 -> 2e-12;
            case FLOAT32 -> 3e-6;
            case FLOAT16 -> .001;
            case BFLOAT16 -> .005;
            case FLOAT8_E4M3 -> .015;
            default -> .03;
        };
        double relative = switch (fixture.type()) {
            case FLOAT64 -> 0;
            case FLOAT32 -> 1e-5;
            case FLOAT16 -> .005;
            case BFLOAT16 -> .03;
            default -> .15;
        };
        for (int i = 0; i < expected.size(); i++) {
            assertClose(expected.get(i), decode(fixture.type(), result.get(module.forwardResults().get(i))), absolute, 0);
        }
        int target = 0;
        for (int slot = 0; slot < fixture.inputs().size(); slot++) {
            if (slot == 1) continue;
            double[] values = fixture.values().get(slot), derivative = new double[values.length];
            for (int j = 0; j < values.length; j++) {
                if (Double.isNaN(values[j])) continue; // Padding is never visited by the reference.
                double original = values[j], epsilon = 1e-6;
                values[j] = original + epsilon;
                double above = referenceLoss(fixture);
                values[j] = original - epsilon;
                double below = referenceLoss(fixture);
                values[j] = original;
                derivative[j] = (above - below) / (2 * epsilon);
            }
            double[] actual = decode(fixture.type(), result.get(module.gradients().get(target++).resultIndex()));
            assertClose(derivative, actual, tight ? 3e-8 : absolute, relative);
            if (slot == 0) {
                for (int t = 0; t < TIME; t++) for (int b = 0; b < BATCH; b++) {
                    if (t < LENGTHS[b]) continue;
                    for (int f = 0; f < FEATURES; f++) assertEquals(0, actual[(t * BATCH + b) * FEATURES + f]);
                }
            }
        }
    }

    @Test
    void rnnWeightGradientsHaveNumericallyCorrectMixedDerivatives() {
        for (RecurrentDirection direction : RecurrentDirection.values()) {
            var fixture = fixture(DataType.FLOAT64, 1, false, direction);
            int weight = 3;
            Tensor loss = fixture.outputs().getFirst().sum().add(fixture.outputs().get(1).sum().mul(scalar(2, fixture.type())));
            var first = loss.backward();
            Tensor inputDirection = Tensor.input(fixture.inputs().get(weight).descriptor());
            Tensor hiddenDirection = Tensor.input(fixture.inputs().get(weight + 1).descriptor());
            double[] inputValues = patterned(fixture.values().get(weight).length, 7);
            double[] hiddenValues = patterned(fixture.values().get(weight + 1).length, 8);
            Tensor weightDerivative = first.get(fixture.inputs().get(weight)).mul(inputDirection).sum()
                    .add(first.get(fixture.inputs().get(weight + 1)).mul(hiddenDirection).sum());
            var targets = new ArrayList<>(fixture.inputs()); targets.remove(1);
            var inputs = new ArrayList<>(fixture.inputs()); inputs.add(inputDirection); inputs.add(hiddenDirection);
            var module = lower(CaptureRequest.withGradients(List.of(), weightDerivative, targets).withInputs(inputs));
            var arguments = fixture.arguments();
            arguments.add(encode(fixture.type(), inputValues)); arguments.add(encode(fixture.type(), hiddenValues));
            var actual = NativeExecution.execute(module, arguments);
            int target = 0;
            for (int slot = 0; slot < fixture.inputs().size(); slot++) {
                if (slot == 1) continue;
                double[] values = fixture.values().get(slot), expected = new double[values.length];
                for (int j = 0; j < values.length; j++) {
                    if (Double.isNaN(values[j])) continue;
                    double original = values[j], epsilon = 2e-4;
                    try {
                        values[j] = original + epsilon;
                        double above = referenceWeightDerivative(fixture, inputValues, hiddenValues, epsilon);
                        values[j] = original - epsilon;
                        double below = referenceWeightDerivative(fixture, inputValues, hiddenValues, epsilon);
                        expected[j] = (above - below) / (2 * epsilon);
                    } finally {
                        values[j] = original;
                    }
                }
                double[] derivative = decode(fixture.type(), actual.get(module.gradients().get(target++).resultIndex()));
                assertClose(expected, derivative, 2e-6, 0);
            }
        }
    }

    @Test
    void tiedInitialAndBothWeightRolesAccumulateNumericalGradients() {
        for (RecurrentDirection direction : RecurrentDirection.values()) {
            Tensor x = input(DataType.FLOAT64, 2, 2, 2), lengths = input(DataType.INT64, 2);
            Tensor tied = input(DataType.FLOAT64, 2, 2);
            var outputs = new TensorProducer(operation(1, direction), List.of(x, lengths, tied, tied, tied)).outputs();
            Tensor loss = outputs.getFirst().sum().add(outputs.get(1).sum().mul(scalar(2, DataType.FLOAT64)));
            var module = lower(CaptureRequest.withGradients(List.of(), loss, List.of(tied)).withInputs(List.of(x, lengths, tied)));
            double[] xValues = patterned(8, 1), tiedValues = {.125, -.25, .1875, .0625};
            var actual = NativeExecution.execute(module, List.of(encode(DataType.FLOAT64, xValues), longs(2, 2), encode(DataType.FLOAT64, tiedValues)));
            double[] expected = new double[tiedValues.length];
            for (int j = 0; j < tiedValues.length; j++) {
                double original = tiedValues[j], epsilon = 1e-6;
                try {
                    tiedValues[j] = original + epsilon;
                    double above = referenceTiedRnnLoss(xValues, tiedValues, direction);
                    tiedValues[j] = original - epsilon;
                    double below = referenceTiedRnnLoss(xValues, tiedValues, direction);
                    expected[j] = (above - below) / (2 * epsilon);
                } finally {
                    tiedValues[j] = original;
                }
            }
            assertClose(expected, decode(DataType.FLOAT64, actual.get(module.gradients().getFirst().resultIndex())), 3e-8, 0);
        }
    }

    @Test
    void independentAutomaticAndPreparedLossesKeepSharedPrimalValuesAndGradients() {
        for (int gates : List.of(1, 3, 4)) {
            var fixture = fixture(DataType.FLOAT64, gates, true, RecurrentDirection.REVERSE);
            var targets = new ArrayList<>(fixture.inputs()); targets.remove(1);
            Tensor first = fixture.outputs().getFirst().sum().add(fixture.outputs().get(1).sum().mul(scalar(2, fixture.type())));
            if (gates == 4) first = first.sub(fixture.outputs().get(2).sum());
            Tensor second = fixture.outputs().get(1).mul(fixture.outputs().get(1)).sum()
                    .add(fixture.outputs().getFirst().sum().mul(Tensor.scalar(ScalarValue.float64(.25))));
            var request = new CaptureRequest(fixture.outputs(), List.of(
                    new GradientRequest.Automatic(first, targets),
                    new GradientRequest.Prepared(second.backward(), targets)), java.util.Optional.of(fixture.inputs()));
            var module = lower(request);
            var result = NativeExecution.execute(module, fixture.arguments());
            var expected = reference(fixture);
            for (int i = 0; i < expected.size(); i++)
                assertClose(expected.get(i), decode(fixture.type(), result.get(module.forwardResults().get(i))), 2e-12, 0);
            for (var publication : module.gradients()) {
                Tensor target = targets.get(publication.targetIndex());
                double[] values = fixture.values().get(fixture.inputs().indexOf(target)), derivative = new double[values.length];
                for (int j = 0; j < values.length; j++) {
                    if (Double.isNaN(values[j])) continue;
                    double original = values[j], epsilon = 1e-6;
                    try {
                        values[j] = original + epsilon;
                        double above = publication.requestIndex() == 0 ? referenceLoss(fixture) : referenceSecondLoss(fixture);
                        values[j] = original - epsilon;
                        double below = publication.requestIndex() == 0 ? referenceLoss(fixture) : referenceSecondLoss(fixture);
                        derivative[j] = (above - below) / (2 * epsilon);
                    } finally {
                        values[j] = original;
                    }
                }
                assertClose(derivative, decode(fixture.type(), result.get(publication.resultIndex())), 3e-8, 0);
            }
        }
    }

    @Test
    void literalFullLengthRecurrentCellsMatchCheckedCellsWithoutAStatusOutput() {
        var type = DataType.FLOAT32;
        for (int gates : List.of(1, 3, 4)) for (var direction : RecurrentDirection.values()) {
            var fixture = fixture(type, gates, true, direction);
            var checked = lower(CaptureRequest.forward(fixture.outputs()).withInputs(fixture.inputs()));
            var arguments = fixture.arguments();
            arguments.set(0, encode(type, patterned(TIME * BATCH * FEATURES, 1)));
            var literalInputs = new ArrayList<>(fixture.inputs());
            literalInputs.remove(1);
            var literalArguments = new ArrayList<>(arguments);
            literalArguments.remove(1);
            var operands = new ArrayList<>(fixture.inputs());
            for (int length : new int[]{TIME, TIME - 1}) {
                operands.set(1, Tensor.full(Shape.of(BATCH), ScalarValue.int64(length)));
                var outputs = new TensorProducer(operation(gates, direction), operands).outputs();
                var literal = lower(CaptureRequest.forward(outputs).withInputs(literalInputs));
                if (length == TIME) assertTrue(literal.errorResult().isEmpty());
                arguments.set(1, longs(length, length, length));
                var expected = NativeExecution.execute(checked, arguments);
                var actual = NativeExecution.execute(literal, literalArguments);
                for (int i = 0; i < outputs.size(); i++)
                    assertClose(decode(type, expected.get(i)), decode(type, actual.get(i)), 3e-6, 1e-5);
            }
        }
    }

    @Test
    void lstmTerminalOnlyLossDoesNotSaveTheHiddenEmissionForBackward() {
        for (var direction : RecurrentDirection.values()) {
            var fixture = fixture(DataType.FLOAT64, 4, true, direction);
            var operands = new ArrayList<>(fixture.inputs());
            operands.set(1, Tensor.full(Shape.of(BATCH), ScalarValue.int64(TIME)));
            Tensor history = new TensorProducer(operation(4, direction), operands).output(0);
            Tensor terminal = history.select(0, direction == RecurrentDirection.REVERSE ? 0 : -1);
            var inputs = new ArrayList<>(fixture.inputs());
            inputs.remove(1);
            Tensor loss = terminal.sum();
            var terminalOnly = lower(CaptureRequest.withGradients(List.of(terminal), loss, inputs).withInputs(inputs));
            var withHistory = lower(CaptureRequest.withGradients(List.of(terminal, history), loss, inputs).withInputs(inputs));
            assertEquals(1, historyWrites(withHistory) - historyWrites(terminalOnly), direction.name());

            var arguments = fixture.arguments();
            arguments.set(0, encode(fixture.type(), patterned(TIME * BATCH * FEATURES, 1)));
            arguments.remove(1);
            var compact = NativeExecution.execute(terminalOnly, arguments);
            var full = NativeExecution.execute(withHistory, arguments);
            assertClose(decode(fixture.type(), full.get(withHistory.forwardResults().getFirst())),
                    decode(fixture.type(), compact.get(terminalOnly.forwardResults().getFirst())), 2e-12, 0);
            for (int i = 0; i < inputs.size(); i++) {
                assertClose(decode(fixture.type(), full.get(withHistory.gradients().get(i).resultIndex())),
                        decode(fixture.type(), compact.get(terminalOnly.gradients().get(i).resultIndex())), 2e-12, 0);
            }
        }
    }

    private static long historyWrites(StableHloModule module) {
        return module.text().lines().filter(line -> line.contains("\"stablehlo.dynamic_update_slice\"")).count();
    }

    @Test
    void stackedRecurrentRecipesResolveUpstreamPrimalsThroughTheWholeGradientGraph() {
        var fixture = fixture(DataType.FLOAT64, 1, false, RecurrentDirection.FORWARD);
        var second = RecurrentScan.rnn(fixture.outputs().getFirst(), fixture.inputs().get(1),
                Tensor.full(Shape.of(BATCH, 1), ScalarValue.float64(0)),
                Tensor.full(Shape.of(1, WIDTH), ScalarValue.float64(.125)),
                Tensor.full(Shape.of(1, 1), ScalarValue.float64(.25)), RecurrentDirection.FORWARD);
        Tensor loss = second.outputs().sum().add(second.finalHidden().mul(second.finalHidden()).sum());
        var targets = new ArrayList<>(fixture.inputs()); targets.remove(1);
        var module = lower(CaptureRequest.withGradients(List.of(loss), loss, targets).withInputs(fixture.inputs()));
        var result = NativeExecution.execute(module, fixture.arguments());
        assertClose(new double[]{referenceStackedLoss(fixture)}, decode(fixture.type(), result.get(module.forwardResults().getFirst())), 2e-12, 0);
        for (var publication : module.gradients()) {
            double[] values = fixture.values().get(fixture.inputs().indexOf(targets.get(publication.targetIndex())));
            double[] derivative = new double[values.length];
            for (int j = 0; j < values.length; j++) {
                if (Double.isNaN(values[j])) continue;
                double original = values[j], epsilon = 1e-6;
                try {
                    values[j] = original + epsilon; double above = referenceStackedLoss(fixture);
                    values[j] = original - epsilon; double below = referenceStackedLoss(fixture);
                    derivative[j] = (above - below) / (2 * epsilon);
                } finally {
                    values[j] = original;
                }
            }
            assertClose(derivative, decode(fixture.type(), result.get(publication.resultIndex())), 3e-8, 0);
        }
    }

    @Test
    void zeroLengthFinalStatesPreserveValuesAndSignedZerosForEveryDtype() {
        for (DataType type : DataType.values()) {
            if (!type.isFloating()) continue;
            var inputs = List.of(input(type, 2, 2, 2), input(DataType.INT64, 2), input(type, 2, 2),
                    input(type, 2, 2), input(type, 8, 2), input(type, 8, 2));
            var outputs = new TensorProducer(new StructuredOperation.Lstm(RecurrentDirection.REVERSE), inputs).outputs();
            var module = lower(CaptureRequest.forward(outputs).withInputs(inputs));
            long nan = switch (type) {
                case FLOAT64 -> 0x7ff0000000000001L;
                case FLOAT32 -> 0x7f800001L;
                case FLOAT16 -> 0x7c01L;
                case BFLOAT16 -> 0x7f81L;
                case FLOAT8_E4M3 -> 0x7fL;
                case FLOAT8_E5M2 -> 0x7dL;
                default -> throw new AssertionError(type);
            };
            byte[] initial = raw(type, 0, 0, 1L << (type.bitWidth() - 1), nan);
            var result = NativeExecution.execute(module, List.of(encode(type, .125, -.25, Double.NaN, Double.NaN,
                            Double.NaN, Double.NaN, Double.NaN, Double.NaN), longs(1, 0), initial, initial,
                    encode(type, new double[16]), encode(type, new double[16])));
            int offset = 2 * type.bitWidth() / 8;
            for (int state = 1; state <= 2; state++) {
                assertArrayEquals(decode(type, Arrays.copyOfRange(initial, offset, initial.length)),
                        decode(type, Arrays.copyOfRange(result.get(state), offset, initial.length)), type.name());
            }
            assertArrayEquals(new double[8], decode(type, result.getFirst()));
            double[] absentWeights = new double[16];
            Arrays.fill(absentWeights, Double.NaN);
            byte[] encodedAbsentWeights = encode(type, absentWeights);
            var empty = NativeExecution.execute(module, List.of(encode(type, Double.NaN, Double.NaN, Double.NaN, Double.NaN,
                            Double.NaN, Double.NaN, Double.NaN, Double.NaN), longs(0, 0), initial, initial,
                    encodedAbsentWeights, encodedAbsentWeights));
            assertArrayEquals(new double[8], decode(type, empty.getFirst()));
            assertArrayEquals(decode(type, initial), decode(type, empty.get(1)), type.name());
            assertArrayEquals(decode(type, initial), decode(type, empty.get(2)), type.name());
        }
    }

    @Test
    void emptyTimeAndBatchRetainAllStatesAndInvalidLengthsDoNotPoisonRecovery() {
        for (int gates : List.of(1, 3, 4)) for (boolean emptyTime : List.of(false, true)) {
            int time = emptyTime ? 0 : 2, batch = emptyTime ? 1 : 0;
            var inputs = new ArrayList<>(List.of(input(DataType.FLOAT64, time, batch, FEATURES),
                    input(DataType.INT64, batch), input(DataType.FLOAT64, batch, WIDTH)));
            var arguments = new ArrayList<>(List.of(new byte[0], emptyTime ? longs(0) : new byte[0],
                    emptyTime ? raw(DataType.FLOAT64, Long.MIN_VALUE, 0x7ff0000000000001L) : new byte[0]));
            if (gates == 4) { inputs.add(input(DataType.FLOAT64, batch, WIDTH)); arguments.add(arguments.get(2)); }
            inputs.add(input(DataType.FLOAT64, gates * WIDTH, FEATURES));
            inputs.add(input(DataType.FLOAT64, gates * WIDTH, WIDTH));
            double[] wi = new double[gates * WIDTH * FEATURES], wh = new double[gates * WIDTH * WIDTH];
            Arrays.fill(wi, Double.NaN); Arrays.fill(wh, Double.NaN);
            arguments.add(encode(DataType.FLOAT64, wi)); arguments.add(encode(DataType.FLOAT64, wh));
            var outputs = new TensorProducer(operation(gates, RecurrentDirection.REVERSE), inputs).outputs();
            var module = lower(CaptureRequest.forward(outputs).withInputs(inputs));
            var result = NativeExecution.execute(module, arguments);
            assertEquals(0, result.getFirst().length);
            for (int state = 1; state < result.size(); state++)
                assertArrayEquals(decode(DataType.FLOAT64, arguments.get(state + 1)), decode(DataType.FLOAT64, result.get(state)));
            if (emptyTime) {
                arguments.set(1, longs(1));
                var error = assertThrows(IllegalArgumentException.class, () -> NativeExecution.execute(module, arguments));
                assertTrue(error.getMessage().contains("validLengths"));
                arguments.set(1, longs(0));
                assertArrayEquals(result.get(1), NativeExecution.execute(module, arguments).get(1));
            }
        }
        var fixture = fixture(DataType.FLOAT64, 3, true, RecurrentDirection.REVERSE);
        var module = lower(CaptureRequest.forward(fixture.outputs()).withInputs(fixture.inputs()));
        var good = NativeExecution.execute(module, fixture.arguments());
        for (long invalid : new long[]{-1, TIME + 1L}) {
            var bad = fixture.arguments(); bad.set(1, longs(2, invalid, 0));
            var error = assertThrows(IllegalArgumentException.class, () -> NativeExecution.execute(module, bad));
            assertTrue(error.getMessage().contains("validLengths"));
            var recovered = NativeExecution.execute(module, fixture.arguments());
            for (int i = 0; i < good.size(); i++) assertArrayEquals(good.get(i), recovered.get(i));
        }
    }

    private record Fixture(DataType type, int gates, RecurrentDirection direction, List<Tensor> inputs,
                           List<double[]> values, List<Tensor> outputs) {
        ArrayList<byte[]> arguments() {
            var arguments = new ArrayList<byte[]>();
            for (int i = 0; i < values.size(); i++) arguments.add(i == 1 ? longs(LENGTHS) : encode(type, values.get(i)));
            return arguments;
        }
    }

    private static Fixture fixture(DataType type, int gates, boolean biased, RecurrentDirection direction) {
        var inputs = new ArrayList<>(List.of(input(type, TIME, BATCH, FEATURES), input(DataType.INT64, BATCH), input(type, BATCH, WIDTH)));
        double[] x = patterned(TIME * BATCH * FEATURES, 1), h = patterned(BATCH * WIDTH, 2);
        for (int t = 0; t < TIME; t++) for (int b = 0; b < BATCH; b++) {
            if (t >= LENGTHS[b]) Arrays.fill(x, (t * BATCH + b) * FEATURES, (t * BATCH + b + 1) * FEATURES, Double.NaN);
        }
        h[2 * WIDTH] = -0.0;
        var values = new ArrayList<>(List.of(x, new double[0], h));
        if (gates == 4) { inputs.add(input(type, BATCH, WIDTH)); values.add(patterned(BATCH * WIDTH, 3)); }
        inputs.add(input(type, gates * WIDTH, FEATURES)); values.add(patterned(gates * WIDTH * FEATURES, 4));
        inputs.add(input(type, gates * WIDTH, WIDTH)); values.add(patterned(gates * WIDTH * WIDTH, 5));
        if (biased) { inputs.add(input(type, gates * WIDTH)); values.add(patterned(gates * WIDTH, 6)); }
        return new Fixture(type, gates, direction, inputs, values, new TensorProducer(operation(gates, direction), inputs).outputs());
    }

    // Mathematical scalar oracle: no private contraction, fusion or rounding order is prescribed.
    private static List<double[]> reference(Fixture fixture) {
        int gates = fixture.gates(), weight = gates == 4 ? 4 : 3;
        var values = fixture.values();
        double[] history = new double[TIME * BATCH * WIDTH], hidden = values.get(2).clone();
        double[] cell = gates == 4 ? values.get(3).clone() : null;
        for (int n = 0; n < TIME; n++) {
            int t = fixture.direction() == RecurrentDirection.FORWARD ? n : TIME - 1 - n;
            for (int b = 0; b < BATCH; b++) {
                if (t >= LENGTHS[b]) continue;
                double[] xp = new double[gates * WIDTH], hp = new double[gates * WIDTH];
                for (int j = 0; j < xp.length; j++) {
                    for (int f = 0; f < FEATURES; f++) xp[j] += values.get(0)[(t * BATCH + b) * FEATURES + f] * values.get(weight)[j * FEATURES + f];
                    for (int h = 0; h < WIDTH; h++) hp[j] += hidden[b * WIDTH + h] * values.get(weight + 1)[j * WIDTH + h];
                    if (values.size() > weight + 2) xp[j] += values.get(weight + 2)[j];
                }
                for (int h = 0; h < WIDTH; h++) {
                    int at = b * WIDTH + h;
                    if (gates == 1) hidden[at] = Math.tanh(xp[h] + hp[h]);
                    else if (gates == 3) {
                        double reset = sigmoid(xp[h] + hp[h]), update = sigmoid(xp[WIDTH + h] + hp[WIDTH + h]);
                        double candidate = Math.tanh(xp[2 * WIDTH + h] + reset * hp[2 * WIDTH + h]);
                        hidden[at] = candidate + update * (hidden[at] - candidate);
                    } else {
                        cell[at] = sigmoid(xp[WIDTH + h] + hp[WIDTH + h]) * cell[at]
                                + sigmoid(xp[h] + hp[h]) * Math.tanh(xp[2 * WIDTH + h] + hp[2 * WIDTH + h]);
                        hidden[at] = sigmoid(xp[3 * WIDTH + h] + hp[3 * WIDTH + h]) * Math.tanh(cell[at]);
                    }
                    history[(t * BATCH + b) * WIDTH + h] = hidden[at];
                }
            }
        }
        return cell == null ? List.of(history, hidden) : List.of(history, hidden, cell);
    }

    private static double referenceLoss(Fixture fixture) {
        var outputs = reference(fixture);
        double result = Arrays.stream(outputs.getFirst()).sum() + 2 * Arrays.stream(outputs.get(1)).sum();
        return fixture.gates() == 4 ? result - Arrays.stream(outputs.get(2)).sum() : result;
    }

    private static double referenceSecondLoss(Fixture fixture) {
        var values = reference(fixture);
        return .25 * Arrays.stream(values.getFirst()).sum()
                + Arrays.stream(values.get(1)).map(value -> value * value).sum();
    }

    private static double referenceStackedLoss(Fixture fixture) {
        double[] first = reference(fixture).getFirst(), hidden = new double[BATCH];
        double loss = 0;
        for (int t = 0; t < TIME; t++) for (int b = 0; b < BATCH; b++) {
            if (t >= LENGTHS[b]) continue;
            double input = 0;
            for (int h = 0; h < WIDTH; h++) input += .125 * first[(t * BATCH + b) * WIDTH + h];
            hidden[b] = Math.tanh(input + .25 * hidden[b]); loss += hidden[b];
        }
        for (double value : hidden) loss += value * value;
        return loss;
    }
    // Independent mixed differences of the scalar oracle, not finite differences of native gradients.
    private static double referenceWeightDerivative(Fixture fixture, double[] inputDirection,
                                                    double[] hiddenDirection, double epsilon) {
        int weight = fixture.gates() == 4 ? 4 : 3;
        double[] input = fixture.values().get(weight), hidden = fixture.values().get(weight + 1);
        double[] originalInput = input.clone(), originalHidden = hidden.clone();
        try {
            for (int j = 0; j < input.length; j++) input[j] = originalInput[j] + epsilon * inputDirection[j];
            for (int j = 0; j < hidden.length; j++) hidden[j] = originalHidden[j] + epsilon * hiddenDirection[j];
            double above = referenceLoss(fixture);
            for (int j = 0; j < input.length; j++) input[j] = originalInput[j] - epsilon * inputDirection[j];
            for (int j = 0; j < hidden.length; j++) hidden[j] = originalHidden[j] - epsilon * hiddenDirection[j];
            return (above - referenceLoss(fixture)) / (2 * epsilon);
        } finally {
            System.arraycopy(originalInput, 0, input, 0, input.length);
            System.arraycopy(originalHidden, 0, hidden, 0, hidden.length);
        }
    }

    private static double referenceTiedRnnLoss(double[] input, double[] tied, RecurrentDirection direction) {
        double[] hidden = tied.clone();
        double loss = 0;
        for (int n = 0; n < 2; n++) {
            int t = direction == RecurrentDirection.FORWARD ? n : 1 - n;
            double[] next = new double[4];
            for (int b = 0; b < 2; b++) for (int h = 0; h < 2; h++) {
                double sum = 0;
                for (int f = 0; f < 2; f++) {
                    sum += input[(t * 2 + b) * 2 + f] * tied[h * 2 + f]
                            + hidden[b * 2 + f] * tied[h * 2 + f];
                }
                next[b * 2 + h] = Math.tanh(sum);
                loss += next[b * 2 + h];
            }
            hidden = next;
        }
        return loss + 2 * Arrays.stream(hidden).sum();
    }

    private static double[] patterned(int count, int phase) {
        double[] values = new double[count];
        for (int i = 0; i < count; i++) values[i] = ((i * 3 + phase) % 9 - 4) / 16.0;
        return values;
    }
    private static Operation operation(int gates, RecurrentDirection direction) {
        return switch (gates) {
            case 1 -> new StructuredOperation.Rnn(direction);
            case 3 -> new StructuredOperation.Gru(direction);
            case 4 -> new StructuredOperation.Lstm(direction);
            default -> throw new AssertionError(gates);
        };
    }
    private static Tensor input(DataType type, long... dimensions) { return Tensor.input(type, Shape.of(dimensions)); }
    private static Tensor scalar(int value, DataType type) { return Tensor.scalar(ScalarValue.float64(value)).cast(type); }
    private static StableHloModule lower(CaptureRequest request) { return StableHloLowering.lower(GraphCapture.capture(request)); }
    private static double sigmoid(double x) { return 1 / (1 + Math.exp(-x)); }
    private static void assertClose(double[] expected, double[] actual, double absolute, double relative) {
        assertEquals(expected.length, actual.length);
        for (int i = 0; i < expected.length; i++) assertEquals(expected[i], actual[i], absolute + relative * Math.abs(expected[i]), "element " + i);
    }
    private static byte[] encode(DataType type, double... values) {
        var bytes = ByteBuffer.allocate(values.length * type.bitWidth() / 8).order(ByteOrder.nativeOrder());
        for (double value : values) {
            switch (type) {
                case FLOAT64 -> bytes.putDouble(value);
                case FLOAT32 -> bytes.putFloat((float) value);
                case FLOAT16 -> bytes.putShort(Float16Bits.fromFloat((float) value));
                case BFLOAT16 -> bytes.putShort(BFloat16Bits.fromFloat((float) value));
                case FLOAT8_E4M3 -> bytes.put(Float8E4M3Bits.fromFloat((float) value));
                case FLOAT8_E5M2 -> bytes.put(Float8E5M2Bits.fromFloat((float) value));
                default -> throw new AssertionError(type);
            }
        }
        return bytes.array();
    }
    private static double[] decode(DataType type, byte[] bytes) {
        var buffer = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder());
        double[] values = new double[bytes.length * 8 / type.bitWidth()];
        for (int i = 0; i < values.length; i++) values[i] = switch (type) {
            case FLOAT64 -> buffer.getDouble();
            case FLOAT32 -> buffer.getFloat();
            case FLOAT16 -> Float16Bits.toFloat(buffer.getShort());
            case BFLOAT16 -> BFloat16Bits.toFloat(buffer.getShort());
            case FLOAT8_E4M3 -> Float8E4M3Bits.toFloat(buffer.get());
            case FLOAT8_E5M2 -> Float8E5M2Bits.toFloat(buffer.get());
            default -> throw new AssertionError(type);
        };
        return values;
    }
    private static byte[] raw(DataType type, long... values) {
        var buffer = ByteBuffer.allocate(values.length * type.bitWidth() / 8).order(ByteOrder.nativeOrder());
        for (long value : values) switch (type.bitWidth()) {
            case 64 -> buffer.putLong(value);
            case 32 -> buffer.putInt((int) value);
            case 16 -> buffer.putShort((short) value);
            case 8 -> buffer.put((byte) value);
            default -> throw new AssertionError(type);
        }
        return buffer.array();
    }
    private static byte[] longs(long... values) { return raw(DataType.INT64, values); }
}
