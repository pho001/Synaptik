package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.tensor.*;
import io.github.pho001.synaptik.tensor.dtype.*;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.*;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

/** Native regressions: no evaluator and no unrolled derivative implementation. */
class ControlFlowHigherDerivativesTest {
    @Test void nonlinearWhileHasThreeDerivativesAndExactZeroIterationBoundary() {
        Tensor x = scalar(), limit = integer();
        Tensor ci = integer(), cx = scalar(), cn = integer();
        Tensor bi = integer(), bx = scalar(), bn = integer();
        Tensor output = While.apply(List.of(number(0), x), List.of(limit),
                new FunctionBody(List.of(ci, cx, cn), List.of(ci.lessThan(cn))),
                new FunctionBody(List.of(bi, bx, bn), List.of(bi.add(number(1)), bx.mul(bx)))).get(1);
        Tensor first = output.backward().get(x), second = first.backward().get(x), third = second.backward().get(x);
        var module = lower(List.of(output, first, second, third), List.of(x, limit));
        double value = 1.2;
        assertScalars(NativeExecution.execute(module, List.of(doubles(value), longs(3))),
                Math.pow(value, 8), 8 * Math.pow(value, 7), 56 * Math.pow(value, 6), 336 * Math.pow(value, 5));
        assertScalars(NativeExecution.execute(module, List.of(doubles(-2), longs(0))), -2, 1, 0, 0);
    }

    @Test void simultaneousMultipleCarriesAccumulateCapturedInvariantDerivatives() {
        Tensor x = scalar(), z = scalar(), weight = scalar(), limit = integer();
        Tensor ci = integer(), cx = scalar(), cz = scalar(), cw = scalar(), cn = integer();
        Tensor bi = integer(), bx = scalar(), bz = scalar(), bw = scalar(), bn = integer();
        Tensor output = While.apply(List.of(number(0), x, z), List.of(weight, limit),
                new FunctionBody(List.of(ci, cx, cz, cw, cn), List.of(ci.lessThan(cn))),
                new FunctionBody(List.of(bi, bx, bz, bw, bn),
                        List.of(bi.add(number(1)), bx.mul(bw).add(bz), bz.mul(bw)))).get(1);
        Tensor first = output.backward().get(weight), second = first.backward().get(weight), third = second.backward().get(weight);
        var module = lower(List.of(output, first, second, third), List.of(x, z, weight, limit));
        double a = 1.3, b = .4, w = .7;
        assertScalars(NativeExecution.execute(module, List.of(doubles(a), doubles(b), doubles(w), longs(3))),
                a * w * w * w + 3 * b * w * w,
                3 * a * w * w + 6 * b * w, 6 * a * w + 6 * b, 6 * a);
        assertScalars(NativeExecution.execute(module, List.of(doubles(a), doubles(b), doubles(w), longs(0))), a, 0, 0, 0);
    }

    @Test void nestedWhileAndLazyIfBodiesDifferentiateWithoutFlatteningTheirScopes() {
        Tensor x = scalar(), weight = scalar(), limit = integer(), predicate = Tensor.input(DataType.BOOL, Shape.scalar());
        Tensor ci = integer(), cx = scalar(), cw = scalar(), cn = integer(), cp = Tensor.input(predicate.descriptor());
        Tensor bi = integer(), bx = scalar(), bw = scalar(), bn = integer(), bp = Tensor.input(predicate.descriptor());
        Tensor tx = scalar(), tw = scalar(), fx = scalar(), fw = scalar();
        Tensor inner = repeatedProduct(tx, tw, number(2));
        Tensor chosen = If.apply(bp, List.of(bx, bw), new FunctionBody(List.of(tx, tw), List.of(inner)),
                new FunctionBody(List.of(fx, fw), List.of(fx.div(fw)))).getFirst();
        Tensor output = While.apply(List.of(number(0), x), List.of(weight, limit, predicate),
                new FunctionBody(List.of(ci, cx, cw, cn, cp), List.of(ci.lessThan(cn))),
                new FunctionBody(List.of(bi, bx, bw, bn, bp), List.of(bi.add(number(1)), chosen))).get(1);
        Tensor first = output.backward().get(weight), second = first.backward().get(weight), third = second.backward().get(weight);
        var module = lower(List.of(output, first, second, third), List.of(x, weight, limit, predicate));
        double a = 1.2, w = .8;
        assertScalars(NativeExecution.execute(module, List.of(doubles(a), doubles(w), longs(2), new byte[] {1})),
                a * Math.pow(w, 4), 4 * a * Math.pow(w, 3), 12 * a * w * w, 24 * a * w);
    }

    @Test void scansPreserveForwardReverseCoordinatesAndMixedThirdDerivatives() {
        for (boolean reverse : List.of(false, true)) {
            Tensor initial = scalar(), sequence = Tensor.input(DataType.FLOAT64, Shape.of(2)), weight = scalar();
            Tensor h = scalar(), step = scalar(), w = scalar(), next = h.mul(step).add(w);
            var scan = Scan.apply(List.of(initial), List.of(sequence), List.of(weight),
                    new ScanBody(List.of(h), List.of(step), List.of(w), List.of(next), List.of(cube(next))), reverse);
            Tensor loss = scan.outputs().getFirst().sum().add(cube(scan.finalCarry().getFirst()));
            Tensor first = loss.backward().get(weight), second = first.backward().get(weight), third = second.backward().get(weight);
            Tensor mixed = loss.backward().get(initial).backward().get(weight).backward().get(weight);
            var module = lower(List.of(first, second, third, mixed), List.of(initial, sequence, weight));
            double a = 1.1, b = .4, u = reverse ? .8 : .7, v = reverse ? .7 : .8;
            double y = a * u + b, z = y * v + b, coefficient = 1 + v;
            assertScalars(NativeExecution.execute(module, List.of(doubles(a), doubles(.7, .8), doubles(b))),
                    3 * y * y + 6 * coefficient * z * z,
                    6 * y + 12 * coefficient * coefficient * z,
                    6 + 12 * Math.pow(coefficient, 3),
                    6 * u + 12 * u * v * coefficient * coefficient);
        }
    }

    @Test void lengthAwareHigherDerivativesNeverEvaluateNonfiniteInactiveRows() {
        for (boolean reverse : List.of(false, true)) {
            Tensor initial = Tensor.input(DataType.FLOAT64, Shape.of(3));
            Tensor sequence = Tensor.input(DataType.FLOAT64, Shape.of(2, 3));
            Tensor lengths = Tensor.input(DataType.INT64, Shape.of(3)), weight = scalar();
            Tensor h = Tensor.input(initial.descriptor()), step = Tensor.input(initial.descriptor()), w = scalar();
            Tensor next = h.mul(step).add(w);
            var scan = Scan.apply(List.of(initial), List.of(sequence), List.of(weight), lengths, 1,
                    List.of(OptionalInt.of(0)), new ScanBody(List.of(h), List.of(step), List.of(w), List.of(next), List.of(cube(next))), reverse);
            Tensor loss = scan.outputs().getFirst().sum();
            Tensor first = loss.backward().get(weight), second = first.backward().get(weight), third = second.backward().get(weight);
            var module = lower(List.of(first, second, third), List.of(initial, sequence, weight, lengths));
            double firstRow = 4.5, secondRow = reverse ? 12.5 : 9.5, last = reverse ? 38 : 38.5, coefficient = reverse ? 4 : 5;
            assertScalars(NativeExecution.execute(module, List.of(doubles(1, 2, 3),
                            doubles(Double.NaN, 2, 3, Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY, 4), doubles(.5), longs(0, 1, 2))),
                    3 * (firstRow * firstRow + secondRow * secondRow + coefficient * last * last),
                    6 * (firstRow + secondRow + coefficient * coefficient * last),
                    6 * (2 + coefficient * coefficient * coefficient));
        }
    }

    @Test void lengthAwareSharedExponentNeverReducesInactiveLogarithmicSingularities() {
        Tensor initial = Tensor.input(DataType.FLOAT64, Shape.of(2));
        Tensor sequence = Tensor.input(DataType.FLOAT64, Shape.of(1, 2));
        Tensor lengths = Tensor.input(DataType.INT64, Shape.of(2)), exponent = scalar();
        Tensor h = Tensor.input(initial.descriptor()), step = Tensor.input(initial.descriptor()), p = scalar();
        Tensor next = h.pow(p);
        Tensor loss = Scan.apply(List.of(initial), List.of(sequence), List.of(exponent), lengths, 1,
                List.of(OptionalInt.of(0)), new ScanBody(List.of(h), List.of(step), List.of(p), List.of(next), List.of(next)),
                false).outputs().getFirst().sum();
        Tensor first = loss.backward().get(exponent), second = first.backward().get(exponent), third = second.backward().get(exponent);
        double logarithm = Math.log(2);
        assertScalars(NativeExecution.execute(lower(List.of(first, second, third), List.of(initial, sequence, exponent, lengths)), List.of(doubles(Double.NaN, 2), doubles(Double.NaN, 0), doubles(3), longs(0, 1))),
                8 * logarithm, 8 * logarithm * logarithm, 8 * logarithm * logarithm * logarithm);
    }

    @Test void lengthAwareSharedCarriesAndNonleadingSequenceRowsHaveHigherDerivatives() {
        Tensor initial = Tensor.input(DataType.FLOAT64, Shape.of(2)), total = scalar(), weight = scalar();
        Tensor sequence = Tensor.input(DataType.FLOAT64, Shape.of(2, 1, 2));
        Tensor lengths = Tensor.input(DataType.INT64, Shape.of(2));
        Tensor h = Tensor.input(initial.descriptor()), q = scalar(), w = scalar();
        Tensor step = Tensor.input(DataType.FLOAT64, Shape.of(1, 2));
        ScanBody body = new ScanBody(List.of(h, q), List.of(step), List.of(w),
                List.of(h.mul(w).add(step.squeeze(0)), q.add(cube(h).sum())), List.of(h));
        Tensor output = Scan.apply(List.of(initial, total), List.of(sequence), List.of(weight), lengths, 1,
                List.of(OptionalInt.of(1)), body, false).finalCarry().get(1);
        Tensor first = output.backward().get(weight), second = first.backward().get(weight), third = second.backward().get(weight);
        var module = lower(List.of(output, first, second, third), List.of(initial, total, sequence, weight, lengths));
        assertScalars(NativeExecution.execute(module, List.of(doubles(3, 4), doubles(5), doubles(1, 2, Double.NaN, 3),
                doubles(.5), longs(1, 2))), 160, 192, 384, 384);
    }

    @Test void scanWritesOnlyHistoriesThatAreRead() {
        Tensor initial = scalar(), sequence = Tensor.input(DataType.FLOAT64, Shape.of(32));
        Tensor carry = scalar(), step = scalar(), next = carry.add(step.mul(step));
        var body = new ScanBody(List.of(carry), List.of(step), List.of(), List.of(next), List.of());
        var scan = Scan.apply(List.of(initial), List.of(sequence), List.of(), body, false);
        Tensor last = scan.finalCarry().getFirst();
        var inputs = List.of(initial, sequence);
        var forward = lower(List.of(last), inputs);
        assertFalse(forward.text().contains("\"stablehlo.dynamic_update_slice\""));

        Tensor history = scan.residuals().get(body.retainedValues().indexOf(next)).sum();
        var withHistory = lower(List.of(last, history), inputs);
        assertEquals(1L, withHistory.text().lines().filter(line -> line.contains("\"stablehlo.dynamic_update_slice\"")).count());
        var samples = new double[32];
        Arrays.setAll(samples, i -> i % 2 == 0 ? -2 : 3);
        assertScalars(NativeExecution.execute(withHistory, List.of(doubles(2), doubles(samples))), 210, 3456);
    }

    @Test void unmaskedScanDoesNotSaveUnusedHistoryForItsAdjoint() {
        Tensor initial = scalar(), sequence = Tensor.input(DataType.FLOAT64, Shape.of(16));
        Tensor carry = scalar(), step = scalar(), next = carry.add(step);
        Tensor last = Scan.apply(List.of(initial), List.of(sequence), List.of(),
                new ScanBody(List.of(carry), List.of(step), List.of(), List.of(next), List.of()), false)
                .finalCarry().getFirst();
        Tensor gradient = last.backward().get(initial);
        var module = lower(List.of(last, gradient), List.of(initial, sequence));
        // The additive pullback reads no per-step input or saved value and publishes no history.
        assertFalse(module.text().contains("\"stablehlo.dynamic_update_slice\""));
        var samples = new double[16];
        Arrays.setAll(samples, i -> i + 1);
        assertScalars(NativeExecution.execute(module, List.of(doubles(2), doubles(samples))), 138, 1);
    }

    @Test void terminalScanReadsThroughLayoutViewsWithoutMaterializingHistory() {
        Tensor initial = Tensor.input(DataType.FLOAT64, Shape.of(2, 3));
        for (int time : new int[]{1, 16}) for (boolean lengthAware : List.of(false, true)) {
            Tensor sequence = Tensor.input(DataType.FLOAT64, Shape.of(time, 2, 3));
            Tensor carry = Tensor.input(initial.descriptor()), step = Tensor.input(initial.descriptor());
            Tensor next = carry.add(step);
            var body = new ScanBody(List.of(carry), List.of(step), List.of(), List.of(next), List.of(next));
            Tensor lengths = Tensor.full(Shape.of(2), ScalarValue.int64(time));
            var scan = lengthAware
                    ? Scan.apply(List.of(initial), List.of(sequence), List.of(), lengths, 1, List.of(OptionalInt.of(0)), body, false)
                    : Scan.apply(List.of(initial), List.of(sequence), List.of(), body, false);
            Tensor history = scan.outputs().getFirst();
            Tensor layout = history.expandDims(1).permute(0, 2, 1, 3).reshape(time, 2, 3).permute(1, 0, 2);
            var outputs = List.of(layout.select(1, -1), layout.sliceAxis(1, time - 1, time));
            var module = lower(outputs, List.of(initial, sequence));
            assertFalse(module.text().contains("\"stablehlo.dynamic_update_slice\""));

            var samples = new double[time * 6];
            Arrays.setAll(samples, i -> i % 6 + 1);
            var expected = new double[6];
            Arrays.setAll(expected, i -> time * (i + 1) + i);
            var actual = NativeExecution.execute(module, List.of(doubles(0, 1, 2, 3, 4, 5), doubles(samples)));
            assertArrayEquals(doubles(expected), actual.get(0));
            assertArrayEquals(doubles(expected), actual.get(1));
        }
    }

    @Test void reverseScanKeepsHistoryWhenTheFirstExecutedStepIsAlsoRead() {
        Tensor initial = scalar(), sequence = Tensor.input(DataType.FLOAT64, Shape.of(16));
        Tensor carry = scalar(), step = scalar(), next = carry.add(step);
        Tensor history = Scan.apply(List.of(initial), List.of(sequence), List.of(),
                new ScanBody(List.of(carry), List.of(step), List.of(), List.of(next), List.of(next)), true)
                .outputs().getFirst();
        Tensor terminal = history.select(0, 0);
        var inputs = List.of(initial, sequence);
        var terminalOnly = lower(List.of(terminal), inputs);
        assertFalse(terminalOnly.text().contains("\"stablehlo.dynamic_update_slice\""));
        var mixed = lower(List.of(terminal, history.select(0, -1)), inputs);
        assertTrue(mixed.text().contains("\"stablehlo.dynamic_update_slice\""));
        var samples = new double[16];
        Arrays.setAll(samples, i -> i + 1);
        var arguments = List.of(doubles(2), doubles(samples));
        assertScalars(NativeExecution.execute(terminalOnly, arguments), 138);
        assertScalars(NativeExecution.execute(mixed, arguments), 138, 18);
    }

    @Test void terminalScanReadDoesNotReplaceMaskedEmissionWithCarry() {
        Tensor initial = Tensor.input(DataType.FLOAT64, Shape.of(2));
        Tensor sequence = Tensor.input(DataType.FLOAT64, Shape.of(3, 2));
        Tensor lengths = Tensor.input(DataType.INT64, Shape.of(2));
        Tensor carry = Tensor.input(initial.descriptor()), step = Tensor.input(initial.descriptor());
        Tensor next = carry.add(step);
        var scan = Scan.apply(List.of(initial), List.of(sequence), List.of(), lengths, 1,
                List.of(OptionalInt.of(0)),
                new ScanBody(List.of(carry), List.of(step), List.of(), List.of(next), List.of(next)), false);
        var module = lower(List.of(scan.outputs().getFirst().select(0, -1), scan.finalCarry().getFirst()),
                List.of(initial, sequence, lengths));
        var actual = NativeExecution.execute(module, List.of(doubles(10, 20), doubles(1, 2, 3, 4, 5, 6), longs(1, 3)));
        assertArrayEquals(doubles(0, 32), actual.get(0));
        assertArrayEquals(doubles(11, 32), actual.get(1));

        Tensor shortLengths = Tensor.full(lengths.descriptor().shape(), ScalarValue.int64(1));
        var shortScan = Scan.apply(List.of(initial), List.of(sequence), List.of(), shortLengths, 1,
                List.of(OptionalInt.of(0)),
                new ScanBody(List.of(carry), List.of(step), List.of(), List.of(next), List.of(next)), false);
        var shortModule = lower(List.of(shortScan.outputs().getFirst().select(0, -1), shortScan.finalCarry().getFirst()),
                List.of(initial, sequence));
        var shortActual = NativeExecution.execute(shortModule, List.of(doubles(10, 20), doubles(1, 2, 3, 4, 5, 6)));
        assertArrayEquals(doubles(0, 0), shortActual.get(0));
        assertArrayEquals(doubles(11, 22), shortActual.get(1));
    }

    @Test void retainedHistoryPortsAndTiedActualRolesRemainDifferentiable() {
        Tensor initial = scalar(), sequence = Tensor.input(DataType.FLOAT64, Shape.of(2));
        Tensor h = scalar(), step = scalar(), next = h.mul(h);
        ScanBody body = new ScanBody(List.of(h), List.of(step), List.of(), List.of(next), List.of());
        var scan = Scan.apply(List.of(initial), List.of(sequence), List.of(), body, false);
        Tensor history = scan.residuals().get(body.retainedValues().indexOf(next)).sum();
        Tensor first = history.backward().get(initial), second = first.backward().get(initial), third = second.backward().get(initial);
        var module = lower(List.of(history, first, second, third), List.of(initial, sequence));
        double x = .8;
        assertScalars(NativeExecution.execute(module, List.of(doubles(x), doubles(0, 0))),
                x * x + Math.pow(x, 4), 2 * x + 4 * Math.pow(x, 3), 2 + 12 * x * x, 24 * x);
        Tensor wh = scalar(), wi = scalar(), ws = scalar();
        Tensor tied = Scan.apply(List.of(initial), List.of(sequence), List.of(initial),
                new ScanBody(List.of(wh), List.of(ws), List.of(wi), List.of(wh.mul(wi)), List.of()), false).finalCarry().getFirst();
        Tensor a = tied.backward().get(initial), b = a.backward().get(initial), d = b.backward().get(initial);
        assertScalars(NativeExecution.execute(lower(List.of(tied, a, b, d), List.of(initial, sequence)), List.of(doubles(x), doubles(0, 0))),
                x * x * x, 3 * x * x, 6 * x, 6);
    }

    @Test void emptyScanAndAbsentWhileCotangentsDoNotEnterSingularBodyArithmetic() {
        Tensor initial = scalar(), sequence = Tensor.input(DataType.FLOAT64, Shape.of(0));
        Tensor h = scalar(), step = scalar();
        Tensor loss = cube(Scan.apply(List.of(initial), List.of(sequence), List.of(),
                new ScanBody(List.of(h), List.of(step), List.of(), List.of(h.sqrt()), List.of()), false).finalCarry().getFirst());
        Tensor a = loss.backward().get(initial), b = a.backward().get(initial), d = b.backward().get(initial);
        assertScalars(NativeExecution.execute(lower(List.of(a, b, d), List.of(initial, sequence)), List.of(doubles(-2), doubles())), 12, -12, 6);
        Tensor ci = integer(), cx = scalar(), cz = scalar(), bi = integer(), bx = scalar(), bz = scalar();
        Tensor output = While.apply(List.of(number(0), initial, constant(0)),
                new FunctionBody(List.of(ci, cx, cz), List.of(ci.lessThan(number(2)))),
                new FunctionBody(List.of(bi, bx, bz), List.of(bi.add(number(1)), bx.mul(bx), bz.sqrt()))).get(1);
        Tensor gradient = output.backward().get(initial);
        assertScalars(NativeExecution.execute(lower(List.of(gradient), List.of(initial)), List.of(doubles(2))), 32);
    }

    @Test void globalScanCotangentsPreserveAbsentContributions() {
        for (boolean reverse : List.of(false, true)) {
            Tensor initial = Tensor.input(DataType.FLOAT64, Shape.of(2));
            Tensor sequence = Tensor.input(DataType.FLOAT64, Shape.of(3, 2));
            Tensor lengths = Tensor.input(DataType.INT64, Shape.of(2)), weight = scalar();
            Tensor h = Tensor.input(initial.descriptor()), step = Tensor.input(initial.descriptor()), w = scalar();
            // The singular first derivative feeds only an absent final-carry cotangent.
            Tensor loss = Scan.apply(List.of(initial), List.of(sequence), List.of(weight), lengths, 1,
                    List.of(OptionalInt.of(0)),
                    new ScanBody(List.of(h), List.of(step), List.of(w), List.of(h.mul(w.sqrt())), List.of(h)), reverse)
                    .outputs().getFirst().sum();
            Tensor first = loss.backward().get(weight);
            var inputs = List.of(initial, sequence, weight, lengths);
            byte[] padded = doubles(Double.NaN, 0, Double.POSITIVE_INFINITY, Double.NaN, Double.NaN, Double.NEGATIVE_INFINITY);
            var firstOrder = lower(List.of(loss, first), inputs);
            assertScalars(NativeExecution.execute(firstOrder, List.of(doubles(Double.NaN, 2), padded, doubles(0), longs(0, 1))), 2, 0);

            Tensor second = first.backward().get(weight), third = second.backward().get(weight);
            var module = lower(List.of(loss, first, second, third), inputs);
            assertScalars(NativeExecution.execute(module, List.of(doubles(Double.NaN, 2), padded, doubles(4), longs(0, 1))), 2, 0, 0, 0);
            assertScalars(NativeExecution.execute(module, List.of(doubles(Double.NaN, Double.POSITIVE_INFINITY),
                    doubles(Double.NaN, Double.NaN, Double.NaN, Double.NaN, Double.NaN, Double.NaN),
                    doubles(Double.NaN), longs(0, 0))), 0, 0, 0, 0);
        }
    }

    @Test void nestedWhileOutputsKeepJointSeedsAndAbsentSingularRoutesDistinct() {
        Tensor h = scalar(), step = scalar();
        Tensor ci = integer(), ca = scalar(), cb = scalar();
        Tensor bi = integer(), ba = scalar(), bb = scalar();
        var loop = While.apply(List.of(number(0), h, h),
                new FunctionBody(List.of(ci, ca, cb), List.of(ci.lessThan(number(1)))),
                new FunctionBody(List.of(bi, ba, bb), List.of(bi.add(number(1)), ba.sqrt(), bb)));
        var body = new ScanBody(List.of(h), List.of(step), List.of(),
                List.of(loop.get(1)), List.of(loop.get(2), loop.get(2)));
        Tensor initial = scalar(), sequence = Tensor.input(DataType.FLOAT64, Shape.of(2));
        var scan = Scan.apply(List.of(initial), List.of(sequence), List.of(), body, false);
        Tensor loss = scan.outputs().get(0).sum().add(scan.outputs().get(1).sum());
        Tensor first = loss.backward().get(initial), second = first.backward().get(initial);
        var module = lower(List.of(loss, first, second), List.of(initial, sequence));
        assertScalars(NativeExecution.execute(module, List.of(doubles(4), doubles(0, 0))), 12, 2.5, -.0625);
        var singular = NativeExecution.execute(module, List.of(doubles(0), doubles(0, 0)));
        assertEquals(Double.POSITIVE_INFINITY,
                ByteBuffer.wrap(singular.get(1)).order(ByteOrder.nativeOrder()).getDouble());
    }

    private static Tensor repeatedProduct(Tensor initial, Tensor weight, Tensor limit) {
        Tensor ci = integer(), cx = scalar(), cw = scalar(), cn = integer();
        Tensor bi = integer(), bx = scalar(), bw = scalar(), bn = integer();
        return While.apply(List.of(number(0), initial), List.of(weight, limit),
                new FunctionBody(List.of(ci, cx, cw, cn), List.of(ci.lessThan(cn))),
                new FunctionBody(List.of(bi, bx, bw, bn), List.of(bi.add(number(1)), bx.mul(bw)))).get(1);
    }
    private static Tensor cube(Tensor value) { return value.mul(value).mul(value); }
    private static Tensor scalar() { return Tensor.input(DataType.FLOAT64, Shape.scalar()); }
    private static Tensor integer() { return Tensor.input(DataType.INT64, Shape.scalar()); }
    private static Tensor number(long value) { return Tensor.scalar(ScalarValue.int64(value)); }
    private static Tensor constant(double value) { return Tensor.scalar(ScalarValue.float64(value)); }
    private static StableHloModule lower(List<Tensor> outputs, List<Tensor> inputs) {
        return StableHloLowering.lower(GraphCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs)));
    }
    private static byte[] doubles(double... values) {
        var bytes = ByteBuffer.allocate(8 * values.length).order(ByteOrder.nativeOrder());
        for (double value : values) bytes.putDouble(value); return bytes.array();
    }
    private static byte[] longs(long... values) {
        var bytes = ByteBuffer.allocate(8 * values.length).order(ByteOrder.nativeOrder());
        for (long value : values) bytes.putLong(value); return bytes.array();
    }
    private static void assertScalars(List<byte[]> actual, double... expected) {
        assertEquals(expected.length, actual.size());
        for (int i = 0; i < expected.length; i++) assertEquals(expected[i],
                ByteBuffer.wrap(actual.get(i)).order(ByteOrder.nativeOrder()).getDouble(), 1e-8 * Math.max(1, Math.abs(expected[i])));
    }
}
