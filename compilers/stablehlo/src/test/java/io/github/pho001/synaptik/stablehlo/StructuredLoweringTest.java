package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.graph.specialization.ShapeBindings;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.RecurrentScan;
import io.github.pho001.synaptik.tensor.Scan;
import io.github.pho001.synaptik.tensor.ScanBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.RecurrentDirection;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.OptionalInt;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class StructuredLoweringTest {
    @Test
    void lazyIfGradientsAndDisconnectedTargetsKeepTheirAbiRoles() {
        Tensor predicate = Tensor.input(DataType.BOOL, Shape.scalar());
        Tensor x = scalarInput(), disconnected = scalarInput();
        Tensor unused = Tensor.input(DataType.FLOAT32, Shape.of(2));
        Tensor a = scalarInput(), b = scalarInput();
        var whenTrue = new FunctionBody(List.of(a), List.of(a.mul(a)));
        var whenFalse = new FunctionBody(List.of(b), List.of(b.log()));
        Tensor y = op(new StructuredOperation.If(whenTrue, whenFalse), predicate, x);
        var module = lower(CaptureRequest.withGradients(List.of(y), y, List.of(x, disconnected))
                .withInputs(List.of(predicate, x, unused)));
        var result = NativeExecution.execute(module, List.of(new byte[]{1}, doubles(-2), new byte[8]));
        assertEquals(4, readDouble(result.get(module.forwardResults().getFirst())));
        assertEquals(-4, readDouble(result.get(module.gradients().get(0).resultIndex())));
        assertEquals(0, readLong(result.get(module.gradients().get(1).resultIndex())));
        var other = NativeExecution.execute(module, List.of(new byte[]{0}, doubles(2), new byte[8]));
        assertEquals(Math.log(2), readDouble(other.get(module.forwardResults().getFirst())), 1e-14);
        assertEquals(.5, readDouble(other.get(module.gradients().get(0).resultIndex())), 1e-14);
    }

    @Test
    void anInactiveBranchDoesNotRejectItsInvalidIndices() {
        Tensor predicate = Tensor.input(DataType.BOOL, Shape.scalar());
        Tensor data = Tensor.input(DataType.FLOAT64, Shape.of(1));
        Tensor index = Tensor.input(DataType.INT64, Shape.scalar());
        Tensor td = Tensor.input(data.descriptor()), ti = Tensor.input(index.descriptor());
        Tensor fd = Tensor.input(data.descriptor()), fi = Tensor.input(index.descriptor());
        var yes = new FunctionBody(List.of(td, ti), List.of(op(new IndexOperation.Select(0, 0), td)));
        var no = new FunctionBody(List.of(fd, fi), List.of(op(new IndexOperation.Gather(0), fd, fi)));
        Tensor selected = op(new StructuredOperation.If(yes, no), predicate, data, index);
        var module = lower(CaptureRequest.forward(List.of(selected)).withInputs(List.of(predicate, data, index)));
        assertEquals(7, readDouble(NativeExecution.execute(module, List.of(new byte[]{1}, doubles(7), longs(9))).getFirst()));
        assertThrows(IllegalArgumentException.class,
                () -> NativeExecution.execute(module, List.of(new byte[]{0}, doubles(7), longs(9))));
    }

    @Test
    void whileCarriesAndInvariantOperandsAreLexicallyBound() {
        Tensor initial = integerInput(), limit = integerInput();
        Tensor cc = integerInput(), cl = integerInput(), bc = integerInput(), bl = integerInput();
        var condition = new FunctionBody(List.of(cc, cl), List.of(op(new ElementwiseOperation.LessThan(), cc, cl)));
        var body = new FunctionBody(List.of(bc, bl), List.of(bc.add(Tensor.scalar(ScalarValue.int64(1)))));
        Tensor result = op(new StructuredOperation.While(condition, body, 1), initial, limit);
        var module = lower(CaptureRequest.forward(List.of(result)).withInputs(List.of(initial, limit)));
        assertEquals(5, readLong(NativeExecution.execute(module, List.of(longs(0), longs(5))).getFirst()));
        assertEquals(9, readLong(NativeExecution.execute(module, List.of(longs(9), longs(5))).getFirst()));
    }

    @Test
    void aFailureInWhileConditionEscapesWithoutLosingItsStatus() {
        Tensor initial = integerInput(), data = Tensor.input(DataType.FLOAT64, Shape.of(1));
        Tensor ci = integerInput(), cd = Tensor.input(data.descriptor());
        Tensor bi = integerInput(), bd = Tensor.input(data.descriptor());
        Tensor gathered = op(new IndexOperation.Gather(0), cd, ci);
        Tensor positive = op(new ElementwiseOperation.GreaterThan(), gathered, Tensor.scalar(ScalarValue.float64(0)));
        Tensor bounded = op(new ElementwiseOperation.LessThan(), ci, Tensor.scalar(ScalarValue.int64(3)));
        var condition = new FunctionBody(List.of(ci, cd), List.of(op(new ElementwiseOperation.LogicalAnd(), positive, bounded)));
        var body = new FunctionBody(List.of(bi, bd), List.of(bi.add(Tensor.scalar(ScalarValue.int64(1)))));
        Tensor result = op(new StructuredOperation.While(condition, body, 1), initial, data);
        var module = lower(CaptureRequest.forward(List.of(result)).withInputs(List.of(initial, data)));
        assertThrows(IllegalArgumentException.class, () -> NativeExecution.execute(module, List.of(longs(0), doubles(1))));
    }

    @Test
    void scanGradientsAndEmissionsFollowOriginalTimeInBothDirections() {
        for (boolean reverse : List.of(false, true)) {
            Tensor initial = scalarInput(), sequence = Tensor.input(DataType.FLOAT64, Shape.of(3)), weight = scalarInput();
            Tensor h = scalarInput(), x = scalarInput(), w = scalarInput();
            Tensor next = h.add(x.mul(w));
            var body = new ScanBody(List.of(h), List.of(x), List.of(w), List.of(next), List.of(next.mul(next)));
            var scan = Scan.apply(List.of(initial), List.of(sequence), List.of(weight), body, reverse);
            Tensor emission = scan.outputs().getFirst(), carry = scan.finalCarry().getFirst();
            Tensor loss = carry.add(op(new Operation.Sum(List.of(0), false), emission));
            var module = lower(CaptureRequest.withGradients(List.of(carry, emission, loss), loss,
                    List.of(initial, sequence, weight)).withInputs(List.of(initial, sequence, weight)));
            var result = NativeExecution.execute(module, List.of(doubles(1), doubles(2, 3, 4), doubles(.5)));
            assertEquals(5.5, readDouble(result.get(module.forwardResults().get(0))));
            assertArrayEquals(reverse ? new double[]{30.25, 20.25, 9} : new double[]{4, 12.25, 30.25},
                    readDoubles(result.get(module.forwardResults().get(1))));
            assertEquals(reverse ? 65 : 52, readDouble(result.get(module.forwardResults().get(2))));
            assertEquals(reverse ? 27 : 23, readDouble(result.get(module.gradients().get(0).resultIndex())));
            assertArrayEquals(reverse ? new double[]{6, 10.5, 13.5} : new double[]{11.5, 9.5, 6},
                    readDoubles(result.get(module.gradients().get(1).resultIndex())));
            assertEquals(reverse ? 195 : 151, readDouble(result.get(module.gradients().get(2).resultIndex())));
        }
    }

    @Test
    void reverseActivityTracksEachRowsFirstVisitedStepInsteadOfMultiplyingAbsentCotangents() {
        Tensor initial = Tensor.input(DataType.FLOAT64, Shape.of(2));
        Tensor sequence = Tensor.input(DataType.FLOAT64, Shape.of(3, 2));
        Tensor lengths = Tensor.input(DataType.INT64, Shape.of(2));
        Tensor h = Tensor.input(initial.descriptor()), x = Tensor.input(initial.descriptor());
        var body = new ScanBody(List.of(h), List.of(x), List.of(), List.of(h.mul(x)), List.of(h));
        var scan = Scan.apply(List.of(initial), List.of(sequence), List.of(), lengths, 1,
                List.of(OptionalInt.of(0)), body, false);
        Tensor loss = op(new Operation.Sum(List.of(0, 1), false), scan.outputs().getFirst());
        var module = lower(CaptureRequest.withGradients(List.of(scan.finalCarry().getFirst(), scan.outputs().getFirst(), loss),
                loss, List.of(initial, sequence)).withInputs(List.of(initial, sequence, lengths)));
        var result = NativeExecution.execute(module, List.of(doubles(1, 1),
                doubles(Double.POSITIVE_INFINITY, 2, Double.NaN, 3, Double.NEGATIVE_INFINITY, Double.NaN), longs(1, 2)));
        assertArrayEquals(new double[]{Double.POSITIVE_INFINITY, 6}, readDoubles(result.get(module.forwardResults().get(0))));
        assertArrayEquals(new double[]{1, 1, 0, 2, 0, 0}, readDoubles(result.get(module.forwardResults().get(1))));
        assertEquals(4, readDouble(result.get(module.forwardResults().get(2))));
        assertArrayEquals(new double[]{1, 3}, readDoubles(result.get(module.gradients().get(0).resultIndex())));
        assertArrayEquals(new double[]{0, 1, 0, 0, 0, 0}, readDoubles(result.get(module.gradients().get(1).resultIndex())));
    }

    @Test
    void fullLengthScansPreserveAbsentCotangentsWithoutALengthCheck() {
        for (boolean reverse : List.of(false, true)) {
            Tensor initial = Tensor.input(DataType.FLOAT64, Shape.of(2));
            Tensor sequence = Tensor.input(DataType.FLOAT64, Shape.of(2, 2));
            Tensor lengths = Tensor.full(Shape.of(2), ScalarValue.int64(2));
            Tensor h = Tensor.input(initial.descriptor()), x = Tensor.input(initial.descriptor());
            var body = new ScanBody(List.of(h), List.of(x), List.of(), List.of(h.mul(x)), List.of(h));
            var scan = Scan.apply(List.of(initial), List.of(sequence), List.of(), lengths, 1,
                    List.of(OptionalInt.of(0)), body, reverse);
            Tensor history = scan.outputs().getFirst(), last = scan.finalCarry().getFirst();
            Tensor loss = history.sum();
            var module = lower(CaptureRequest.withGradients(List.of(last, history), loss, List.of(initial, sequence))
                    .withInputs(List.of(initial, sequence)));
            assertTrue(module.errorResult().isEmpty(), "known full lengths need no private error result");
            double inf = Double.POSITIVE_INFINITY;
            var result = NativeExecution.execute(module, List.of(doubles(1, 1),
                    reverse ? doubles(inf, 3, 2, 5) : doubles(2, 3, inf, 5)));
            assertArrayEquals(new double[]{inf, 15}, readDoubles(result.get(module.forwardResults().get(0))));
            assertArrayEquals(reverse ? new double[]{2, 5, 1, 1} : new double[]{1, 1, 2, 3},
                    readDoubles(result.get(module.forwardResults().get(1))));
            assertArrayEquals(reverse ? new double[]{3, 6} : new double[]{3, 4},
                    readDoubles(result.get(module.gradients().get(0).resultIndex())));
            assertArrayEquals(reverse ? new double[]{0, 0, 1, 1} : new double[]{1, 1, 0, 0},
                    readDoubles(result.get(module.gradients().get(1).resultIndex())));
        }
    }

    @Test
    void batchOneSpecializationDoesNotReplaceLexicalRowIdentityWithEqualExtents() {
        var batch = new DynamicDimension("B");
        Shape row = Shape.ofDimensions(batch, new StaticDimension(1));
        Shape transposed = Shape.ofDimensions(new StaticDimension(1), batch);
        Tensor initial = Tensor.input(DataType.FLOAT64, row);
        Tensor sequence = Tensor.input(DataType.FLOAT64, Shape.ofDimensions(new StaticDimension(2), batch, new StaticDimension(1)));
        Tensor lengths = Tensor.input(DataType.INT64, Shape.ofDimensions(batch));
        Tensor h = Tensor.input(initial.descriptor()), x = Tensor.input(initial.descriptor());
        Tensor reduced = op(new Operation.Sum(List.of(0), false), h.reshape(transposed));
        Tensor next = op(new Operation.ExpandDims(1), reduced);
        var body = new ScanBody(List.of(h), List.of(x), List.of(), List.of(next), List.of(next));
        var scan = Scan.apply(List.of(initial), List.of(sequence), List.of(), lengths, 1,
                List.of(OptionalInt.of(0)), body, false);
        var request = CaptureRequest.forward(List.of(scan.finalCarry().getFirst(), scan.outputs().getFirst()))
                .withInputs(List.of(initial, sequence, lengths));
        var module = StableHloLowering.lower(GraphCapture.capture(request), new ShapeBindings(Map.of(batch, 1L)));
        var result = NativeExecution.execute(module, List.of(doubles(-0.0), doubles(0, 0), longs(1)));
        assertEquals(Long.MIN_VALUE, readLong(result.get(0)));
        assertEquals(Long.MIN_VALUE, ByteBuffer.wrap(result.get(1)).order(ByteOrder.nativeOrder()).getLong());
        assertEquals(0, ByteBuffer.wrap(result.get(1)).order(ByteOrder.nativeOrder()).getLong(8));
    }

    @Test
    void aScanBodyCanNestIfAndWhileWithoutConfusingLocalValueIds() {
        Tensor initial = integerInput(), sequence = Tensor.input(DataType.INT64, Shape.of(3));
        Tensor h = integerInput(), step = integerInput();
        Tensor th = integerInput(), ts = integerInput(), fh = integerInput(), fs = integerInput();
        Tensor wc = integerInput(), wl = integerInput(), bc = integerInput(), bl = integerInput();
        var condition = new FunctionBody(List.of(wc, wl), List.of(op(new ElementwiseOperation.LessThan(), wc, wl)));
        var update = new FunctionBody(List.of(bc, bl), List.of(bc.add(Tensor.scalar(ScalarValue.int64(1)))));
        Tensor loop = op(new StructuredOperation.While(condition, update, 1), th, ts);
        var yes = new FunctionBody(List.of(th, ts), List.of(loop));
        var no = new FunctionBody(List.of(fh, fs), List.of(fh));
        Tensor positive = op(new ElementwiseOperation.GreaterThan(), step, Tensor.scalar(ScalarValue.int64(0)));
        Tensor next = op(new StructuredOperation.If(yes, no), positive, h, step);
        var body = new ScanBody(List.of(h), List.of(step), List.of(), List.of(next), List.of(next));
        var scan = Scan.apply(List.of(initial), List.of(sequence), List.of(), body, false);
        var module = lower(CaptureRequest.forward(List.of(scan.finalCarry().getFirst(), scan.outputs().getFirst()))
                .withInputs(List.of(initial, sequence)));
        var result = NativeExecution.execute(module, List.of(longs(0), longs(1, -2, 2)));
        assertEquals(2, readLong(result.get(0)));
        assertArrayEquals(new long[]{1, 1, 2}, readLongs(result.get(1)));
    }

    @Test
    void preparedGradientAndForwardRoleCanShareOnePhysicalResult() {
        Tensor x = scalarInput(), loss = x.mul(x);
        var gradients = loss.backward();
        Tensor value = gradients.get(x);
        var module = lower(CaptureRequest.fromGradients(List.of(value), gradients, List.of(x)).withInputs(List.of(x)));
        var result = NativeExecution.execute(module, List.of(doubles(3)));
        assertEquals(module.forwardResults().getFirst().intValue(), module.gradients().getFirst().resultIndex());
        assertEquals(6, readDouble(result.get(module.gradients().getFirst().resultIndex())));
    }

    @Test
    void lowRecurrentBackwardReconstructsThePrivateFloat32Trajectory() {
        Tensor sequence = Tensor.input(DataType.FLOAT16, Shape.of(3, 1, 1));
        Tensor lengths = Tensor.input(DataType.INT64, Shape.of(1));
        Tensor initial = Tensor.input(DataType.FLOAT16, Shape.of(1, 1));
        Tensor wi = Tensor.input(initial.descriptor()), wh = Tensor.input(initial.descriptor());
        var recurrent = RecurrentScan.rnn(sequence, lengths, initial, wi, wh, RecurrentDirection.FORWARD);
        Tensor loss = op(new Operation.Sum(List.of(0, 1), false), recurrent.finalHidden());
        var module = lower(CaptureRequest.withGradients(List.of(recurrent.finalHidden()), loss, List.of(initial))
                .withInputs(List.of(sequence, lengths, initial, wi, wh)));
        var result = NativeExecution.execute(module, List.of(halves(.5f, .5f, .5f), longs(3), halves(.1f), halves(.5f), halves(1.5f)));
        assertEquals(15056, readShort(result.get(module.forwardResults().getFirst())) & 0xffff);
        // Per-timestep FLOAT16 reconstruction instead yields 14059 for this gradient.
        assertEquals(14056, readShort(result.get(module.gradients().getFirst().resultIndex())) & 0xffff);
    }


    @Test
    void aNumericalZeroCotangentRemainsPresent() {
        Tensor initial = scalarInput(), sequence = Tensor.input(DataType.FLOAT64, Shape.of(2));
        Tensor h = scalarInput(), x = scalarInput();
        var body = new ScanBody(List.of(h), List.of(x), List.of(), List.of(h.mul(x)), List.of(h));
        var scan = Scan.apply(List.of(initial), List.of(sequence), List.of(), body, false);
        Tensor sum = op(new Operation.Sum(List.of(0), false), scan.outputs().getFirst());
        Tensor loss = sum.mul(Tensor.scalar(ScalarValue.float64(0)));
        var module = lower(CaptureRequest.withGradients(List.of(), loss, List.of(initial))
                .withInputs(List.of(initial, sequence)));
        var result = NativeExecution.execute(module, List.of(doubles(1), doubles(Double.POSITIVE_INFINITY, 2)));
        assertTrue(Double.isNaN(readDouble(result.get(module.gradients().getFirst().resultIndex()))));
    }

    @Test
    void lengthAwareScansSkipCheckedControlFlowOnlyOutsideTheValidPrefix() {
        for (boolean reverse : List.of(false, true)) {
            Tensor initial = Tensor.input(DataType.FLOAT64, Shape.of(2));
            Tensor sequence = Tensor.input(DataType.INT64, Shape.of(3, 2));
            Tensor data = Tensor.input(DataType.FLOAT64, Shape.of(1));
            Tensor lengths = Tensor.input(DataType.INT64, Shape.of(2));
            Tensor h = Tensor.input(initial.descriptor()), index = Tensor.input(DataType.INT64, Shape.of(2));
            Tensor d = Tensor.input(data.descriptor());
            Tensor td = Tensor.input(data.descriptor()), ti = Tensor.input(index.descriptor());
            Tensor fd = Tensor.input(data.descriptor()), fi = Tensor.input(index.descriptor());
            Tensor checked = op(new StructuredOperation.If(
                    new FunctionBody(List.of(td, ti), List.of(op(new IndexOperation.Gather(0), td, ti))),
                    new FunctionBody(List.of(fd, fi), List.of(op(new IndexOperation.Gather(0), fd,
                            fi.mul(Tensor.scalar(ScalarValue.int64(0))))))),
                    Tensor.scalar(ScalarValue.bool(true)), d, index);
            Tensor next = h.add(checked);
            var scan = Scan.apply(List.of(initial), List.of(sequence), List.of(data), lengths, 1,
                    List.of(OptionalInt.of(0)),
                    new ScanBody(List.of(h), List.of(index), List.of(d), List.of(next), List.of(next)), reverse);
            Tensor loss = scan.outputs().getFirst().sum();
            var module = lower(CaptureRequest.withGradients(
                    List.of(scan.finalCarry().getFirst(), scan.outputs().getFirst(), loss), loss, List.of(initial, data))
                    .withInputs(List.of(initial, sequence, data, lengths)));
            var arguments = List.of(doubles(1, 2), longs(0, 0, 9, 0, 9, 9), doubles(10), longs(1, 2));
            var result = NativeExecution.execute(module, arguments);
            assertArrayEquals(new double[]{11, 22}, readDoubles(result.get(module.forwardResults().get(0))));
            assertArrayEquals(reverse ? new double[]{11, 22, 0, 12, 0, 0} : new double[]{11, 12, 0, 22, 0, 0},
                    readDoubles(result.get(module.forwardResults().get(1))));
            assertEquals(45, readDouble(result.get(module.forwardResults().get(2))));
            assertArrayEquals(new double[]{1, 2}, readDoubles(result.get(module.gradients().get(0).resultIndex())));
            assertArrayEquals(new double[]{4}, readDoubles(result.get(module.gradients().get(1).resultIndex())));

            byte[] untouched = longs(0x7ff0000000000001L, Long.MIN_VALUE);
            var empty = NativeExecution.execute(module, List.of(untouched, longs(9, -1, 9, -1, 9, -1), doubles(Double.NaN), longs(0, 0)));
            assertArrayEquals(readDoubles(untouched), readDoubles(empty.get(module.forwardResults().get(0))));
            assertArrayEquals(new double[6], readDoubles(empty.get(module.forwardResults().get(1))));
            assertEquals(0, readDouble(empty.get(module.forwardResults().get(2))));
            assertArrayEquals(new double[2], readDoubles(empty.get(module.gradients().get(0).resultIndex())));
            assertEquals(0, readDouble(empty.get(module.gradients().get(1).resultIndex())));
            assertThrows(IllegalArgumentException.class,
                    () -> NativeExecution.execute(module, List.of(doubles(1, 2), longs(0, 0, 9, 0, 9, 9), doubles(10), longs(1, 3))));
            for (long invalid : new long[]{-1, 4}) {
                var failure = assertThrows(IllegalArgumentException.class,
                        () -> NativeExecution.execute(module, List.of(doubles(1, 2), longs(9, 9, 9, 9, 9, 9), doubles(10), longs(0, invalid))));
                assertTrue(failure.getMessage().contains("validLengths"));
            }
            var recovered = NativeExecution.execute(module, arguments);
            for (int i = 0; i < result.size(); i++) assertArrayEquals(result.get(i), recovered.get(i));
        }
    }

    @Test
    void lengthAwareEmptyTimeStillChecksLengthsWithoutEnteringTheBody() {
        Tensor initial = Tensor.input(DataType.FLOAT64, Shape.of(1));
        Tensor sequence = Tensor.input(DataType.FLOAT64, Shape.of(0, 1));
        Tensor lengths = Tensor.input(DataType.INT64, Shape.of(1));
        Tensor h = Tensor.input(initial.descriptor()), x = Tensor.input(initial.descriptor());
        var scan = Scan.apply(List.of(initial), List.of(sequence), List.of(), lengths, 1,
                List.of(OptionalInt.of(0)),
                new ScanBody(List.of(h), List.of(x), List.of(), List.of(h.sqrt()), List.of(h)), true);
        var module = lower(CaptureRequest.forward(List.of(scan.finalCarry().getFirst(), scan.outputs().getFirst()))
                .withInputs(List.of(initial, sequence, lengths)));
        byte[] untouched = longs(0x7ff0000000000001L);
        var result = NativeExecution.execute(module, List.of(untouched, doubles(), longs(0)));
        assertArrayEquals(readDoubles(untouched), readDoubles(result.getFirst()));
        assertEquals(0, result.get(1).length);
        var failure = assertThrows(IllegalArgumentException.class,
                () -> NativeExecution.execute(module, List.of(untouched, doubles(), longs(1))));
        assertTrue(failure.getMessage().contains("validLengths"));
        assertArrayEquals(readDoubles(untouched), readDoubles(NativeExecution.execute(module, List.of(untouched, doubles(), longs(0))).getFirst()));
    }

    @Test
    void lengthAwarePrefixesPreserveCoordinatesAndGradients() {
        int time = 17, batch = 7;
        long[] maximumLengths = {0, 1, 7, 8, 9, 16, 17};
        for (boolean reverse : List.of(false, true)) {
            Tensor initial = Tensor.input(DataType.FLOAT64, Shape.of(batch));
            Tensor sequence = Tensor.input(DataType.FLOAT64, Shape.of(time, batch));
            Tensor weight = scalarInput();
            Tensor lengths = Tensor.input(DataType.INT64, Shape.of(batch));
            Tensor h = Tensor.input(initial.descriptor()), x = Tensor.input(DataType.FLOAT64, Shape.of(batch));
            Tensor w = Tensor.input(weight.descriptor()), next = h.add(x.mul(w));
            var scan = Scan.apply(List.of(initial), List.of(sequence), List.of(weight), lengths, 1,
                    List.of(OptionalInt.of(0)),
                    new ScanBody(List.of(h), List.of(x), List.of(w), List.of(next), List.of(next)), reverse);
            Tensor last = scan.finalCarry().getFirst(), history = scan.outputs().getFirst();
            Tensor loss = last.sum().add(history.sum());
            var module = lower(CaptureRequest.withGradients(List.of(last, history), loss,
                    List.of(sequence, initial, weight)).withInputs(List.of(initial, sequence, weight, lengths)));
            double[] start = {-0.0, 1, 2, 3, 4, 5, 6};
            for (int cap : new int[]{0, 2, 8, 9, 16, 17}) {
                long[] valid = new long[batch];
                double[] values = new double[time * batch], expectedLast = start.clone();
                double[] expectedHistory = new double[values.length], dx = new double[values.length], dh = new double[batch];
                double dw = 0;
                Arrays.fill(values, Double.NaN);
                for (int row = 0; row < batch; row++) {
                    valid[row] = Math.min(cap, maximumLengths[row]);
                    dh[row] = valid[row] + 1;
                    for (int t = 0; t < valid[row]; t++) {
                        int index = t * batch + row;
                        values[index] = 1 + t + row;
                        double coefficient = reverse ? t + 2 : valid[row] - t + 1;
                        dx[index] = coefficient * .5;
                        dw += coefficient * values[index];
                    }
                    for (int iteration = 0; iteration < time; iteration++) {
                        int t = reverse ? time - 1 - iteration : iteration;
                        if (t < valid[row]) {
                            expectedLast[row] += values[t * batch + row] * .5;
                            expectedHistory[t * batch + row] = expectedLast[row];
                        }
                    }
                }
                var result = NativeExecution.execute(module, List.of(doubles(start), doubles(values), doubles(.5), longs(valid)));
                assertArrayEquals(expectedLast, readDoubles(result.get(module.forwardResults().get(0))));
                assertArrayEquals(expectedHistory, readDoubles(result.get(module.forwardResults().get(1))));
                assertArrayEquals(dx, readDoubles(result.get(module.gradients().get(0).resultIndex())));
                assertArrayEquals(dh, readDoubles(result.get(module.gradients().get(1).resultIndex())));
                assertEquals(dw, readDouble(result.get(module.gradients().get(2).resultIndex())));
            }
            for (long invalid : new long[]{-1, time + 1L}) {
                long[] valid = maximumLengths.clone();
                valid[0] = invalid;
                var failure = assertThrows(IllegalArgumentException.class, () -> NativeExecution.execute(module, 
                        List.of(doubles(start), doubles(new double[time * batch]), doubles(.5), longs(valid))));
                assertTrue(failure.getMessage().contains("validLengths"));
            }
        }
    }

    private static StableHloModule lower(CaptureRequest request) { return StableHloLowering.lower(GraphCapture.capture(request)); }
    private static Tensor scalarInput() { return Tensor.input(DataType.FLOAT64, Shape.scalar()); }
    private static Tensor integerInput() { return Tensor.input(DataType.INT64, Shape.scalar()); }
    private static Tensor op(Operation operation, Tensor... inputs) { return new TensorProducer(operation, List.of(inputs)).output(0); }
    private static byte[] doubles(double... values) {
        var buffer = ByteBuffer.allocate(values.length * 8).order(ByteOrder.nativeOrder());
        for (double value : values) buffer.putDouble(value); return buffer.array();
    }
    private static byte[] longs(long... values) {
        var buffer = ByteBuffer.allocate(values.length * 8).order(ByteOrder.nativeOrder());
        for (long value : values) buffer.putLong(value); return buffer.array();
    }
    private static byte[] halves(float... values) {
        var buffer = ByteBuffer.allocate(values.length * 2).order(ByteOrder.nativeOrder());
        for (float value : values) buffer.putShort(ScalarValue.float16(value).float16Bits()); return buffer.array();
    }
    private static double readDouble(byte[] bytes) { return ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder()).getDouble(); }
    private static long readLong(byte[] bytes) { return ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder()).getLong(); }
    private static short readShort(byte[] bytes) { return ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder()).getShort(); }
    private static double[] readDoubles(byte[] bytes) {
        var buffer = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder()).asDoubleBuffer();
        var result = new double[buffer.remaining()]; buffer.get(result); return result;
    }
    private static long[] readLongs(byte[] bytes) {
        var buffer = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder()).asLongBuffer();
        var result = new long[buffer.remaining()]; buffer.get(result); return result;
    }
}
