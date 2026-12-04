package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Scan;
import io.github.pho001.synaptik.tensor.ScanBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

class ArtifactControlFlowTest {
    private static final TensorDescriptor SCALAR = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());
    private static final TensorDescriptor INTEGER = new TensorDescriptor(DataType.INT64, Shape.scalar());
    private static final StateSchema EMPTY = new StateSchema(List.of());
    @TempDir Path directory;

    @Test
    void savedIfRetainsLazyBranchesAndItsCapturedPullbackResiduals() throws Exception {
        var predicate = new TensorDescriptor(DataType.BOOL, Shape.scalar());
        var unused = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        Model model = Model.define(PrecisionPolicy.FLOAT64, List.of(predicate, SCALAR, unused), EMPTY, Map.of(),
                (inputs, state, mode) -> {
                    Tensor yes = Tensor.input(SCALAR), no = Tensor.input(SCALAR);
                    Tensor output = new TensorProducer(new StructuredOperation.If(
                            new FunctionBody(List.of(yes), List.of(yes.mul(yes))),
                            new FunctionBody(List.of(no), List.of(no.log()))), List.of(inputs.get(0), inputs.get(1))).output(0);
                    var gradients = output.backward();
                    return ForwardResult.of(List.of(output, gradients.get(inputs.get(1)), gradients.get(Tensor.input(SCALAR))));
                });
        Path file = save(model, "if.synmodel");
        try (var runtime = XlaBackend.open(); var loaded = Execution.on(runtime).load(file).compileInference()) {
            var unusedValue = HostValue.floats(Shape.of(2), 7, 8);
            var yes = loaded.run(List.of(HostValue.copyOf(predicate, new byte[]{1}), scalar(-2), unusedValue));
            assertEquals(4, yes.get(0).toDoubleArray()[0]);
            assertEquals(-4, yes.get(1).toDoubleArray()[0]);
            assertEquals(0, yes.get(2).toDoubleArray()[0]);
            var no = loaded.run(List.of(HostValue.copyOf(predicate, new byte[]{0}), scalar(2), unusedValue));
            assertEquals(Math.log(2), no.get(0).toDoubleArray()[0], 1e-14);
            assertEquals(.5, no.get(1).toDoubleArray()[0], 1e-14);
            assertEquals(0, no.get(2).toDoubleArray()[0]);
        }
    }

    @Test
    void savedWhileRetainsItsLexicalCarryInvariantAndZeroTripBehavior() throws Exception {
        Model model = Model.define(PrecisionPolicy.FLOAT64, List.of(INTEGER, INTEGER), EMPTY, Map.of(),
                (inputs, state, mode) -> {
                    Tensor cc = Tensor.input(INTEGER), cl = Tensor.input(INTEGER);
                    Tensor bc = Tensor.input(INTEGER), bl = Tensor.input(INTEGER);
                    var condition = new FunctionBody(List.of(cc, cl), List.of(new TensorProducer(
                            new ElementwiseOperation.LessThan(), List.of(cc, cl)).output(0)));
                    var body = new FunctionBody(List.of(bc, bl), List.of(bc.add(Tensor.scalar(ScalarValue.int64(1)))));
                    return ForwardResult.of(new TensorProducer(new StructuredOperation.While(condition, body, 1), inputs).output(0));
                });
        Path file = save(model, "while.synmodel");
        try (var runtime = XlaBackend.open(); var loaded = Execution.on(runtime).load(file).compileInference()) {
            assertEquals(5, integer(loaded.run(List.of(integer(0), integer(5))).getFirst()));
            assertEquals(9, integer(loaded.run(List.of(integer(9), integer(5))).getFirst()));
        }
    }

    @Test
    void savedScansRetainOriginalTimeEmissionsAndReverseModeActivity() throws Exception {
        var sequence = new TensorDescriptor(DataType.FLOAT64, Shape.of(3));
        for (boolean reverse : List.of(false, true)) {
            Model model = Model.define(PrecisionPolicy.FLOAT64, List.of(SCALAR, sequence, SCALAR), EMPTY, Map.of(),
                    (inputs, state, mode) -> {
                        Tensor h = Tensor.input(SCALAR), x = Tensor.input(SCALAR), weight = Tensor.input(SCALAR);
                        Tensor next = h.add(x.mul(weight));
                        var body = new ScanBody(List.of(h), List.of(x), List.of(weight), List.of(next), List.of(next.mul(next)));
                        var scan = Scan.apply(List.of(inputs.get(0)), List.of(inputs.get(1)), List.of(inputs.get(2)), body, reverse);
                        Tensor emission = scan.outputs().getFirst(), carry = scan.finalCarry().getFirst();
                        Tensor loss = carry.add(emission.sum());
                        var gradient = loss.backward();
                        return ForwardResult.of(List.of(carry, emission, loss, gradient.get(inputs.get(0)),
                                gradient.get(inputs.get(1)), gradient.get(inputs.get(2))));
                    });
            Path file = save(model, reverse ? "reverse.synmodel" : "scan.synmodel");
            try (var runtime = XlaBackend.open(); var loaded = Execution.on(runtime).load(file).compileInference()) {
                var result = loaded.run(List.of(scalar(1), HostValue.doubles(Shape.of(3), 2, 3, 4), scalar(.5)));
                assertEquals(5.5, result.get(0).toDoubleArray()[0]);
                assertArrayEquals(reverse ? new double[]{30.25, 20.25, 9} : new double[]{4, 12.25, 30.25}, result.get(1).toDoubleArray());
                assertEquals(reverse ? 65 : 52, result.get(2).toDoubleArray()[0]);
                assertEquals(reverse ? 27 : 23, result.get(3).toDoubleArray()[0]);
                assertArrayEquals(reverse ? new double[]{6, 10.5, 13.5} : new double[]{11.5, 9.5, 6}, result.get(4).toDoubleArray());
                assertEquals(reverse ? 195 : 151, result.get(5).toDoubleArray()[0]);
            }
        }
    }

    private Path save(Model model, String name) throws Exception {
        Path file = directory.resolve(name);
        try (var runtime = XlaBackend.open(); var session = Execution.on(runtime).inference(model).compile()) {
            session.save(file);
        }
        return file;
    }
    private static HostValue scalar(double value) { return HostValue.doubles(Shape.scalar(), value); }
    private static HostValue integer(long value) {
        return HostValue.copyOf(INTEGER, ByteBuffer.allocate(Long.BYTES).order(ByteOrder.nativeOrder()).putLong(value).array());
    }
    private static long integer(HostValue value) { return value.data().get(java.lang.foreign.ValueLayout.JAVA_LONG_UNALIGNED, 0); }
}
