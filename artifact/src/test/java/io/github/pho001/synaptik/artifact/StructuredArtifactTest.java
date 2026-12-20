package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Builtin;
import io.github.pho001.synaptik.artifact.StructuredGraph.If;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kernel;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kind;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StateBinding;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.NodeId;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.GraphRngState;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.ops.RandomOps;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.*;

class StructuredArtifactTest {
    private static final TensorDescriptor FLOAT = new TensorDescriptor(DataType.FLOAT32, Shape.scalar());
    private static final ValueType.Tensor FLOAT_TYPE = new ValueType.Tensor(FLOAT);
    private static final ValueType.OptionalValue OPTIONAL_FLOAT = new ValueType.OptionalValue(FLOAT_TYPE);
    private static final Port CHOOSE = new Port("choose", new ValueType.Tensor(new TensorDescriptor(DataType.BOOL, Shape.scalar())));
    private static final Port WEIGHT = new Port("weight", FLOAT_TYPE);
    private static final Port RESULT = new Port("result", OPTIONAL_FLOAT);
    private static final StateSchema EMPTY = new StateSchema(List.of());
    private static final StateSchema GLOBAL = new StateSchema(List.of(new StateEntry("weights/model", StateRole.BUFFER, FLOAT)));

    @TempDir Path directory;

    @Test void sliceInfersKnownAxesAndDefersSymbolicLengths() {
        var input = new Port("input", new ValueType.Text(Shape.ofDimensions(new DynamicDimension("rows"),
                new StaticDimension(5), new StaticDimension(0))));
        var slice = ValueIndexingOps.slice(input, List.of(1L, -4L, Long.MIN_VALUE), List.of(3L, Long.MAX_VALUE, 5L),
                Optional.of(List.of(0L, -2L, -1L)), "result");
        var shape = ((ValueType.Text) slice.outputs().getFirst().type()).shape();
        assertTrue(shape.dimension(0).staticSize().isEmpty());
        assertEquals(4, shape.dimension(1).staticSize().orElseThrow());
        assertEquals(0, shape.dimension(2).staticSize().orElseThrow());
        assertThrows(IllegalArgumentException.class, () -> ValueIndexingOps.slice(input,
                List.of(0L, 0L), List.of(2L, 2L), Optional.of(List.of(0L, -3L)), "out"));
        assertThrows(ArithmeticException.class, () -> ValueIndexingOps.slice(input,
                List.of(0L), List.of(1L), Optional.of(List.of(1L << 32)), "out"));
    }

    @Test void preservesQuantizationMetadataWithoutChangingTheExecutionFingerprint() throws Exception {
        var scale = new Port("scale", FLOAT_TYPE);
        var description = Optional.of(new GraphAnnotations.Region("predict", "", Map.of()));
        var inputs = List.of(WEIGHT, scale);
        var outputs = List.of(WEIGHT);
        var annotation = new GraphAnnotations.Quantization("weight", Map.of("SCALE_TENSOR", "scale"));
        var plain = ModelProgram.structured(new StructuredGraph(new Block(inputs, List.of(), outputs, description), EMPTY));
        var annotated = ModelProgram.structured(new StructuredGraph(
                new Block(inputs, List.of(), outputs, description, List.of(annotation)), EMPTY));
        assertEquals(Artifacts.programFingerprint(plain), Artifacts.programFingerprint(annotated));
        var state = StateSnapshot.of(EMPTY, Map.of());
        for (var program : List.of(plain, annotated)) {
            var file = directory.resolve(program == plain ? "described.synmodel" : "quantized.synmodel");
            Artifacts.save(file, new ModelArtifact(program, state));
            assertEquals(program, Artifacts.load(file).program());
        }
        var invalid = new GraphAnnotations.Quantization("weight", Map.of("SCALE_TENSOR", "missing"));
        var broken = ModelProgram.structured(new StructuredGraph(
                new Block(inputs, List.of(), outputs, description, List.of(invalid)), EMPTY));
        assertThrows(IllegalArgumentException.class, () -> new ModelArtifact(broken, state));
    }

    @Test void persistsKernelStateLinksAndLexicalOptionalBranches() throws Exception {
        var snapshot = StateSnapshot.of(GLOBAL, Map.of("weights/model", new byte[Float.BYTES]));
        var program = optionalProgram(List.of(), OptionalInt.empty());
        var file = directory.resolve("optional.synmodel");
        Artifacts.save(file, new ModelArtifact(program, snapshot));
        var restored = Artifacts.load(file);
        assertEquals(program, restored.program());
        assertEquals(GLOBAL, restored.state().schema());
        assertEquals(List.of("choose"), restored.program().inputNames());
        assertEquals(List.of("result"), restored.program().outputNames());
        assertThrows(IllegalStateException.class, restored.program()::inference);
        String fingerprint = Artifacts.programFingerprint(program);
        assertEquals(fingerprint, Artifacts.programFingerprint(restored.program()));
        assertEquals(fingerprint, Artifacts.programFingerprint(program.withPortNames(List.of("c"), List.of("y"))));
        assertNotEquals(fingerprint, Artifacts.programFingerprint(optionalProgram(List.of("weight"), OptionalInt.empty())));
    }

    @Test void persistsPrivateStructuredStateAndPublicDefaults() throws Exception {
        var fallback = new Port("storage", FLOAT_TYPE);
        var argument = new Port("override", FLOAT_TYPE);
        var required = new Port("required", FLOAT_TYPE);
        var load = new StructuredGraph.ValueConstant(fallback, List.of(), List.of("weights/model"));
        var privateRead = new Builtin(Kind.STATE_VALUE, List.of(fallback.name()), List.of(WEIGHT), 0, false);
        var init = new StatefulTraining.ValueStep(new StructuredGraph(new Block(List.of(), List.of(load, privateRead),
                List.of(WEIGHT)), GLOBAL), 0, Map.of(), Map.of("weights/model", 0));
        var defaultRead = new Builtin(Kind.DEFAULT_INPUT, List.of(fallback.name()), List.of(argument), 0, false);
        var update = new StatefulTraining.ValueStep(new StructuredGraph(new Block(List.of(required), List.of(load, defaultRead),
                List.of(argument)), GLOBAL), 1, Map.of(), Map.of("weights/model", 0));
        var training = new StatefulTraining(GLOBAL, Map.of(), List.of(new StatefulTraining.Algorithm(
                "structured", Optional.of(init), Optional.of(update))));
        var metadata = new ModelMetadata("structured", "", "", "", 0, "", Map.of("owner", "team"), "", Map.of());
        var inference = optionalProgram(List.of(), OptionalInt.empty()).withMetadata(metadata);
        var program = inference.withStatefulTraining(training);
        var snapshot = StateSnapshot.of(GLOBAL, Map.of("weights/model", new byte[Float.BYTES]));
        var file = directory.resolve("structured-training.synmodel");
        Artifacts.save(file, new ModelArtifact(program, snapshot));
        var restored = Artifacts.load(file).program();
        assertEquals(program, restored);
        assertEquals(inference, restored.inferenceOnly());
        assertEquals(Artifacts.programFingerprint(program), Artifacts.programFingerprint(restored));
        assertEquals(List.of("required"), update.inputs());
        assertEquals(List.of("override"), update.outputs());
        var publicDefaultInInit = new StatefulTraining.ValueStep(new StructuredGraph(new Block(List.of(),
                List.of(load, defaultRead), List.of(argument)), GLOBAL), 0, Map.of(), Map.of("weights/model", 0));
        assertThrows(IllegalArgumentException.class,
                () -> new StatefulTraining.Algorithm("invalid", Optional.of(publicDefaultInInit), Optional.empty()));
    }

    @Test void persistsInterchangeTensorTraining() throws Exception {
        var id = new ValueId(0);
        var graph = new Graph(List.of(new GraphValue(id, FLOAT)), List.of(), List.of(id), List.of(id));
        var captured = new StatefulGraph(new CapturedGraph(graph, List.of(id), List.of()), EMPTY, List.of(), 1);
        var step = new StatefulTraining.Step(captured, List.of("x"), List.of("y"));
        var training = new StatefulTraining(GLOBAL, Map.of(), List.of(new StatefulTraining.Algorithm(
                "algorithm", Optional.empty(), Optional.of(step))));
        var program = optionalProgram(List.of(), OptionalInt.empty()).withStatefulTraining(training)
                .withPortNames(List.of("selector"), List.of("prediction"));
        var snapshot = StateSnapshot.of(GLOBAL, Map.of("weights/model", new byte[Float.BYTES]));
        var model = new ModelArtifact(program, snapshot);
        var file = directory.resolve("training.synmodel");
        Artifacts.save(file, model);
        var restored = Artifacts.load(file).program();
        assertEquals(program, restored);
        assertEquals(Artifacts.programFingerprint(program), Artifacts.programFingerprint(restored));
    }

    @Test void declinesExponentialSharedConditionalTapesBeforeCreatingObservations() {
        var shared = dropoutArm();
        // Twelve distinct conditional nodes represent thousands of lexical paths.
        for (int i = 0; i < 12; i++) {
            var branch = StructuredOps.conditional(CHOOSE, shared, shared, List.of("branch" + i));
            shared = new Block(List.of(), List.of(branch), branch.outputs());
        }
        assertDeclinesTape(shared);
    }

    @Test void declinesDeepConditionalTapesEvenWhenTheDeepestPathSharesAShallowArm() {
        assertDeclinesTape(conditionalChain(dropoutArm(), 80, "linear"));
        var tail = conditionalChain(dropoutArm(), 40, "tail");
        var branch = StructuredOps.conditional(CHOOSE, conditionalChain(tail, 40, "head"), tail, List.of("joined"));
        // The reused tail is visited first at depth one. Its other occurrence
        // exceeds the depth limit without approaching the shared expansion cap.
        assertDeclinesTape(new Block(List.of(), List.of(branch), branch.outputs()));
    }

    private static Block conditionalChain(Block arm, int depth, String prefix) {
        for (int i = 0; i < depth; i++) {
            var plain = new Block(List.of(), List.of(), List.of(WEIGHT));
            var branch = StructuredOps.conditional(CHOOSE, arm, plain, List.of(prefix + i));
            arm = new Block(List.of(), List.of(branch), branch.outputs());
        }
        return arm;
    }

    private static Block dropoutArm() {
        var rng = new StateEntry("stream", StateRole.RNG, new TensorDescriptor(DataType.INT64, Shape.of(2)));
        var cursor = Tensor.input(rng.descriptor());
        var data = Tensor.input(FLOAT);
        var draw = RandomOps.dropoutWithMode(data, Tensor.scalar(ScalarValue.float32(.5f)),
                Tensor.scalar(ScalarValue.bool(true)), GraphRngState.fromTensor(cursor), Optional.empty());
        var capture = StateCapture.capture(CaptureRequest.forward(List.of(draw.output())).withInputs(List.of(data, cursor)),
                new StateSchema(List.of(rng)), Map.of(rng.name(), cursor), Map.of(rng.name(), draw.nextState().tensor()));
        var kernel = new Kernel(List.of(WEIGHT.name()), List.of(new Port("sample", FLOAT_TYPE)), capture,
                Map.of(), Map.of(rng.name(), rng.name()));
        return new Block(List.of(), List.of(kernel), kernel.outputs());
    }

    private static void assertDeclinesTape(Block body) {
        var iteration = new Port("iteration", new ValueType.Tensor(new TensorDescriptor(DataType.INT64, Shape.scalar())));
        var limit = new Port("limit", iteration.type());
        var active = new Port("active", CHOOSE.type());
        var loop = StructuredOps.loop(Optional.of(limit), Optional.empty(), List.of(),
                new Block(List.of(iteration, active), body.steps(), List.of(active, body.outputs().getFirst())),
                List.of("loop_values"));
        var stream = new Port("data", new ValueType.Tensor(FLOAT.withShape(Shape.of(2))));
        var scan = StructuredOps.scan(Optional.empty(), false, List.of(stream), List.of(0), List.of(false),
                List.of(0), List.of(false), new Block(List.of(WEIGHT), body.steps(), body.outputs()), List.of("scan_values"));
        java.util.function.Supplier<String> names = () -> fail("A declined tape must not allocate temporary names");
        assertSame(loop, StructuredAdjoints.recordLoopMasks(loop, names).forward());
        assertSame(scan, StructuredAdjoints.recordScanMasks(scan, names).forward());
        assertTrue(StructuredAdjoints.jacobianFromLoopMasks(new Block(List.of(WEIGHT, CHOOSE, limit), List.of(loop), loop.outputs()),
                List.of(0), List.of("dx"), names).isEmpty());
    }

    @Test void rejectsAnOwnerOutputAsALexicalCapture() {
        var invalid = new Block(List.of(), List.of(), List.of(RESULT));
        var root = new Block(List.of(CHOOSE), List.of(new If(CHOOSE.name(), invalid, invalid, List.of(RESULT))), List.of(RESULT));
        var program = ModelProgram.structured(new StructuredGraph(root, EMPTY));
        var failure = assertThrows(IllegalArgumentException.class,
                () -> new ModelArtifact(program, StateSnapshot.of(EMPTY, Map.of())));
        assertTrue(failure.getMessage().contains("not defined in scope: result"));
    }

    @Test void rejectsNonRngStateWritesInsideStructuredKernels() {
        var program = optionalProgram(List.of(), OptionalInt.of(0));
        var failure = assertThrows(IllegalArgumentException.class,
                () -> new ModelArtifact(program, StateSnapshot.of(GLOBAL, Map.of("weights/model", new byte[Float.BYTES]))));
        assertTrue(failure.getMessage().contains("may only update private"));
    }

    @Test void checksPrimitiveSemanticsInsideEveryRegion() {
        var id = new ValueId(0);
        var operation = new GraphOperation.Primitive(new Operation.Full(Shape.scalar(), ScalarValue.int64(3)));
        var graph = new Graph(List.of(new GraphValue(id, FLOAT)),
                List.of(new GraphNode(new NodeId(0), operation, List.of(), List.of(id))), List.of(), List.of(id));
        var captured = new StatefulGraph(new CapturedGraph(graph, List.of(id), List.of()), EMPTY, List.of(), 1);
        var invalid = new Block(List.of(), List.of(new Kernel(List.of(), List.of(WEIGHT), captured, Map.of(), Map.of())), List.of(WEIGHT));
        var valid = new Block(List.of(), List.of(), List.of(WEIGHT));
        var root = new Block(List.of(CHOOSE, WEIGHT), List.of(new If(CHOOSE.name(), valid, invalid, List.of(RESULT))), List.of(RESULT));
        var program = ModelProgram.structured(new StructuredGraph(root, EMPTY));
        var failure = assertThrows(IllegalArgumentException.class,
                () -> new ModelArtifact(program, StateSnapshot.of(EMPTY, Map.of())));
        assertTrue(failure.getMessage().contains("Primitive descriptors differ"));
    }

    @Test void wildcardsDoNotEraseTheLogicalElementType() {
        var unranked = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.unranked()));
        var vector = new ValueType.Tensor(FLOAT.withShape(Shape.of(2)));
        var carrier = new ValueType.Tensor(new TensorDescriptor(DataType.INT32, Shape.scalar()));
        var logical = new ValueType.Tensor(new TensorDescriptor(NarrowInteger.UINT16, Shape.scalar()));
        assertTrue(new ValueType.Sequence(unranked).accepts(new ValueType.Sequence(vector)));
        assertFalse(FLOAT_TYPE.accepts(vector));
        assertFalse(carrier.accepts(logical));
        assertFalse(OPTIONAL_FLOAT.accepts(FLOAT_TYPE));
    }

    private static ModelProgram optionalProgram(List<String> falseInputs, OptionalInt update) {
        var id = new ValueId(0);
        var graph = new Graph(List.of(new GraphValue(id, FLOAT)), List.of(), List.of(id), List.of(id));
        var local = new StateSchema(List.of(new StateEntry("local", StateRole.BUFFER, FLOAT)));
        var stateful = new StatefulGraph(new CapturedGraph(graph, List.of(id), List.of()), local,
                List.of(new StateBinding(0, update)), 1);
        var kernel = new Kernel(List.of(), List.of(WEIGHT), stateful, Map.of(), Map.of("local", "weights/model"));
        var present = new Block(List.of(), List.of(), List.of(WEIGHT));
        var otherPort = new Port("other", OPTIONAL_FLOAT);
        var other = new Block(List.of(), List.of(new Builtin(Kind.OPTIONAL, falseInputs, List.of(otherPort), 0, false)), List.of(otherPort));
        var conditional = new If(CHOOSE.name(), present, other, List.of(RESULT));
        return ModelProgram.structured(new StructuredGraph(new Block(List.of(CHOOSE), List.of(kernel, conditional), List.of(RESULT)), GLOBAL));
    }
}
