package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StatefulTraining;
import io.github.pho001.synaptik.artifact.StoredValue;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.ValuePhaseBuilder;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.StatefulTrainingSession;
import io.github.pho001.synaptik.execution.StringTensorValue;
import io.github.pho001.synaptik.execution.Value;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxNativeTrainingTest {

    @Test void failedLastInitializationKeepsTheEarlierDeviceAndHostWritesUnpublished() {
        var all = schema("w", "w_baseline");
        var text = new ValueType.Text(SCALAR);
        var baseline = new StoredValue.Text(text, List.of("baseline"));
        var spec = StatefulTraining.builder(all).reset("w", "w_baseline").stored("label", baseline);
        var first = spec.values();
        first.write("w", first.state("reset_weight", "w_baseline"));
        var label = new StructuredGraph.Port("changed_label", text);
        first.write("label", first.operation(new StructuredGraph.ValueConstant(label, List.of("changed"), List.of())).getFirst());
        var last = spec.values();
        var absent = new StructuredGraph.Port("absent", new ValueType.OptionalValue(NUMBER));
        last.operation(new StructuredGraph.Builtin(StructuredGraph.Kind.OPTIONAL, List.of(), List.of(absent), 0, false));
        var missing = new StructuredGraph.Port("missing", NUMBER);
        last.write("w", last.operation(new StructuredGraph.Builtin(StructuredGraph.Kind.OPTIONAL_GET_ELEMENT,
                List.of(absent.name()), List.of(missing), 0, false)).getFirst());
        var inference = spec.values();
        inference.publish(inference.state("value", "w")).publish(inference.state("label", "label"));
        var program = ModelProgram.structured(inference.build().graph()).withStatefulTraining(spec
                .algorithm("first", Optional.of(first.build()), Optional.empty())
                .algorithm("last", Optional.of(last.build()), Optional.empty()).build());
        var artifact = new ModelArtifact(program, snapshot(all, Map.of("w", 9f, "w_baseline", 2f)),
                Map.of("label", new StoredValue.Text(text, List.of("open"))));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).statefulTraining(artifact)) {
            assertThrows(IllegalArgumentException.class, session::initialize);
            var results = session.predictValues(List.of());
            assertEquals(List.of(9f), numbers(results));
            assertEquals(List.of("open"), ((StringTensorValue) results.get(1)).strings());
            assertEquals(artifact.storedValues(), session.artifact().storedValues());
        }
    }
    private static final Shape SCALAR = Shape.scalar();
    private static final TensorDescriptor F32 = new TensorDescriptor(DataType.FLOAT32, SCALAR);
    private static final ValueType.Tensor NUMBER = new ValueType.Tensor(F32);
    private static final Map<String, Float> CURRENT = Map.of("w", 9f, "v", 20f, "reset_only", 40f,
            "w_baseline", 2f, "v_baseline", 5f, "reset_only_baseline", 3f, "delta", 8f);
    @TempDir Path directory;

    @Test void exportsEitherRootKindWithMixedPhasesAndKeepsCurrentAndResetValuesSeparate() throws Exception {
        for (boolean structured : List.of(false, true)) {
            var path = directory.resolve("mixed-" + structured + ".synmodel");
            Artifacts.save(path, mixed(structured));
            Onnx.write(directory.resolve("mixed-" + structured + ".onnx"),
                    Artifacts.loadCurrent(path), Onnx.WeightStorage.EXTERNAL);
        }
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            for (boolean structured : List.of(false, true)) {
                var nativeArtifact = Artifacts.loadCurrent(directory.resolve("mixed-" + structured + ".synmodel"));
                var onnx = directory.resolve("mixed-" + structured + ".onnx");
                var wire = ModelProto.parseFrom(Files.readAllBytes(onnx));
                assertEquals(2, wire.getTrainingInfoCount());
                assertEquals(3, wire.getTrainingInfo(0).getInitializationBindingCount());
                assertEquals(List.of("delta"), wire.getTrainingInfo(0).getAlgorithm().getInputList().stream()
                        .map(port -> port.getName()).toList());
                for (var artifact : List.of(nativeArtifact, Onnx.read(onnx))) {
                    try (var session = execution.statefulTraining(artifact)) {
                        assertState(session, 9f, 20f, 40f);
                        session.initialize();
                        assertState(session, 3f, 5f, 3f);
                        assertEquals(List.of(3f, 4f, 30f), numbers(session.stepValues(0, List.of(host(4)), Map.of("delta", host(30)))));
                        assertEquals(List.of(10f), numbers(session.stepValues(1, List.of(host(1)))));
                        assertThrows(IllegalArgumentException.class, () -> session.stepValues(1, List.of()));
                        assertState(session, 4f, 10f, 3f);
                        assertEquals(List.of(4f, 6f, 8f), numbers(session.stepValues(0, List.of(host(6)))));
                        if (artifact == nativeArtifact) {
                            var checkpoint = directory.resolve("checkpoint-" + structured + ".synmodel");
                            Artifacts.save(checkpoint, session.artifact());
                            var resumed = directory.resolve("resumed-" + structured + ".onnx");
                            Onnx.write(resumed, Artifacts.loadCurrent(checkpoint));
                            try (var reopened = execution.statefulTraining(Onnx.read(resumed))) {
                                assertState(reopened, 6f, 10f, 3f);
                                reopened.initialize();
                                assertState(reopened, 3f, 5f, 3f);
                            }
                        }
                    }
                }
            }
        }
        for (boolean structured : List.of(false, true)) {
            String kind = structured ? "values" : "tensor";
            OnnxConformance.checkNativeExport(directory.resolve("mixed-" + structured + ".onnx"), "native-training-" + kind);
            OnnxConformance.checkNativeExport(directory.resolve("resumed-" + structured + ".onnx"), "native-resumed-" + kind);
        }
        // Same inference, phase signatures and number of algorithms; only the write destinations differ.
        var original = directory.resolve("resumed-false.onnx");
        var altered = directory.resolve("swapped-bindings.onnx");
        var wire = ModelProto.parseFrom(Files.readAllBytes(original)).toBuilder();
        var first = wire.getTrainingInfoBuilder(0).getUpdateBindingBuilder(0);
        var second = wire.getTrainingInfoBuilder(1).getUpdateBindingBuilder(0);
        String key = first.getKey();
        first.setKey(second.getKey());
        second.setKey(key);
        Files.write(altered, wire.build().toByteArray());
        OnnxConformance.checkPortableRoundTrip(original, altered);
        OnnxConformance.rejectNativeExport(altered, "native-resumed-tensor", "Floating output differs");
    }

    @Test void verifiesPortableTrainingTransitionsIndependently() throws Exception {
        var saved = directory.resolve("training-transitions.synmodel");
        Artifacts.save(saved, portableTransitions());
        var nativeArtifact = Artifacts.loadCurrent(saved);
        var exported = directory.resolve("training-transitions.onnx");
        Onnx.write(exported, nativeArtifact);
        OnnxConformance.checkNativeExport(exported, "native-training-transitions");

        var reimported = Onnx.read(exported);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            for (var artifact : List.of(nativeArtifact, reimported)) {
                try (var session = execution.statefulTraining(artifact)) {
                    verifyPortableTransitions(session);
                }
            }
        }

        // The root graph and phase signatures are unchanged; only the reset destinations differ.
        var wire = ModelProto.parseFrom(Files.readAllBytes(exported)).toBuilder();
        var init = wire.getTrainingInfoBuilder(0);
        var first = init.getInitializationBindingBuilder(0);
        var second = init.getInitializationBindingBuilder(1);
        String key = first.getKey();
        first.setKey(second.getKey());
        second.setKey(key);
        var altered = directory.resolve("swapped-reset-bindings.onnx");
        Files.write(altered, wire.build().toByteArray());
        OnnxConformance.checkPortableRoundTrip(exported, altered);
        OnnxConformance.rejectNativeExport(altered, "native-training-transitions", "initialize");
    }

    private static void verifyPortableTransitions(StatefulTrainingSession session) {
        assertEquals(List.of(9f, 20f, 30f), numbers(session.predict(List.of(host(0)))));
        assertEquals(List.of(11f, 29f), numbers(session.step(0, List.of(host(2)))));
        assertEquals(List.of(11f, 29f, 30f), numbers(session.predict(List.of(host(0)))));
        session.initialize();
        assertEquals(List.of(2f, 5f, 7f), numbers(session.predict(List.of(host(0)))));
        assertEquals(List.of(6f, 7f), numbers(session.step(0, List.of(host(4)))));
        assertEquals(List.of(6f, 7f, 7f), numbers(session.predict(List.of(host(0)))));
        assertEquals(List.of(5f, 13f), numbers(session.step(0, List.of(host(-1)))));
        assertEquals(List.of(5f, 13f, 7f), numbers(session.predict(List.of(host(0)))));
        assertEquals(List.of(), session.step(1, List.of(host(3))));
        assertEquals(List.of(5f, 13f, 8f), numbers(session.predict(List.of(host(0)))));
        session.initialize();
        assertEquals(List.of(2f, 5f, 7f), numbers(session.predict(List.of(host(0)))));
        assertEquals(List.of(), session.step(1, List.of(host(9))));
        assertEquals(List.of(2f, 5f, 11f), numbers(session.predict(List.of(host(0)))));
    }

    @Test void inferenceOutputHintRequiresTheSameComputationNotJustTheSameName() throws Exception {
        var good = identity(false, false);
        var path = directory.resolve("linked.onnx");
        Onnx.write(path, good);
        var info = ModelProto.parseFrom(Files.readAllBytes(path)).getTrainingInfo(0);
        assertEquals("y", info.getUpdateBinding(0).getValue());
        assertEquals(0, info.getAlgorithm().getOutputCount());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var execution = Execution.on(runtime);
            try (var session = execution.statefulTraining(Onnx.read(path))) {
                assertEquals(List.of(), session.step(0, List.of(host(4))));
                assertEquals(List.of(4f, 4f), numbers(session.predict(List.of(host(4)))));
            }
            var changed = identity(true, false);
            try (var session = execution.statefulTraining(changed)) {
                assertEquals(List.of(), session.step(0, List.of(host(4))));
                assertEquals(List.of(4f, 8f), numbers(session.predict(List.of(host(4)))));
            }
            reject(changed, "forged", "update slot w", "inference y");
            reject(identity(false, true), "collision", "input collides", "y");
        }
    }

    @Test void doesNotFreezeAReadOfAnEarlierInitializationWriteAtTheCheckpoint() throws Exception {
        var base = mixed(false);
        var w = leaf();
        var v = leaf();
        var second = StatefulTraining.capture(schema("w", "v"), Map.of(), Map.of("w", w, "v", v), Map.of(), Map.of("v", w));
        var spec = StatefulTraining.builder(base.state().schema())
                .reset("w", "w_baseline").reset("v", "v_baseline").reset("reset_only", "reset_only_baseline")
                .algorithm("first", Optional.of(initialW()), Optional.empty())
                .algorithm("second", Optional.of(second), Optional.empty()).build();
        var artifact = new ModelArtifact(base.program().withStatefulTraining(spec), base.state());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).statefulTraining(artifact)) {
            assertState(session, 9f, 20f, 40f);
            session.initialize();
            assertState(session, 3f, 3f, 3f);
        }
        reject(artifact, "sequential", "second initialization", "previously initialized slot w");
    }

    @Test void valueBuilderRejectsLookalikePublicationsAndSameByteComplexShapeChanges() {
        var lanes = new StateEntry("complex", StateRole.BUFFER, new TensorDescriptor(DataType.FLOAT32, Shape.of(4)));
        var builder = StatefulTraining.builder(new StateSchema(List.of(lanes))).values();
        var complex = new ValueType.Complex(ValueType.ComplexPrecision.COMPLEX64, Shape.of(2));
        var state = builder.state("current", "complex", complex);
        assertThrows(IllegalArgumentException.class, () -> builder.write("complex", new StructuredGraph.Port("current", complex)));
        var wrong = builder.input("different_shape", new ValueType.Complex(complex.precision(), Shape.of(1, 2)));
        assertThrows(IllegalArgumentException.class, () -> builder.write("complex", wrong));
        var phase = builder.publish(state).write("complex", state).build();
        assertEquals(Map.of("complex", 0), phase.updates());
    }

    private static ModelArtifact mixed(boolean structured) {
        var all = schema(CURRENT.keySet().toArray(String[]::new));
        var builder = StatefulTraining.builder(all).reset("w", "w_baseline").reset("v", "v_baseline")
                .reset("reset_only", "reset_only_baseline");
        var values = builder.values();
        var x = values.input("x", NUMBER);
        var previous = values.state("previous", "w");
        var delta = values.defaultInput("delta", "delta");
        var updated = identity(values, "next_w", x);
        values.publish(identity(values, "observed_w", previous)).publish(updated).publish(identity(values, "bonus_seen", delta));
        var updateW = values.write("w", updated).build();
        var w = leaf();
        var v = leaf();
        var tx = leaf();
        var next = w.add(v).add(tx);
        var updateV = StatefulTraining.capture(schema("w", "v"), Map.of("x", tx), Map.of("w", w, "v", v),
                Map.of("next_v", next), Map.of("v", next));
        var training = builder.algorithm("value_step", Optional.of(initialW()), Optional.of(updateW))
                .algorithm("tensor_step", Optional.empty(), Optional.of(updateV)).build();
        ModelProgram program;
        if (structured) {
            var inference = builder.values();
            var input = inference.input("x", NUMBER);
            for (String slot : List.of("w", "v", "reset_only")) inference.publish(inference.state("seen_" + slot, slot));
            var optional = new StructuredGraph.Port("unused_optional", new ValueType.OptionalValue(NUMBER));
            inference.publish(inference.operation(new StructuredGraph.Builtin(StructuredGraph.Kind.OPTIONAL,
                    List.of(input.name()), List.of(optional), 0, false)).getFirst());
            program = ModelProgram.structured(inference.build().graph());
        } else {
            var input = leaf();
            var weight = leaf();
            var trailing = leaf();
            var resetOnly = leaf();
            var inference = StateCapture.capture(CaptureRequest.forward(List.of(weight, trailing, resetOnly)).withInputs(
                    List.of(input, weight, trailing, resetOnly)), schema("w", "v", "reset_only"),
                    Map.of("w", weight, "v", trailing, "reset_only", resetOnly), Map.of());
            program = new ModelProgram(inference, Optional.empty(), Map.of())
                    .withPortNames(List.of("x"), List.of("seen_w", "seen_v", "seen_reset_only"));
        }
        return new ModelArtifact(program.withStatefulTraining(training), snapshot(all, CURRENT));
    }

    private static ModelArtifact portableTransitions() {
        var current = schema("w", "v");
        var all = schema("w", "v", "u", "w_baseline");
        var x = leaf();
        var w = leaf();
        var v = leaf();
        var u = leaf();
        var inference = StateCapture.capture(CaptureRequest.forward(List.of(w.add(x), v, u)).withInputs(List.of(x, w, v, u)),
                schema("w", "v", "u"), Map.of("w", w, "v", v, "u", u), Map.of());
        var root = new ModelProgram(inference, Optional.empty(), Map.of())
                .withPortNames(List.of("x"), List.of("prediction", "seen_v", "seen_u"));

        var resetW = leaf();
        var initialV = resetW.mul(ScalarValue.float32(2)).add(ScalarValue.float32(1));
        var initialize = StatefulTraining.capture(current, Map.of(), Map.of("w", resetW, "v", leaf()),
                Map.of(), Map.of("v", initialV));

        var tx = leaf();
        var tw = leaf();
        var tv = leaf();
        var nextW = tw.add(tx);
        var nextV = tv.add(tw);
        var publications = new LinkedHashMap<String, Tensor>();
        publications.put("next_w", nextW);
        publications.put("next_v", nextV);
        var accumulate = StatefulTraining.capture(current, Map.of("x", tx), Map.of("w", tw, "v", tv),
                publications, Map.of("w", nextW, "v", nextV));
        var assignState = schema("w", "u");
        var initializeU = StatefulTraining.capture(schema("u"), Map.of(), Map.of("u", leaf()), Map.of(),
                Map.of("u", Tensor.scalar(ScalarValue.float32(7f))));
        var assign = StatefulTraining.capture(assignState, Map.of("x", tx), Map.of("w", tw, "u", leaf()),
                Map.of(), Map.of("u", nextW));
        assign = new StatefulTraining.Step(assign.graph(), assign.inputs(), assign.outputs(), Map.of(0, "prediction"));

        var training = StatefulTraining.builder(all).reset("w", "w_baseline")
                .algorithm("accumulate", Optional.of(initialize), Optional.of(accumulate))
                .algorithm("assign_prediction", Optional.of(initializeU), Optional.of(assign)).build();
        return new ModelArtifact(root.withStatefulTraining(training),
                snapshot(all, Map.of("w", 9f, "v", 20f, "u", 30f, "w_baseline", 2f)));
    }

    private static StatefulTraining.Step initialW() {
        var w = leaf();
        return StatefulTraining.capture(schema("w"), Map.of(), Map.of("w", w), Map.of(),
                Map.of("w", Tensor.scalar(ScalarValue.float32(3f))));
    }

    private static ModelArtifact identity(boolean forged, boolean collision) {
        var all = schema("w", "w_baseline");
        var x = leaf();
        var w = leaf();
        var inference = StateCapture.capture(CaptureRequest.forward(List.of(x, w)).withInputs(List.of(x, w)),
                schema("w"), Map.of("w", w), Map.of());
        var root = new ModelProgram(inference, Optional.empty(), Map.of()).withPortNames(List.of("x"), List.of("y", "seen_w"));
        var tx = leaf();
        var inputs = new LinkedHashMap<String, Tensor>();
        inputs.put("x", tx);
        if (collision) inputs.put("y", leaf());
        var step = StatefulTraining.capture(schema("w"), inputs, Map.of("w", leaf()), Map.of(),
                Map.of("w", forged ? tx.mul(ScalarValue.float32(2f)) : tx));
        step = new StatefulTraining.Step(step.graph(), step.inputs(), step.outputs(), Map.of(0, "y"));
        var training = StatefulTraining.builder(all).reset("w", "w_baseline")
                .algorithm("linked", Optional.empty(), Optional.of(step)).build();
        return new ModelArtifact(root.withStatefulTraining(training), snapshot(all, Map.of("w", 9f, "w_baseline", 2f)));
    }

    private void reject(ModelArtifact artifact, String name, String... expected) {
        var path = directory.resolve(name + ".onnx");
        var error = assertThrows(IOException.class, () -> Onnx.write(path, artifact));
        for (String detail : expected) assertTrue(error.getMessage().contains(detail), error::getMessage);
        assertFalse(Files.exists(path));
    }

    private static StructuredGraph.Port identity(ValuePhaseBuilder phase, String name, StructuredGraph.Port input) {
        var port = new StructuredGraph.Port(name, input.type());
        return phase.operation(new StructuredGraph.Builtin(StructuredGraph.Kind.IDENTITY,
                List.of(input.name()), List.of(port), 0, false)).getFirst();
    }

    private static void assertState(StatefulTrainingSession session, float w, float v, float resetOnly) {
        assertEquals(List.of(w, v, resetOnly), numbers(session.predictValues(List.of(host(0)))).subList(0, 3));
    }

    private static List<Float> numbers(List<? extends Value> values) {
        return values.stream().filter(HostValue.class::isInstance).map(value -> ((HostValue) value).toFloatArray()[0]).toList();
    }

    private static StateSchema schema(String... names) {
        return new StateSchema(java.util.Arrays.stream(names).map(name -> new StateEntry(name, StateRole.BUFFER, F32)).toList());
    }

    private static StateSnapshot snapshot(StateSchema schema, Map<String, Float> numbers) {
        var data = new LinkedHashMap<String, java.lang.foreign.MemorySegment>();
        numbers.forEach((name, number) -> data.put(name, host(number).data()));
        return StateSnapshot.copyOf(schema, data);
    }

    private static HostValue host(float value) { return HostValue.floats(SCALAR, value); }
    private static Tensor leaf() { return Tensor.input(F32); }
}
