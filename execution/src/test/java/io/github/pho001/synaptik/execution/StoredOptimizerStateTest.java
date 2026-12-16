package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.TrainingProgram;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.Float16Bits;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.Adam;
import io.github.pho001.synaptik.training.Sgd;
import io.github.pho001.synaptik.training.TrainingRequest;
import io.github.pho001.synaptik.training.TrainingStep;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.*;

class StoredOptimizerStateTest {
    @TempDir Path directory;

    @ParameterizedTest
    @CsvSource({
            "xla,  0x1p-25,                 0",
            "xla,  0x1.0000000000001p-25,   0x1400",
            "iree, 0x1p-25,                 0",
            "iree, 0x1p-14,                 0x3C00"
    })
    void resumesHalfPrecisionMomentumFromExactlyTheStoredSlot(String backend, double momentum, int expectedWeight)
            throws IOException {
        var w = Tensor.input(DataType.FLOAT16, Shape.scalar());
        var x = Tensor.input(w.descriptor());
        var model = new StateSchema(List.of(new StateEntry("w", StateRole.PARAMETER, w.descriptor())));
        var named = Map.of("w", w);
        var loss = w.cast(DataType.FLOAT32).mul(x.cast(DataType.FLOAT32));
        var request = new TrainingRequest(loss, List.of(x), model, named, List.of("w"));
        var initial = StateSnapshot.copyOf(model, Map.of("w", half(w, 0).data()));
        var inference = StateCapture.capture(CaptureRequest.forward(List.of(w)).withInputs(List.of(w)), model, named, Map.of());
        String slot = "optimizer/sgd/momentum/w";
        boolean history = expectedWeight != 0;
        var step = TrainingStep.capture(request, new Sgd(1, momentum, 0));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            try (var live = execution.training(step).initialState(initial).inference(inference).compile()) {
                // Both weights end at zero, but the live momentum retains -16384 if it exists.
                live.run(List.of(half(x, 16384)));
                assertEquals(0xF400, halfBits(live.snapshot(), "w"));
                live.run(List.of(half(x, -16384)));
                var before = live.snapshot();
                assertEquals(0, halfBits(before, "w"));
                if (history) assertEquals(0xF400, halfBits(before, slot));
                else assertThrows(IllegalArgumentException.class, () -> before.data(slot));

                var file = directory.resolve("rounded-momentum.synmodel");
                live.save(file);
                var saved = Artifacts.load(file).state();
                if (history) assertEquals(0xF400, halfBits(saved, slot));
                else assertThrows(IllegalArgumentException.class, () -> saved.data(slot));
                try (var reopened = execution.load(file).compileTraining()) {
                    var next = List.of(half(x, history ? 0 : 2));
                    live.run(next);
                    reopened.run(next);
                    var after = reopened.snapshot();
                    int nextWeight = history ? expectedWeight : 0xC000;
                    assertEquals(nextWeight, halfBits(live.snapshot(), "w"));
                    assertEquals(nextWeight, halfBits(after, "w"));
                    if (history) assertEquals(0x8000 | expectedWeight, halfBits(after, slot));
                }
            }
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void aFloat64CoefficientDoesNotLoseBitsBeyondFloat32(String backend) {
        var w = Tensor.input(DataType.FLOAT64, Shape.scalar());
        var model = new StateSchema(List.of(new StateEntry("w", StateRole.PARAMETER, w.descriptor())));
        var request = new TrainingRequest(w, List.of(), model, Map.of("w", w), List.of("w"));
        var step = TrainingStep.capture(request, new Sgd(1 + 0x1p-40));
        var initial = StateSnapshot.copyOf(model, Map.of("w", HostValue.doubles(Shape.scalar(), 2).data()));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var session = Execution.on(runtime).training(step).initialState(initial).compile()) {
            assertArrayEquals(new double[]{2}, session.run(List.of()).toDoubleArray());
            assertEquals(1 - 0x1p-40, session.snapshot().data("w").get(ValueLayout.JAVA_DOUBLE_UNALIGNED, 0));
        }
    }

    private static HostValue half(Tensor tensor, double value) {
        return HostValue.copyOf(tensor.descriptor(), MemorySegment.ofArray(new short[]{Float16Bits.fromDouble(value)}));
    }

    private static int halfBits(StateSnapshot snapshot, String name) {
        return Short.toUnsignedInt(snapshot.data(name).get(ValueLayout.JAVA_SHORT_UNALIGNED, 0));
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void standaloneOptimizersRoundTripWithTheirActualEquationsAndKeepCalibration(String backend) throws IOException {
        var scalar = Shape.scalar();
        var w = Tensor.input(DataType.FLOAT32, scalar);
        var calibration = Tensor.input(w.descriptor());
        var weight = new StateEntry("w", StateRole.PARAMETER, w.descriptor());
        var completeModel = new StateSchema(List.of(weight, new StateEntry("calibration", StateRole.BUFFER, w.descriptor())));
        var named = Map.of("w", w, "calibration", calibration);
        var initial = StateSnapshot.copyOf(completeModel, Map.of("w", HostValue.floats(scalar, 2).data(),
                "calibration", HostValue.floats(scalar, 3).data()));
        var inference = StateCapture.capture(CaptureRequest.forward(List.of(w.add(calibration)))
                .withInputs(List.of(w, calibration)), completeModel, named, Map.of());
        var request = new TrainingRequest(w, List.of(), completeModel, named, List.of("w"));
        // Metadata need not list the inference-only buffer as model state for this optimizer.
        var optimizerModel = new StateSchema(List.of(weight));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var step : List.of(TrainingStep.capture(request, new Sgd(.125)), TrainingStep.capture(request, new Adam(.125, 0, 0, 1, 0)))) {
                var metadata = new TrainingProgram(step.graph(), optimizerModel, step.optimizer(), step.parameters(), Optional.empty());
                var model = new ModelArtifact(new ModelProgram(inference, Optional.of(metadata), Map.of()), step.initialState(initial));
                boolean sgd = step.optimizer() instanceof Sgd;
                var file = directory.resolve(sgd ? "unscaled-sgd.synmodel" : "unscaled-adam.synmodel");
                Artifacts.save(file, model);
                try (var session = Execution.on(runtime).load(file).compileTraining()) {
                    assertArrayEquals(new float[]{2}, session.run(List.of()).toFloatArray());
                    var next = sgd ? 1.875f : 1.9375f;
                    assertArrayEquals(new float[]{next}, session.readState("w", 0, 1).values().toFloatArray());
                    assertArrayEquals(new float[]{3}, session.readState("calibration", 0, 1).values().toFloatArray());
                    try (var result = session.infer(List.of())) {
                        assertArrayEquals(HostValue.floats(scalar, next + 3).toByteArray(), result.outputs().getFirst().toHost());
                    }
                }
            }
        }
    }
}
