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
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.Adam;
import io.github.pho001.synaptik.training.Sgd;
import io.github.pho001.synaptik.training.TrainingRequest;
import io.github.pho001.synaptik.training.TrainingStep;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.*;

class StoredOptimizerStateTest {
    @TempDir Path directory;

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
            for (var step : List.of(TrainingStep.sgd(request, new Sgd(.125)), TrainingStep.adam(request, new Adam(.125, 0, 0, 1, 0)))) {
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
