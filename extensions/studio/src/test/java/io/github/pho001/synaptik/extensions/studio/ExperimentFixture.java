package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.*;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.*;
import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import io.github.pho001.synaptik.graph.capture.*;
import io.github.pho001.synaptik.state.*;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.*;
import io.github.pho001.synaptik.training.schedule.LearningRateSchedule;
import java.nio.file.*;
import java.util.*;

/** Real native artifacts and data created without a native runtime. */
final class ExperimentFixture {
    static ModelArtifact model() {
        var x = Tensor.input(DataType.FLOAT64, Shape.of(1, 1));
        var target = Tensor.input(DataType.FLOAT64, Shape.of(1, 1));
        var p = Tensor.input(DataType.FLOAT64, Shape.scalar());
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, p.descriptor())));
        var output = x.mul(p); var difference = output.sub(target);
        var request = new TrainingRequest(difference.mul(difference).sum(), List.of(x, target), schema, Map.of("weight", p), List.of("weight"))
                .withLearningRate(LearningRateSchedule.constant()).withGradientAccumulation();
        var step = TrainingStep.capture(request, new AdamW(.01, .9, .999, 1e-8, 0));
        var training = new TrainingProgram(step.graph(), schema, step.optimizer(), step.parameters(), step.lossScaling(), step.metrics(),
                step.learningRate(), step.parameterGroups(), step.accumulationClear());
        var inference = StateCapture.capture(CaptureRequest.forward(List.of(output)).withInputs(List.of(x, p)), schema, Map.of("weight", p), Map.of());
        var evaluation = StateCapture.capture(CaptureRequest.forward(List.of(difference.mul(difference).sum(),
                Tensor.scalar(io.github.pho001.synaptik.tensor.dtype.ScalarValue.int64(1)))).withInputs(List.of(x, target, p)), schema, Map.of("weight", p), Map.of());
        return new ModelArtifact(new ModelProgram(inference, Optional.of(training), Map.of(), Optional.of(new EvaluationProgram(evaluation, List.of("loss")))),
                step.initialState(StateSnapshot.of(schema, Map.of("weight", HostValue.doubles(Shape.scalar(), 2).toByteArray()))));
    }
    static Path batches(Path file, double x) throws Exception {
        BatchFiles.save(file, List.of(new TrainingBatch(List.of(HostValue.doubles(Shape.of(1, 1), x), HostValue.doubles(Shape.of(1, 1), 0)), 1),
                new TrainingBatch(List.of(HostValue.doubles(Shape.of(1, 1), x + 1), HostValue.doubles(Shape.of(1, 1), 0)), 1)));
        return file;
    }
    static Path checkpoint(Path directory) throws Exception {
        Path model = directory.resolve("source.synmodel"), data = batches(directory.resolve("source.synbatches"), 3);
        Artifacts.save(model, model());
        var options = CliOptions.parse("train", "--model", model.toString(), "--data", data.toString(), "--seed", "42",
                "--shuffle", "--epochs", "2", "--runtime", "xla", "--backend", "cpu");
        Path file = directory.resolve("source.synrun");
        try (var prepared = RunPreparation.open(options)) {
            var saved = new RunCheckpoint(prepared.model(), prepared.runOptions(), prepared.source().snapshot(), new RunProgress(0, 0, 0, OptionalDouble.empty(), 0, 0));
            RunCheckpoints.save(file, saved.withConfiguration(prepared.configuration()));
        }
        return file;
    }
}
