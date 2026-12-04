package io.github.pho001.synaptik.artifact.internal;

import io.github.pho001.synaptik.artifact.EvaluationProgram;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelMetadata;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.TrainingProgram;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.training.Adam;
import io.github.pho001.synaptik.training.AdamW;
import io.github.pho001.synaptik.training.Optimizer;
import io.github.pho001.synaptik.training.Sgd;
import io.github.pho001.synaptik.training.TrainingRequest;
import io.github.pho001.synaptik.training.TrainingStep;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.function.BiFunction;

/** Captures revisions through the ordinary state capture and optimizer APIs. */
public final class RevisionCapture {
    private RevisionCapture() {}

    private static StatefulGraph inferenceGraph(Model model) {
        List<Tensor> inputs = model.inputDescriptors().stream().map(Tensor::input).toList();
        return capture(model, inputs, model.forward(inputs, ForwardMode.INFERENCE).outputs());
    }

    private static StatefulGraph capture(Model model, List<Tensor> inputs, List<Tensor> results) {
        var orderedInputs = new ArrayList<>(inputs);
        model.schema().entries().forEach(entry -> orderedInputs.add(model.stateInputs().get(entry.name())));
        return StateCapture.capture(CaptureRequest.forward(results).withInputs(orderedInputs),
                model.schema(), model.stateInputs(), Map.of());
    }

    public static boolean matches(Model model, StatefulGraph saved) {
        return model.schema().equals(saved.schema()) && inferenceGraph(model).equals(saved);
    }

    public static ModelArtifact inference(Model model, StateSnapshot state, Map<Dimension, Long> dimensions,
                                          Optional<ModelMetadata> metadata) {
        return new ModelArtifact(new ModelProgram(inferenceGraph(model), Optional.empty(), dimensions,
                Optional.empty(), Optional.of(model.structure()), Optional.empty(), metadata), state);
    }

    public static ModelArtifact training(Model model, ModelArtifact artifact, int output, TensorDescriptor target,
                                         BiFunction<Tensor, Tensor, Tensor> losses, Optimizer optimizer) {
        Objects.requireNonNull(losses, "losses");
        Objects.requireNonNull(optimizer, "optimizer");
        if (output < 0 || output >= model.outputDescriptors().size()) throw new IllegalArgumentException("Invalid loss output port");
        if (model.trainableParameters().isEmpty()) throw new IllegalArgumentException("Select at least one trainable parameter");
        List<Tensor> data = model.inputDescriptors().stream().map(Tensor::input).toList();
        Tensor desired = Tensor.input(target);
        var inputs = new ArrayList<>(data);
        inputs.add(desired);
        var forward = model.forward(data, ForwardMode.TRAINING);
        Tensor observations = Autocast.disabled().call(() -> losses.apply(forward.outputs().get(output), desired));
        var request = new TrainingRequest(observations.mean(), inputs, model.schema(), model.stateInputs(),
                model.trainableParameters(), forward.updates(), Optional.empty())
                .withMetrics(Map.of("loss", MetricValue.mean(observations)));
        TrainingStep step = switch (optimizer) {
            case Sgd sgd -> TrainingStep.sgd(request, sgd);
            case Adam adam -> TrainingStep.adam(request, adam);
            case AdamW adamW -> TrainingStep.adamW(request, adamW);
        };
        var training = new TrainingProgram(step.graph(), step.modelSchema(), step.optimizer(), step.parameters(),
                step.lossScaling(), step.metrics(), step.learningRate(), step.parameterGroups(), step.accumulationClear());
        Tensor prediction = model.forward(data, ForwardMode.INFERENCE).outputs().get(output);
        var evaluationMetric = MetricValue.mean(Autocast.disabled().call(() -> losses.apply(prediction, desired)));
        var evaluation = new EvaluationProgram(capture(model, inputs, List.of(evaluationMetric.total(), evaluationMetric.count())),
                List.of("loss"));
        var program = artifact.program();
        return new ModelArtifact(new ModelProgram(program.inference(), Optional.of(training), program.dimensions(),
                Optional.of(evaluation), program.structure(), program.portNames(), program.metadata(),
                program.inputDefaults(), program.annotations()),
                step.initialState(artifact.state()));
    }
}
