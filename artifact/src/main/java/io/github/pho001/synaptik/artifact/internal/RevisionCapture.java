package io.github.pho001.synaptik.artifact.internal;

import io.github.pho001.synaptik.artifact.EvaluationProgram;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelMetadata;
import io.github.pho001.synaptik.artifact.ModelPreparation.Evaluation;
import io.github.pho001.synaptik.artifact.ModelPreparation.Objective;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.operation.IndexInference;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.training.LossScaling;
import io.github.pho001.synaptik.training.Optimizer;
import io.github.pho001.synaptik.training.ParameterGroup;
import io.github.pho001.synaptik.training.TrainingRequest;
import io.github.pho001.synaptik.training.TrainingStep;
import io.github.pho001.synaptik.training.schedule.LearningRateSchedule;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.function.BiFunction;

/** Captures model phases through the ordinary state capture and optimizer APIs. */
public final class RevisionCapture {
    private RevisionCapture() {}

    private static StatefulGraph inferenceGraph(Model model, TraceContext trace) {
        List<Tensor> inputs = model.inputDescriptors().stream().map(Tensor::input).toList();
        return capture(model, inputs, model.forward(inputs, ForwardMode.INFERENCE).outputs(), trace);
    }

    private static StatefulGraph capture(Model model, List<Tensor> inputs, List<Tensor> results, TraceContext trace) {
        var orderedInputs = new ArrayList<Tensor>(inputs.size() + model.schema().entries().size());
        orderedInputs.addAll(inputs);
        model.schema().entries().forEach(entry -> orderedInputs.add(model.stateInputs().get(entry.name())));
        return StateCapture.capture(CaptureRequest.forward(results).withInputs(orderedInputs),
                model.schema(), model.stateInputs(), Map.of(), trace);
    }

    public static boolean matches(Model model, StatefulGraph saved) {
        if (!model.schema().equals(saved.schema())) return false;
        var actual = inferenceGraph(model, TraceContext.disabled());
        return actual.equals(saved) || actual.bindings().equals(saved.bindings())
                && actual.forwardOutputCount() == saved.forwardOutputCount()
                && actual.graph().forwardOutputs().equals(saved.graph().forwardOutputs())
                && actual.graph().gradients().equals(saved.graph().gradients())
                && sameStaticSelections(actual.graph().graph(), saved.graph().graph());
    }

    // A legacy LastTimeStep was saved with the absolute index. A demonstrably
    // equivalent negative index must not hide an otherwise reconstructible hierarchy.
    private static boolean sameStaticSelections(Graph first, Graph second) {
        if (first == second) return true;
        if (!first.values().equals(second.values()) || !first.inputs().equals(second.inputs())
                || !first.outputs().equals(second.outputs()) || first.nodes().size() != second.nodes().size()) return false;
        for (int i = 0; i < first.nodes().size(); i++) {
            var left = first.nodes().get(i);
            var right = second.nodes().get(i);
            if (left.equals(right)) continue;
            if (!left.inputs().equals(right.inputs()) || !left.outputs().equals(right.outputs())) return false;
            var prior = right.operation();
            switch (left.operation()) {
                case GraphOperation.Primitive p when p.operation() instanceof IndexOperation.Select a -> {
                    if (!(prior instanceof GraphOperation.Primitive q) || !(q.operation() instanceof IndexOperation.Select b)
                            || a.axis() != b.axis()) return false;
                    var shape = first.value(left.inputs().getFirst()).descriptor().shape();
                    if (!shape.isRanked()) return false;
                    int axis = shape.normalizeAxis(a.axis());
                    var extent = shape.dimension(axis);
                    if (!extent.isStatic() || IndexInference.normalizeSelectIndex(extent, axis, a.index())
                            != IndexInference.normalizeSelectIndex(extent, axis, b.index())) return false;
                }
                case GraphOperation.If a -> {
                    if (!(prior instanceof GraphOperation.If b) || !sameStaticSelections(a.whenTrue(), b.whenTrue())
                            || !sameStaticSelections(a.whenFalse(), b.whenFalse())) return false;
                }
                case GraphOperation.While a -> {
                    if (!(prior instanceof GraphOperation.While b) || a.carryCount() != b.carryCount()
                            || !sameStaticSelections(a.condition(), b.condition())
                            || !sameStaticSelections(a.body(), b.body())) return false;
                }
                case GraphOperation.Scan a -> {
                    if (!(prior instanceof GraphOperation.Scan b) || a.carryCount() != b.carryCount()
                            || a.sequenceCount() != b.sequenceCount() || a.invariantCount() != b.invariantCount()
                            || a.emissionCount() != b.emissionCount() || a.reverse() != b.reverse()
                            || a.lengthAware() != b.lengthAware() || a.rowCarryCount() != b.rowCarryCount()
                            || !a.sequenceRowAxes().equals(b.sequenceRowAxes()) || !a.activity().equals(b.activity())
                            || !sameStaticSelections(a.body(), b.body())) return false;
                }
                default -> { return false; }
            }
        }
        return true;
    }

    private static boolean sameStaticSelections(GraphRegion first, GraphRegion second) {
        return first.results().equals(second.results()) && first.residuals().equals(second.residuals())
                && sameStaticSelections(first.graph(), second.graph());
    }

    public static ModelProgram inferenceProgram(Model model, Map<Dimension, Long> dimensions, TraceContext trace) {
        return inferenceProgram(model, dimensions, Optional.empty(), trace);
    }

    public static ModelArtifact inference(Model model, StateSnapshot state, Map<Dimension, Long> dimensions,
                                          Optional<ModelMetadata> metadata) {
        return new ModelArtifact(inferenceProgram(model, dimensions, metadata, TraceContext.disabled()), state);
    }

    private static ModelProgram inferenceProgram(Model model, Map<Dimension, Long> dimensions,
                                                Optional<ModelMetadata> metadata, TraceContext trace) {
        var program = new ModelProgram(inferenceGraph(model, trace), Optional.empty(), dimensions,
                Optional.empty(), legacyStructure(model), Optional.empty(), metadata);
        return publish(model, program);
    }

    private static Optional<ModelStructure> legacyStructure(Model model) {
        if (model.source().isPresent()) return Optional.empty();
        var tree = model.structure();
        return isCustomPlaceholder(tree, model.schema()) ? Optional.empty() : Optional.of(tree);
    }

    // Model.define's default inspection row has no layer declarations to translate.
    // Keep explicitly described legacy trees on their existing compatibility path.
    static boolean isCustomPlaceholder(ModelStructure tree, StateSchema schema) {
        var layer = tree.layer();
        if (!layer.kind().equals("Custom") || !layer.name().equals("model")
                || !tree.children().isEmpty() || !tree.attributes().isEmpty() || !tree.stateUses().isEmpty()
                || tree.useId().isPresent() || tree.anchor().isPresent()) return false;
        // The default row lists every canonical state slot in schema order. An explicitly
        // selected or reordered list is itself inspection information, even without attributes.
        var names = layer.stateNames();
        var entries = schema.entries();
        if (names.size() != entries.size()) return false;
        for (int i = 0; i < entries.size(); i++)
            if (!names.get(i).equals(entries.get(i).name())) return false;
        return true;
    }

    // Only the capture paths above and below can issue initial receipts.
    private static ModelProgram publish(Model model, ModelProgram program) {
        var source = model.source();
        if (source.isEmpty()) return program;
        return new ModelProgram(program.tensorInference(), program.training(), program.dimensions(), program.evaluation(),
                Optional.empty(), program.portNames(), program.metadata(), program.inputDefaults(), program.annotations(),
                program.structuredInference(), program.statefulTraining(), source,
                Optional.of(ProgramCodec.phaseOrigins(program, source.orElseThrow())));
    }

    public static ModelArtifact training(Model model, ModelArtifact artifact, int output, TensorDescriptor target,
                                         BiFunction<Tensor, Tensor, Tensor> losses, Optimizer optimizer) {
        Objects.requireNonNull(losses, "losses");
        var program = artifact.program();
        var objective = new Supervised(output, target, (prediction, desired) -> {
            Tensor observations = Autocast.disabled().call(() -> losses.apply(prediction, desired));
            return new Publications(observations.mean(), Map.of("loss", MetricValue.mean(observations)));
        });
        var evaluation = new Evaluation(output, target,
                Map.of("loss", (prediction, desired) -> MetricValue.mean(losses.apply(prediction, desired))));
        var phases = phases(model, objective, Optional.of(evaluation), optimizer, model.trainableParameters(),
                List.of(), Optional.empty(), Optional.empty(), false, TraceContext.disabled(),
                model.source().isPresent() ? null : program.inference());
        var step = phases.training();
        boolean sameInference = phases.inference().equals(program.inference());
        var selected = new ModelProgram(phases.inference(), Optional.of(step), program.dimensions(),
                phases.evaluation(), legacyStructure(model), program.portNames(), program.metadata(),
                sameInference ? program.inputDefaults() : List.of(), sameInference ? program.annotations() : Optional.empty());
        return new ModelArtifact(publish(model, selected),
                step.initialState(artifact.state().project(step.initialModelSchema())), artifact.storedValues());
    }

    private record Phases(StatefulGraph inference, TrainingStep training, Optional<EvaluationProgram> evaluation) {}

    public static ModelProgram trainingProgram(Model model, Objective training, Optional<Evaluation> evaluation,
                                               Optimizer optimizer, List<String> parameters, List<ParameterGroup> groups,
                                               Optional<LossScaling> scaling, Optional<LearningRateSchedule> schedule,
                                               boolean accumulation, Map<Dimension, Long> dimensions, TraceContext trace) {
        var objective = new Supervised(training.output(), training.target(), (prediction, desired) -> {
            Tensor loss = Autocast.disabled().call(() -> training.loss().apply(prediction, desired));
            return new Publications(loss, metrics(training.metrics(), prediction, desired));
        });
        var phases = phases(model, objective, evaluation, optimizer, parameters, groups, scaling, schedule, accumulation,
                trace, null);
        return publish(model, new ModelProgram(phases.inference(), Optional.of(phases.training()), dimensions,
                phases.evaluation(), legacyStructure(model)));
    }

    private static Phases phases(Model model, Supervised training, Optional<Evaluation> evaluation,
                                 Optimizer optimizer, List<String> parameters, List<ParameterGroup> groups,
                                 Optional<LossScaling> scaling, Optional<LearningRateSchedule> schedule,
                                 boolean accumulation, TraceContext trace, StatefulGraph frozenInference) {
        Objects.requireNonNull(optimizer, "optimizer");
        Objects.requireNonNull(scaling, "scaling");
        Objects.requireNonNull(schedule, "schedule");
        Objects.requireNonNull(trace, "trace");
        requireOutput(model, training.output(), "loss");
        evaluation.ifPresent(spec -> requireOutput(model, spec.output(), "evaluation"));
        if (parameters.isEmpty()) throw new IllegalArgumentException("Select at least one trainable parameter");

        List<Tensor> data = model.inputDescriptors().stream().map(Tensor::input).toList();
        var forward = model.forward(data, ForwardMode.TRAINING);
        Tensor target = Tensor.input(training.target());
        var publications = training.capture().apply(forward.outputs().get(training.output()), target);
        var request = new TrainingRequest(publications.loss(), withTarget(data, target), model.schema(),
                model.stateInputs(), parameters, forward.updates(), scaling, publications.metrics(), schedule,
                groups, accumulation);
        var step = TrainingStep.capture(request, optimizer, trace);

        var predictions = model.forward(data, ForwardMode.INFERENCE).outputs();
        var inference = frozenInference == null ? capture(model, data, predictions, trace) : frozenInference;
        var readOnly = evaluation.map(spec -> evaluation(model, spec, data, predictions, trace));
        return new Phases(inference, step, readOnly);
    }

    private static EvaluationProgram evaluation(Model model, Evaluation spec, List<Tensor> data,
                                                List<Tensor> predictions, TraceContext trace) {
        Tensor target = Tensor.input(spec.target());
        var metrics = metrics(spec.metrics(), predictions.get(spec.output()), target);
        var results = new ArrayList<Tensor>(2 * metrics.size());
        for (var metric : metrics.values()) {
            results.add(metric.total());
            results.add(metric.count());
        }
        return new EvaluationProgram(capture(model, withTarget(data, target), results, trace),
                List.copyOf(metrics.keySet()));
    }

    private static Map<String, MetricValue> metrics(Map<String, BiFunction<Tensor, Tensor, MetricValue>> callbacks,
                                                    Tensor prediction, Tensor target) {
        if (callbacks.isEmpty()) return Map.of();
        return Autocast.disabled().call(() -> {
            var publications = new LinkedHashMap<String, MetricValue>();
            for (var metric : callbacks.entrySet()) {
                publications.put(metric.getKey(), Objects.requireNonNull(metric.getValue().apply(prediction, target),
                        "metric callback result: " + metric.getKey()));
            }
            return publications;
        });
    }

    private static void requireOutput(Model model, int output, String phase) {
        if (output < 0 || output >= model.outputDescriptors().size()) {
            throw new IllegalArgumentException("Invalid " + phase + " output port");
        }
    }

    private static List<Tensor> withTarget(List<Tensor> data, Tensor target) {
        var inputs = new ArrayList<Tensor>(data.size() + 1);
        inputs.addAll(data);
        inputs.add(target);
        return inputs;
    }

    private record Supervised(int output, TensorDescriptor target,
                              BiFunction<Tensor, Tensor, Publications> capture) {}

    private record Publications(Tensor loss, Map<String, MetricValue> metrics) {}
}
