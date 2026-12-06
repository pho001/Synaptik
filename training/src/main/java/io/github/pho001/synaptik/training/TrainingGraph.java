package io.github.pho001.synaptik.training;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.If;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.autograd.VjpContext;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.training.schedule.LearningRateSchedule;
import io.github.pho001.synaptik.training.schedule.LearningRateState;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.List;

/** Short-lived named state bindings shared by optimizer graph builders. */
final class TrainingGraph {
    private final TrainingRequest request;
    private final Optimizer optimizer;
    private final String root;
    private final ArrayList<StateEntry> entries;
    private final HashMap<String, Tensor> inputs;
    private final HashMap<String, Tensor> updates;
    private final Tensor first;
    private final Tensor nextStep;
    private final HashMap<String, Tensor> gradients = new HashMap<>();
    private final VjpContext primals = new VjpContext();
    private final Tensor scale;
    private final Tensor finiteSteps;
    private final Tensor allFinite;
    private final Tensor learningRate;
    private final Tensor baseRate;
    private final Tensor factor;
    private final Tensor mode;
    private final Tensor accumulate;
    private final Tensor reset;
    private final Tensor pending;
    private final Tensor accepted;
    private SgdGraph sgd;
    private AdamWGraph adam;

    TrainingGraph(TrainingRequest request, Optimizer optimizer) {
        this.request = request;
        this.optimizer = optimizer;
        String stepName = LearningRateState.stepState(optimizer);
        this.root = stepName.substring(0, stepName.length() - "/step".length());
        entries = new ArrayList<>(request.schema().entries());
        inputs = new HashMap<>(request.stateInputs());
        updates = new HashMap<>(request.updates());
        Tensor step = slot("step", new TensorDescriptor(DataType.INT64, Shape.scalar()));
        first = step.equalTo(Tensor.scalar(ScalarValue.int64(0)));
        nextStep = step.add(Tensor.scalar(ScalarValue.int64(1)));
        publish("step", nextStep);
        if (request.learningRate().isPresent()) {
            var descriptor = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());
            baseRate = namedSlot(LearningRateState.BASE_STATE, descriptor);
            factor = namedSlot(LearningRateState.FACTOR_STATE, descriptor);
            learningRate = baseRate.mul(factor);
            updates.put(LearningRateState.FACTOR_STATE,
                    nextFactor(request.learningRate().orElseThrow(), nextStep));
        } else {
            learningRate = null;
            baseRate = null;
            factor = null;
        }
        scale = request.lossScaling().isPresent()
                ? namedSlot(TrainingRequest.LOSS_SCALE_STATE, new TensorDescriptor(DataType.FLOAT32, Shape.scalar()))
                : null;
        finiteSteps = scale == null ? null
                : namedSlot(TrainingRequest.FINITE_STEPS_STATE, new TensorDescriptor(DataType.INT64, Shape.scalar()));
        if (request.gradientAccumulation()) {
            mode = Tensor.input(DataType.INT32, Shape.scalar());
            accumulate = mode.equalTo(Tensor.scalar(ScalarValue.int32(GradientMode.ACCUMULATE.runtimeId())));
            reset = mode.equalTo(Tensor.scalar(ScalarValue.int32(GradientMode.RESET_AND_STEP.runtimeId())));
            pending = namedSlot(AccumulationState.PENDING_STATE, new TensorDescriptor(DataType.INT64, Shape.scalar()));
        } else {
            mode = null;
            accumulate = null;
            reset = null;
            pending = null;
        }
        Tensor loss = request.loss();
        Tensor scale64 = null;
        if (scale != null) {
            DataType lossType = loss.descriptor().dataType();
            if (lossType == DataType.FLOAT64) scale64 = scale.cast(DataType.FLOAT64);
            else if (lossType != DataType.FLOAT32) loss = loss.cast(DataType.FLOAT32);
            loss = loss.mul(scale64 == null ? scale : scale64);
        }
        var derivatives = loss.backward();
        primals.include(derivatives);
        Tensor finite = null;
        for (String name : parameters()) {
            Tensor logical = request.stateInputs().get(name);
            Tensor scaled = derivatives.get(logical);
            DataType type = workingType(logical.descriptor().dataType());
            Tensor gradient = scaled;
            if (scale != null) {
                DataType unscaleType = type == DataType.FLOAT64 ? DataType.FLOAT64 : DataType.FLOAT32;
                if (gradient.descriptor().dataType() != unscaleType) gradient = gradient.cast(unscaleType);
                Tensor divisor = scale;
                if (unscaleType == DataType.FLOAT64) {
                    if (scale64 == null) scale64 = scale.cast(unscaleType);
                    divisor = scale64;
                }
                gradient = gradient.div(divisor);
                if (type != unscaleType) gradient = gradient.cast(type);
                Tensor selectedFinite = scaled.isFinite().all().logicalAnd(gradient.isFinite().all());
                finite = finite == null ? selectedFinite : finite.logicalAnd(selectedFinite);
            } else if (gradient.descriptor().dataType() != type) gradient = gradient.cast(type);
            if (mode != null) {
                Tensor old = namedSlot(AccumulationState.gradientState(name),
                        new TensorDescriptor(type, logical.descriptor().shape()));
                gradient = Tensor.where(reset, gradient, old.add(gradient));
                if (scale != null) finite = finite.logicalAnd(gradient.isFinite().all());
                updates.put(AccumulationState.gradientState(name),
                        Tensor.where(accumulate, gradient, zero(gradient.descriptor())));
            }
            gradients.put(name, gradient);
        }
        allFinite = finite;
        Tensor applying = mode == null ? null : accumulate.logicalNot();
        accepted = scale == null ? applying : applying == null ? allFinite : allFinite.logicalAnd(applying);
        if (pending != null) {
            Tensor count = selectCounter(accumulate, pending.add(Tensor.scalar(ScalarValue.int64(1))),
                    Tensor.scalar(ScalarValue.int64(0)));
            updates.put(AccumulationState.PENDING_STATE, count);
        }
    }

    List<String> parameters() {
        return request.parameters();
    }

    void append(Optimizer assigned, String root, List<String> parameters) {
        if (parameters.isEmpty()) return;
        switch (assigned) {
            case Sgd config -> {
                if (sgd == null) sgd = new SgdGraph(this);
                sgd.append(config, root, parameters);
            }
            case AdamW config -> {
                if (adam == null) adam = new AdamWGraph(this);
                adam.append(config, root, parameters);
            }
            case Adam config -> {
                if (adam == null) adam = new AdamWGraph(this);
                adam.append(config, root, parameters);
            }
        }
    }

    Tensor first() {
        return first;
    }

    Tensor nextStep() {
        return nextStep;
    }

    Tensor learningRate(Optimizer assigned, Tensor fixed) {
        if (learningRate == null) return fixed;
        Tensor effective = assigned.learningRate() == optimizer.learningRate() ? learningRate
                : baseRate.div(scalar(optimizer.learningRate())).mul(scalar(assigned.learningRate())).mul(factor);
        return effective.cast(fixed.descriptor().dataType());
    }

    /** u is the candidate accepted count; the following update is u+1, computed only in F64. */
    private static Tensor nextFactor(LearningRateSchedule policy, Tensor u) {
        Tensor one = scalar(1);
        if (policy instanceof LearningRateSchedule.Constant) return one;
        var cosine = (LearningRateSchedule.WarmupCosine) policy;
        long warmup = cosine.warmupSteps(), total = cosine.totalSteps();
        Tensor count = u.cast(DataType.FLOAT64);
        Tensor next = count.add(one);
        Tensor phase = warmup == 0 ? count.div(scalar(total - 1))
                : next.sub(scalar(warmup)).div(scalar(total - warmup));
        phase = phase.maximum(scalar(0)).minimum(one);
        Tensor floor = scalar(cosine.minRatio());
        Tensor factor = floor.add(scalar(1 - cosine.minRatio()).mul(
                one.add(phase.mul(scalar(Math.PI)).cos())).div(scalar(2)));
        factor = factor.maximum(floor).minimum(one);
        if (warmup > 0) {
            factor = Tensor.where(u.lessThan(Tensor.scalar(ScalarValue.int64(warmup))),
                    next.div(scalar(warmup)), factor);
        }
        return Tensor.where(u.greaterOrEqual(Tensor.scalar(ScalarValue.int64(total - 1))), floor, factor);
    }

    private static Tensor scalar(double value) { return Tensor.scalar(ScalarValue.float64(value)); }

    WorkingParameter parameter(String name, String assignedRoot) {
        Tensor logical = request.stateInputs().get(name);
        DataType logicalType = logical.descriptor().dataType();
        DataType workingType = workingType(logicalType);
        var descriptor = new TensorDescriptor(workingType, logical.descriptor().shape());
        boolean low = logicalType != workingType;
        Tensor value = low ? Tensor.where(first, logical.cast(workingType), slot(assignedRoot, "master/" + name, descriptor))
                : logical;
        return new WorkingParameter(logicalType, descriptor, value, gradients.get(name));
    }

    Tensor slot(String suffix, TensorDescriptor descriptor) {
        return namedSlot(root + "/" + suffix, descriptor);
    }

    Tensor slot(String assignedRoot, String suffix, TensorDescriptor descriptor) {
        return namedSlot(assignedRoot + "/" + suffix, descriptor);
    }

    private Tensor namedSlot(String name, TensorDescriptor descriptor) {
        Tensor input = Tensor.input(descriptor);
        entries.add(new StateEntry(name, StateRole.BUFFER, descriptor));
        inputs.put(name, input);
        return input;
    }

    void publish(String suffix, Tensor value) {
        updates.put(root + "/" + suffix, value);
    }

    void publish(String assignedRoot, String suffix, Tensor value) {
        updates.put(assignedRoot + "/" + suffix, value);
    }

    void publishParameter(String assignedRoot, String name, WorkingParameter parameter, Tensor nextWorking) {
        boolean low = parameter.logicalType() != parameter.descriptor().dataType();
        if (low) publish(assignedRoot, "master/" + name, nextWorking);
        updates.put(name, low ? nextWorking.cast(parameter.logicalType()) : nextWorking);
    }

    StatefulGraph capture() {
        if (accepted != null) {
            for (String name : parameters()) guardUpdate(name, accepted);
            for (var entry : entries.subList(request.schema().entries().size(), entries.size())) {
                if (entry.name().startsWith("optimizer/") && updates.containsKey(entry.name())) {
                    guardUpdate(entry.name(), accepted);
                }
            }
            if (learningRate != null) guardUpdate(LearningRateState.FACTOR_STATE, accepted);
        }
        if (scale != null) {
            if (pending != null) {
                guardUpdate(AccumulationState.PENDING_STATE, allFinite);
                for (String name : parameters()) guardUpdate(AccumulationState.gradientState(name), allFinite);
            }
            publishLossScaling();
        }
        var schema = new StateSchema(entries);
        var declaredInputs = new ArrayList<>(request.dataInputs());
        if (mode != null) declaredInputs.add(mode);
        for (var entry : schema.entries()) declaredInputs.add(inputs.get(entry.name()));
        var publications = new ArrayList<Tensor>(1 + 2 * request.metrics().size());
        publications.add(request.loss());
        for (var metric : request.metrics().values()) {
            publications.add(metric.total());
            publications.add(metric.count());
        }
        if (learningRate != null) {
            publications.add(updates.get(LearningRateState.FACTOR_STATE));
            publications.add(updates.get(root + "/step"));
        }
        if (pending != null) {
            publications.add(updates.get(AccumulationState.PENDING_STATE));
            if (learningRate == null) publications.add(updates.get(root + "/step"));
        }
        // Loss, metrics and state updates must use the same forward trajectory as the gradients.
        updates.replaceAll((_, value) -> primals.bind(value));
        // Capture boundaries require unique values; reshape aliases preserve slots without arithmetic.
        var published = new IdentityHashMap<Tensor, Boolean>();
        for (int i = 0; i < publications.size(); i++) {
            Tensor value = primals.bind(publications.get(i));
            publications.set(i, published.put(value, Boolean.TRUE) == null
                    ? value : value.reshape(value.descriptor().shape()));
        }
        return StateCapture.capture(CaptureRequest.forward(publications).withInputs(declaredInputs),
                schema, inputs, updates, TraceContext.disabled());
    }

    private void guardUpdate(String name, Tensor condition) {
        Tensor candidate = updates.get(name), previous = inputs.get(name);
        updates.put(name, candidate.descriptor().dataType().isFloating()
                ? Tensor.where(condition, candidate, previous) : selectCounter(condition, candidate, previous));
    }

    private void publishLossScaling() {
        LossScaling policy = request.lossScaling().orElseThrow();
        Tensor zero = Tensor.scalar(ScalarValue.int64(0));
        Tensor nextFiniteSteps = finiteSteps.add(Tensor.scalar(ScalarValue.int64(1)));
        Tensor belowInterval = nextFiniteSteps.lessThan(Tensor.scalar(ScalarValue.int64(policy.growthInterval())));
        Tensor grownScale = scale.mul(Tensor.scalar(ScalarValue.float32(policy.growthFactor())))
                .minimum(Tensor.scalar(ScalarValue.float32(policy.maxScale())));
        Tensor backedOffScale = scale.mul(Tensor.scalar(ScalarValue.float32(policy.backoffFactor())))
                .maximum(Tensor.scalar(ScalarValue.float32(policy.minScale())));
        Tensor validScale = Tensor.where(belowInterval, scale, grownScale);
        Tensor validSteps = selectCounter(belowInterval, nextFiniteSteps, zero);
        if (accumulate != null) {
            validScale = Tensor.where(accumulate, scale, validScale);
            validSteps = selectCounter(accumulate, finiteSteps, validSteps);
        }
        updates.put(TrainingRequest.LOSS_SCALE_STATE, Tensor.where(allFinite, validScale, backedOffScale));
        updates.put(TrainingRequest.FINITE_STEPS_STATE, selectCounter(allFinite, validSteps, zero));
    }

    /** Where is floating-only; scalar If preserves every INT64 counter bit without a float cast. */
    private static Tensor selectCounter(Tensor condition, Tensor whenTrue, Tensor whenFalse) {
        Tensor trueValue = Tensor.input(whenTrue.descriptor()), trueOther = Tensor.input(whenFalse.descriptor());
        Tensor falseOther = Tensor.input(whenTrue.descriptor()), falseValue = Tensor.input(whenFalse.descriptor());
        return If.apply(condition, List.of(whenTrue, whenFalse),
                new FunctionBody(List.of(trueValue, trueOther), List.of(trueValue)),
                new FunctionBody(List.of(falseOther, falseValue), List.of(falseValue))).getFirst();
    }

    StatefulGraph captureClear() {
        if (mode == null) throw new IllegalStateException("gradient accumulation is not enabled");
        var schema = new StateSchema(entries);
        var clearInputs = new HashMap<String, Tensor>();
        var clearUpdates = new HashMap<String, Tensor>();
        var declared = new ArrayList<Tensor>();
        var outputs = new ArrayList<Tensor>();
        for (var entry : schema.entries()) {
            Tensor input = Tensor.input(entry.descriptor());
            clearInputs.put(entry.name(), input);
            declared.add(input);
            if (entry.name().startsWith(TrainingRequest.ACCUMULATION_STATE_ROOT + "/")) {
                Tensor zero = zero(entry.descriptor());
                clearUpdates.put(entry.name(), zero);
                outputs.add(zero);
            }
        }
        StatefulGraph captured = StateCapture.capture(CaptureRequest.forward(outputs).withInputs(declared),
                schema, clearInputs, clearUpdates, TraceContext.disabled());
        return new StatefulGraph(captured.graph(), schema, captured.bindings(), 0);
    }

    private static Tensor zero(TensorDescriptor descriptor) {
        return Tensor.full(descriptor.shape(), ScalarValue.zero(descriptor.dataType()));
    }

    private static DataType workingType(DataType logicalType) {
        return switch (logicalType) {
            case FLOAT16, BFLOAT16, FLOAT32, FLOAT64 -> logicalType;
            default -> DataType.FLOAT32;
        };
    }

    record WorkingParameter(DataType logicalType, TensorDescriptor descriptor, Tensor value, Tensor gradient) {}
}
