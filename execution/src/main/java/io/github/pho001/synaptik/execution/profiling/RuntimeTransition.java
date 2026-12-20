package io.github.pho001.synaptik.execution.profiling;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.TrainingSession;
import io.github.pho001.synaptik.runtime.*;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.*;
import io.github.pho001.synaptik.training.GradientMode;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.*;
import java.util.concurrent.CancellationException;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/**
 * Checks execution changes using disposable sessions, preserving the entire supplied training state.
 *
 * <p>The bounded training probe first checks exact restored bytes, then compares losses and every final state lane after private applying updates. Integer/BOOL comparisons are exact; floating absolute-plus-relative tolerances are dtype-specific and reported in provenance. A missing reference target is explicitly recorded rather than passed off as equivalence. No finite probe proves agreement on every future batch.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runtimeSelection"}
 *
 * @see io.github.pho001.synaptik.execution.Execution
 */
public final class RuntimeTransition {
    private RuntimeTransition() {}
    private static final String STATUS = "execution.transition.status";
    private static final String ERROR = "execution.transition.max-absolute-error";
    private static final String FAILURE = "execution.transition.reference";

    /** Outcome of checking the selected target against the previous target. */
    public enum Status {
        /** Both probes ran and agreed within tolerance. */
        VERIFIED,
        /** The selected target ran successfully but the previous target could not be probed. */
        REFERENCE_UNAVAILABLE
    }

    /**
     * Detached result of the enclosing preparation operation with immutable recorded provenance.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runtimeSelection"}
     * @param configuration immutable transition target identities, status, comparison tolerances and bounded compatibility diagnostics
     */
    public record Result(Map<String, String> configuration) {
        /**
         * Validates and snapshots the immutable Result components described by this record.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runtimeSelection"}
         * @param configuration immutable transition target identities, status, comparison tolerances and bounded compatibility diagnostics
         */
        public Result {
            configuration = Map.copyOf(configuration);
            var status = Status.valueOf(configuration.getOrDefault(STATUS, ""));
            boolean verified = status == Status.VERIFIED;
            if (verified != configuration.containsKey(ERROR) || verified == configuration.containsKey(FAILURE))
                throw new IllegalArgumentException("Inconsistent transition result");
            if (verified) {
                double maximum = Double.parseDouble(configuration.get(ERROR));
                if (!Double.isFinite(maximum) || maximum < 0)
                    throw new IllegalArgumentException("Invalid transition error");
            } else if (configuration.get(FAILURE).isBlank()) {
                throw new IllegalArgumentException("Missing reference failure");
            }
        }

        /** {@return the outcome of the comparison} */
        public Status status() { return Status.valueOf(configuration.get(STATUS)); }

        /** {@return the largest absolute difference, only when both targets ran} */
        public OptionalDouble maximumAbsoluteError() {
            return status() == Status.VERIFIED ? OptionalDouble.of(Double.parseDouble(configuration.get(ERROR))) : OptionalDouble.empty();
        }

        /** {@return why the previous target was unavailable, if applicable} */
        public Optional<String> referenceFailure() { return Optional.ofNullable(configuration.get(FAILURE)); }
    }
    private record Probe(List<HostValue> losses, StateSnapshot state) {}
    private static final class ReferenceUnavailable extends RuntimeException {
        private static final long serialVersionUID = 1L;
        ReferenceUnavailable(Throwable cause) { super(cause); }
    }

    /** Reads transition provenance from a saved run without executing another probe. */
    public static Optional<Result> savedResult(Map<String, String> configuration) {
        if (!configuration.containsKey(STATUS)) return Optional.empty();
        var values = new TreeMap<String, String>();
        configuration.forEach((key, value) -> {
            if (key.startsWith("execution.transition.")) values.put(key, value);
        });
        return Optional.of(new Result(values));
    }

    /**
     * Restores exact bytes before any test update; compares losses and every final state lane.
     * With accumulation, a private commit also exercises the optimizer and saved pending gradients.
     * A missing reference runtime is reported explicitly; target failures and mismatches abort.
     * This bounded probe is a compatibility check, not a proof for all future training inputs.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runtimeSelection"}
     * @param previous previous concrete execution target used as the comparison reference when available
     * @param selected concrete proposed provider/device/options to probe without mutating the original run
     * @param workload detached representative model state, host inputs, signatures and accumulation plan; probes use private state only
     * @param cancelled cooperative cancellation predicate checked between preparation steps; native work already in progress is not forcibly interrupted
     * @param progress synchronous preparation status observer; this callback does not own or advance the user run
     * @return detached transition status and comparison provenance, explicitly recording unavailable reference runtimes
     */
    public static Result verify(RuntimeConfiguration previous, RuntimeConfiguration selected,
                                RuntimeOptimization.Workload workload, BooleanSupplier cancelled,
                                Consumer<String> progress) {
        Objects.requireNonNull(previous); Objects.requireNonNull(selected); Objects.requireNonNull(workload);
        Objects.requireNonNull(cancelled); Objects.requireNonNull(progress);
        if (!workload.training()) throw new IllegalArgumentException("A runtime transition requires a training workload");
        check(cancelled);
        progress.accept("Verifying new backend on a private training state");
        var target = probe(selected, workload, cancelled, false);
        var values = new TreeMap<String, String>();
        values.put("execution.transition.version", "1");
        values.put("execution.transition.program", Artifacts.programFingerprint(workload.model().program()));
        recordTarget(values, "previous", previous); recordTarget(values, "selected", selected);
        values.put("execution.transition.probe-batches", Integer.toString(workload.batches().size()));
        values.put("execution.transition.tolerances", "abs+rel*max(|a|,|b|): f64=1e-10+1e-8; f32=1e-6+1e-4; f16=1e-3+1e-2; bf16=1e-2+5e-2; fp8=0.125+0.25; integers exact");
        Probe reference;
        try {
            progress.accept("Comparing with the previous backend on a private training state");
            reference = probe(previous, workload, cancelled, true);
        } catch (CancellationException failure) { throw failure; }
        catch (ReferenceUnavailable unavailable) {
            check(cancelled);
            var cause = unavailable.getCause();
            String reason = cause.getClass().getSimpleName() + ": " + Objects.toString(cause.getMessage(), "No details");
            values.put(STATUS, Status.REFERENCE_UNAVAILABLE.name());
            values.put(FAILURE, reason.substring(0, Math.min(512, reason.length())));
            progress.accept("Target verified; previous backend could not be checked");
            return new Result(values);
        }
        double maximum = 0;
        for (int i = 0; i < target.losses().size(); i++) {
            if (!reference.losses().get(i).descriptor().equals(target.losses().get(i).descriptor()))
                throw new IllegalArgumentException("Backend transition changed the loss type or shape");
            maximum = Math.max(maximum, compare("loss/" + i, reference.losses().get(i).descriptor(),
                    reference.losses().get(i).data(), target.losses().get(i).data()));
        }
        if (!reference.state().schema().equals(target.state().schema())) throw new IllegalArgumentException("Backend transition changed the state schema");
        for (var entry : reference.state().schema().entries()) {
            check(cancelled);
            maximum = Math.max(maximum, compare(entry.name(), entry.descriptor(), reference.state().data(entry.name()), target.state().data(entry.name())));
        }
        values.put(STATUS, Status.VERIFIED.name());
        values.put(ERROR, Double.toString(maximum));
        progress.accept("Backend transition verified; checkpoint and data cursors unchanged");
        return new Result(values);
    }

    private static Probe probe(RuntimeConfiguration target, RuntimeOptimization.Workload workload, BooleanSupplier cancelled, boolean reference) {
        check(cancelled);
        DeviceRuntime opened;
        try { opened = Runtimes.open(target); }
        catch (CancellationException cancelledOpen) { throw cancelledOpen; }
        catch (RuntimeException | LinkageError unavailable) { if (reference) throw new ReferenceUnavailable(unavailable); throw unavailable; }
        try (var runtime = opened) {
            var model = workload.model();
            TrainingSession compiled;
            try { compiled = Execution.on(runtime).load(model).compileTraining(); }
            catch (CancellationException cancelledCompile) { throw cancelledCompile; }
            catch (RuntimeException | LinkageError unavailable) { if (reference) throw new ReferenceUnavailable(unavailable); throw unavailable; }
            try (var session = compiled) {
                check(cancelled);
                var restored = session.snapshot();
                if (!model.state().schema().equals(restored.schema())) throw new IllegalArgumentException("Backend changed checkpoint state declarations");
                for (var entry : model.state().schema().entries()) {
                    check(cancelled);
                    if (model.state().data(entry.name()).mismatch(restored.data(entry.name())) != -1)
                        throw new IllegalArgumentException("Backend did not restore exact checkpoint bytes: " + entry.name());
                }
                for (var batch : workload.validationBatches()) {
                    var uploaded = new ArrayList<DeviceBuffer>();
                    try {
                        check(cancelled);
                        for (var input : batch.inputs()) uploaded.add(runtime.upload(input.descriptor(), input.data()));
                        try (var result = session.evaluate(uploaded)) { for (var output : result.outputs()) output.toHost(); }
                    } finally { for (int i = uploaded.size() - 1; i >= 0; i--) uploaded.get(i).close(); }
                }
                var losses = new ArrayList<HostValue>();
                var mode = workload.accumulationSteps() == 1 ? GradientMode.RESET_AND_STEP : GradientMode.ACCUMULATE_AND_STEP;
                for (var batch : workload.batches()) {
                    check(cancelled);
                    var loss = session.run(batch.inputs(), mode);
                    finite("loss", loss.descriptor(), loss.data()); losses.add(loss);
                }
                var state = session.snapshot();
                for (var entry : state.schema().entries()) { check(cancelled); finite(entry.name(), entry.descriptor(), state.data(entry.name())); }
                return new Probe(List.copyOf(losses), state);
            }
        }
    }
    private static void recordTarget(Map<String, String> values, String prefix, RuntimeConfiguration target) {
        values.put("execution.transition." + prefix + ".provider", target.provider());
        values.put("execution.transition." + prefix + ".device", target.deviceType());
        values.put("execution.transition." + prefix + ".ordinal", Integer.toString(target.deviceOrdinal()));
        target.options().forEach((key, value) -> values.put("execution.transition." + prefix + ".option." + key, value));
    }
    private static void check(BooleanSupplier cancelled) {
        if (cancelled.getAsBoolean() || Thread.currentThread().isInterrupted()) throw new CancellationException("Backend transition cancelled");
    }
    private static void finite(String name, TensorDescriptor descriptor, MemorySegment bytes) {
        if (!descriptor.dataType().isFloating()) return;
        int width = descriptor.dataType().bitWidth() / 8;
        for (long offset = 0; offset < bytes.byteSize(); offset += width)
            if (!Double.isFinite(lane(descriptor.dataType(), bytes, offset)))
                throw new IllegalArgumentException("Backend transition produced non-finite values: " + name);
    }
    // Package-visible for numerical-contract regression tests, including low-precision lanes.
    static double compare(String name, TensorDescriptor descriptor, MemorySegment reference, MemorySegment actual) {
        if (reference.byteSize() != actual.byteSize()) throw new IllegalArgumentException("Backend transition changed tensor size: " + name);
        var type = descriptor.dataType();
        if (!type.isFloating()) {
            if (reference.mismatch(actual) != -1) throw new IllegalArgumentException("Backend transition changed integer/Boolean state: " + name);
            return 0;
        }
        double absolute = switch (type) { case FLOAT64 -> 1e-10; case FLOAT32 -> 1e-6; case FLOAT16 -> 1e-3; case BFLOAT16 -> 1e-2; default -> .125; };
        double relative = switch (type) { case FLOAT64 -> 1e-8; case FLOAT32 -> 1e-4; case FLOAT16 -> 1e-2; case BFLOAT16 -> 5e-2; default -> .25; };
        double maximum = 0;
        for (long offset = 0; offset < reference.byteSize(); offset += type.bitWidth() / 8) {
            double left = lane(type, reference, offset), right = lane(type, actual, offset), error = Math.abs(left - right);
            if (!Double.isFinite(left) || !Double.isFinite(right) || error > absolute + relative * Math.max(Math.abs(left), Math.abs(right)))
                throw new IllegalArgumentException("Backend transition numerical mismatch at " + name + " lane " + offset / (type.bitWidth() / 8) + ": " + left + " vs " + right);
            maximum = Math.max(maximum, error);
        }
        return maximum;
    }
    private static double lane(DataType type, MemorySegment bytes, long offset) {
        return switch (type) {
            case FLOAT64 -> bytes.get(ValueLayout.JAVA_DOUBLE_UNALIGNED, offset);
            case FLOAT32 -> bytes.get(ValueLayout.JAVA_FLOAT_UNALIGNED, offset);
            case FLOAT16 -> Float16Bits.toFloat(bytes.get(ValueLayout.JAVA_SHORT_UNALIGNED, offset));
            case BFLOAT16 -> BFloat16Bits.toFloat(bytes.get(ValueLayout.JAVA_SHORT_UNALIGNED, offset));
            case FLOAT8_E4M3 -> Float8E4M3Bits.toFloat(bytes.get(ValueLayout.JAVA_BYTE, offset));
            case FLOAT8_E5M2 -> Float8E5M2Bits.toFloat(bytes.get(ValueLayout.JAVA_BYTE, offset));
            default -> throw new IllegalArgumentException("Expected floating tensor");
        };
    }
}
