package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowCatalog.Choice;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowCatalog.Parameter;
import io.github.pho001.synaptik.signal.Waveforms;
import io.github.pho001.synaptik.tensor.GraphRngState;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Set;

final class WorkflowGenerator {
    private enum Wave {
        SINE("Sine"), SQUARE("Square"), TRIANGLE("Triangle"), SAWTOOTH("Sawtooth"), CHIRP("Chirp"),
        WHITE_NOISE("White noise"), IMPULSE("Unit impulse"), STEP("Step"), PULSE("Pulse");

        final String label;
        Wave(String label) { this.label = label; }
    }

    static final List<Parameter> PARAMETERS = List.of(
            Parameter.choice("wave", "Waveform", "SINE",
                    Arrays.stream(Wave.values()).map(wave -> new Choice(wave.name(), wave.label)).toList()),
            Parameter.decimal("frequencyHz", "Frequency / start (Hz)", 440, Math.nextUp(0.0), 10)
                    .when(WorkflowGenerator::periodic),
            Parameter.decimal("endHz", "End frequency (Hz)", 3200, Math.nextUp(0.0), 10)
                    .when(options -> "CHIRP".equals(options.get("wave"))),
            Parameter.select("sweep", "Sweep", "LINEAR", "QUADRATIC", "LOGARITHMIC", "HYPERBOLIC")
                    .when(options -> "CHIRP".equals(options.get("wave"))),
            Parameter.integer("eventSample", "Start sample", 0, 0, WorkflowSignal.MAX_STEREO_FRAMES)
                    .when(WorkflowGenerator::event),
            Parameter.integer("pulseWidth", "Pulse width (samples)", 32, 1, WorkflowSignal.MAX_STEREO_FRAMES)
                    .when(options -> "PULSE".equals(options.get("wave"))),
            Parameter.integer("sampleRate", "Sample rate (Hz)", 16000, 1, 1 << 24),
            Parameter.decimal("duration", "Duration (s)", 2, Math.nextUp(0.0), 0.1),
            Parameter.decimal("amplitude", "Amplitude / noise RMS", 0.8, 0, 1, 0.05),
            Parameter.decimal("noiseRms", "Added noise RMS", 0, 0, 1, 0.01)
                    .when(options -> !whiteNoise(options)),
            Parameter.integer("seed", "Noise seed", 42, 0, Integer.MAX_VALUE),
            Parameter.integer("spikeInterval", "Spike interval (samples)", 0, 0, WorkflowSignal.MAX_STEREO_FRAMES),
            Parameter.decimal("spikeAmplitude", "Spike amplitude", 0.9, 0, 1, 0.05));

    private WorkflowGenerator() {}

    static String summary(Workflow.Block block) {
        var options = block.parameters();
        var wave = Wave.valueOf(options.get("wave"));
        if (Integer.parseInt(options.get("spikeInterval")) > 0) return wave.label + " + spikes";
        return !whiteNoise(options) && Double.parseDouble(options.get("noiseRms")) > 0
                ? wave.label + " + noise"
                : wave.label;
    }

    private static boolean whiteNoise(Map<String, String> options) { return "WHITE_NOISE".equals(options.get("wave")); }
    private static boolean event(Map<String, String> options) {
        return switch (Wave.valueOf(options.get("wave"))) {
            case IMPULSE, STEP, PULSE -> true;
            default -> false;
        };
    }
    private static boolean periodic(Map<String, String> options) { return !whiteNoise(options) && !event(options); }

    static void validate(Map<String, String> options) {
        int rate = Integer.parseInt(options.get("sampleRate"));
        double nyquist = rate / 2.0;
        if (periodic(options) && (Double.parseDouble(options.get("frequencyHz")) >= nyquist
                || "CHIRP".equals(options.get("wave")) && Double.parseDouble(options.get("endHz")) >= nyquist))
            throw new IllegalArgumentException("Generator frequencies must stay below half the sample rate.");
        long frames = Math.round(Double.parseDouble(options.get("duration")) * rate);
        if (frames < 2 || frames > WorkflowSignal.MAX_STEREO_FRAMES)
            throw new IllegalArgumentException("Choose a duration that gives at least two frames and fits in a 4 MiB WAV.");
        if (event(options) && Integer.parseInt(options.get("eventSample")) >= frames)
            throw new IllegalArgumentException("The start sample must lie inside the generated signal.");
    }

    static WorkflowRun.Node run(Workflow.Block block, WorkflowRun.Context context, WorkflowRun.Inputs inputs) {
        var options = block.parameters();
        int rate = Integer.parseInt(options.get("sampleRate"));
        double duration = Double.parseDouble(options.get("duration"));
        double frequency = Double.parseDouble(options.get("frequencyHz"));
        double amplitude = Double.parseDouble(options.get("amplitude"));
        long frames = Math.round(duration * rate);
        var index = Tensor.iota(Shape.of(frames), 0, DataType.INT64).cast(DataType.FLOAT64);
        var time = index.div(rate);
        var phase = time.mul(2 * Math.PI * frequency);
        int eventSample = Integer.parseInt(options.get("eventSample"));
        var eventStart = Tensor.scalar(ScalarValue.float64(eventSample));
        var wave = switch (Wave.valueOf(options.get("wave"))) {
            case SINE -> phase.sin();
            case SQUARE -> Waveforms.square(phase, 0.5);
            case TRIANGLE -> Waveforms.sawtooth(phase, 0.5);
            case SAWTOOTH -> Waveforms.sawtooth(phase, 1);
            case CHIRP -> Waveforms.chirp(time, frequency, duration, Double.parseDouble(options.get("endHz")),
                    Waveforms.Sweep.valueOf(options.get("sweep")), -90);
            case IMPULSE -> Waveforms.unitImpulse(Shape.of(frames), DataType.FLOAT64, eventSample);
            case STEP -> index.greaterOrEqual(eventStart).cast(DataType.FLOAT64);
            case PULSE -> index.greaterOrEqual(eventStart).logicalAnd(index.lessThan(Tensor.scalar(
                    ScalarValue.float64(eventSample + Integer.parseInt(options.get("pulseWidth")))))).cast(DataType.FLOAT64);
            case WHITE_NOISE -> Tensor.full(Shape.of(frames), ScalarValue.float64(0));
        };
        var samples = wave.mul(amplitude);
        int spikeInterval = Integer.parseInt(options.get("spikeInterval"));
        if (spikeInterval > 0) {
            double spikeAmplitude = Double.parseDouble(options.get("spikeAmplitude"));
            // Count multiples after frame zero. Half a sample keeps the floor stable at exact multiples.
            var multiples = index.add(0.5).div(spikeInterval).floor().mul(spikeInterval).equalTo(index);
            var spikes = multiples.logicalAnd(index.greaterThan(Tensor.scalar(ScalarValue.float64(0))));
            samples = samples.add(spikes.cast(DataType.FLOAT64).mul(spikeAmplitude));
        }
        var signal = Tensor.stack(1, samples, samples);
        double noiseRms = whiteNoise(options) ? amplitude : Double.parseDouble(options.get("noiseRms"));
        if (noiseRms > 0) {
            long seed = Long.parseLong(options.get("seed"));
            var noise = GraphRngState.initial(seed, 0).normal(Shape.of(frames, 2), DataType.FLOAT64).output();
            signal = signal.add(noise.mul(noiseRms));
        }
        var values = context.execution().compute(signal, Map.of());
        var stereo = new WorkflowSignal.Samples(Set.of(), rate, values);
        return new WorkflowRun.Node(new WorkflowRun.SignalOutput(stereo, null), null, List.of(), null);
    }
}
