package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.extensions.workbench.workflow.Workflow.Block;
import io.github.pho001.synaptik.extensions.workbench.workflow.Workflow.Port;
import io.github.pho001.synaptik.extensions.workbench.workflow.Workflow.Type;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowSignal.SpectrumMethod;
import java.text.NumberFormat;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.function.Consumer;
import java.util.function.Function;
import java.util.function.Predicate;

/** Definitions shared by the block palette, inspector, workflow files and runner. */
enum WorkflowCatalog {
    WAV("audio.input", "Audio Input", "Audio", block -> block.parameters().get("channels") + " WAV", Type.SIGNAL, Ui.WAV_INPUT,
            List.of(Parameter.select("channels", "Channels", "Stereo", "Mono", "Auto")), WorkflowRun::readAudio),
    AUDIO_OUTPUT("audio.output", "Audio Output", "Audio", block -> "Stereo", null, Ui.AUDIO_OUTPUT,
            List.of(), WorkflowRun::playOutput, signalInput()),
    EXPORT_WAV("audio.exportWav", "Export WAV", "Audio", block -> "Stereo", null, Ui.EXPORT,
            List.of(), WorkflowRun::exportWav, signalInput()),
    GENERATOR("signal.generator", "Signal Generator", "Signal/Sampling", WorkflowGenerator::summary, Type.STEREO, Ui.STANDARD,
            WorkflowGenerator.PARAMETERS, WorkflowGenerator::validate, WorkflowGenerator::run),
    RESAMPLE("signal.resample", "Resample", "Signal/Sampling", WorkflowCatalog::resampleSummary, Type.SIGNAL, Ui.STANDARD,
            List.of(Parameter.integer("sampleRate", "Target sample rate (Hz)", 48000, 1, 1 << 24)),
            WorkflowRun::resample, signalInput()),
    DELAY("signal.delay", "Delay", "Signal/Sampling", block -> block.parameters().get("samples") + " samples",
            Type.SIGNAL, Ui.STANDARD, List.of(Parameter.integer("samples", "Delay (samples)", 0, 0, Integer.MAX_VALUE)),
            WorkflowRun::delay, signalInput()),
    ALIGN_SIGNALS("signal.align", "Align Signals", "Signal/Sampling", block -> "Time alignment", Ui.LABELED_INPUTS,
            List.of(Parameter.integer("lagSamples", "Unwired lag (samples)", 0, -Integer.MAX_VALUE, Integer.MAX_VALUE)),
            List.of(new Port("a", "A", Type.SIGNAL), new Port("b", "B", Type.SIGNAL)), options -> {},
            WorkflowRun::alignSignals, new Port("a", "A", Type.SIGNAL), new Port("b", "B", Type.SIGNAL),
            new Port("lag", "Lag", Type.LAG, false)),
    TRIM("signal.trimPad", "Trim & Pad", "Signal/Sampling", block -> block.parameters().get("unit"), Type.SIGNAL, Ui.STANDARD,
            List.of(Parameter.select("unit", "Units", "Samples", "Milliseconds"),
                    Parameter.decimal("start", "Start", 0, 0, 1),
                    Parameter.decimal("length", "Length (0 = rest)", 0, 0, 1),
                    Parameter.decimal("before", "Pad before", 0, 0, 1),
                    Parameter.decimal("after", "Pad after", 0, 0, 1)), WorkflowBasic::trim, signalInput()),
    SEGMENT("signal.segment", "Segment & Frame", "Signal/Sampling", block -> block.parameters().get("length") + " samples",
            Ui.STANDARD, List.of(Parameter.integer("length", "Frame size (samples)", 512, 1, 65536),
                    Parameter.integer("overlap", "Overlap (samples)", 256, 0, 65535)),
            List.of(new Port("tensor", "Frames", Type.TENSOR)), options -> {}, WorkflowBasic::segment, signalInput()),
    GAIN("signal.gain", "Gain", "Signal/Math", block -> block.parameters().get("gainDb") + " dB", Type.SIGNAL, Ui.STANDARD,
            List.of(Parameter.decimal("gainDb", "Gain (dB)", 0, -120, 60, 1)), WorkflowRun::gain, signalInput()),
    MIX("signal.mix", "Mix", "Signal/Math", block -> "B " + block.parameters().get("balance") + "%", Type.SIGNAL, Ui.LABELED_INPUTS,
            List.of(Parameter.integer("balance", "Signal B (%)", 50, 0, 100)), WorkflowRun::mix,
            new Port("a", "A", Type.SIGNAL), new Port("b", "B", Type.SIGNAL)),
    DIFFERENCE("signal.difference", "Difference", "Signal/Math", block -> "A − B", Type.SIGNAL, Ui.LABELED_INPUTS,
            List.of(), WorkflowRun::difference, new Port("a", "A", Type.SIGNAL), new Port("b", "B", Type.SIGNAL)),
    NORMALIZE("signal.normalize", "Normalize", "Signal/Math", block -> block.parameters().get("measure"), Type.SIGNAL, Ui.STANDARD,
            List.of(Parameter.select("measure", "Target measure", "Peak", "RMS"),
                    Parameter.decimal("target", "Target amplitude", 0.9, 0, 0.01),
                    Parameter.select("channels", "Channels", "Linked", "Independent")), WorkflowBasic::normalize, signalInput()),
    DETREND("signal.detrend", "Detrend", "Signal/Math", block -> block.parameters().get("trend"), Type.SIGNAL, Ui.STANDARD,
            List.of(Parameter.select("trend", "Trend", "Constant", "Linear")), WorkflowBasic::detrend, signalInput()),
    CORRELATION("signal.crossCorrelation", "Cross-correlation", "Signal/Analysis", block -> "Lag estimate", Ui.LABELED_INPUTS,
            List.of(Parameter.integer("maxLag", "Max lag (samples)", 4096, 0, 65536),
                    Parameter.integer("referenceLag", "Reference lag (samples)", 0, -65536, 65536)),
            List.of(new Port("lag", "Lag", Type.LAG)), options -> {}, WorkflowRun::correlation,
            new Port("a", "A", Type.MONO), new Port("b", "B", Type.MONO)),
    SIGNAL_METRICS("signal.metrics", "Signal Metrics", "Signal/Analysis", block -> "RMS · Peak", null, Ui.LABELED_INPUTS,
            List.of(Parameter.select("view", "Display", "Levels", "Detailed"),
                    Parameter.decimal("clip", "Clipping threshold", 1, Math.nextUp(0.0), .01)),
            WorkflowRun::signalMetrics, new Port("a", "A", Type.SIGNAL),
            new Port("b", "B", Type.SIGNAL, false), new Port("c", "C", Type.SIGNAL, false),
            new Port("reference", "Ref", Type.SIGNAL, false)),
    ENVELOPE("signal.envelope", "Envelope", "Signal/Analysis", block -> "Hilbert", Type.SIGNAL, Ui.WAVEFORM,
            List.of(), WorkflowBasic::envelope, signalInput()),
    PEAKS("signal.peaks", "Peak Detector", "Signal/Analysis", block -> "Prominence · width", Ui.STANDARD,
            List.of(Parameter.decimal("height", "Minimum height", 0, -Double.MAX_VALUE, 0.01),
                    Parameter.decimal("prominence", "Minimum prominence", 0.05, 0, 0.01),
                    Parameter.decimal("width", "Minimum width (samples)", 0, 0, 1),
                    Parameter.integer("distance", "Minimum distance (samples)", 1, 1, Integer.MAX_VALUE)),
            List.of(new Port("events", "Peaks", Type.EVENTS)), options -> {}, WorkflowBasic::peaks,
            new Port("signal", "Signal", Type.MONO)),
    STFT("signal.stft", "STFT", "Signal/Transforms", block -> "Hann · " + block.parameters().get("windowSize"), Ui.STANDARD,
            List.of(Parameter.choice("windowSize", "FFT size", "1024", List.of(new Choice("256", "256"), new Choice("512", "512"),
                    new Choice("1024", "1024"), new Choice("2048", "2048"), new Choice("4096", "4096")))),
            List.of(timeFrequencyPort()), options -> {}, WorkflowSpectral::stft, signalInput()),
    FFT("signal.fft", "FFT", "Signal/Transforms", block -> block.parameters().get("bins"), Ui.STANDARD,
            List.of(Parameter.integer("fftSize", "FFT size (0 = input)", 0, 0, WorkflowSignal.MAX_STEREO_FRAMES),
                    Parameter.select("bins", "Frequency bins", "One sided", "Two sided", "Centered"),
                    Parameter.select("normalization", "Normalization", "BACKWARD", "FORWARD", "ORTHO")),
            List.of(spectrumPort()), options -> {}, WorkflowSpectral::fft, signalInput()),
    INVERSE_FFT("signal.inverseFft", "Inverse FFT", "Signal/Transforms", block -> "Waveform", Type.SIGNAL, Ui.STANDARD,
            List.of(), WorkflowSpectral::inverseFft, spectrumPort()),
    SPECTRAL_MASK("signal.spectralMask", "Spectral Mask", "Signal/Transforms", block -> block.parameters().get("gainDb") + " dB",
            Ui.STANDARD, List.of(Parameter.decimal("lowerHz", "Lower edge (Hz)", 900, 0, 1),
                    Parameter.decimal("upperHz", "Upper edge (Hz)", 1100, Math.nextUp(0.0), 1),
                    Parameter.decimal("gainDb", "Band gain (dB)", -60, -120, 60, 1)),
            List.of(maskPort()), options -> {}, WorkflowSpectral::mask, maskPort()),
    INVERSE_STFT("signal.inverseStft", "Inverse STFT", "Signal/Transforms", block -> "Waveform", Type.SIGNAL, Ui.STANDARD,
            List.of(), WorkflowSpectral::inverse, timeFrequencyPort()),
    REAL_TRANSFORM("signal.realTransform", "Real Transform", "Signal/Transforms", block -> block.parameters().get("family"),
            Ui.STANDARD, List.of(Parameter.select("family", "Transform", "DCT", "DST", "Hankel"),
                    Parameter.select("type", "Type", "II", "I", "III", "IV").when(WorkflowCatalog::trigonometric),
                    Parameter.select("normalization", "Normalization", "BACKWARD", "FORWARD", "ORTHO").when(WorkflowCatalog::trigonometric),
                    Parameter.decimal("spacing", "Log sample spacing", 0.1, Math.nextUp(0.0), 0.01).when(p -> !trigonometric(p)),
                    Parameter.decimal("order", "Hankel order", 0, -Double.MAX_VALUE, 0.1).when(p -> !trigonometric(p)),
                    Parameter.decimal("offset", "Log offset", 0, -Double.MAX_VALUE, 0.01).when(p -> !trigonometric(p)),
                    Parameter.decimal("bias", "Bias", 0, -Double.MAX_VALUE, 0.01).when(p -> !trigonometric(p))),
            List.of(realCoefficients()), options -> {}, WorkflowSpectralAnalysis::transform, signalInput()),
    INVERSE_REAL_TRANSFORM("signal.inverseRealTransform", "Inverse Real Transform", "Signal/Transforms", block -> "DCT · DST · Hankel",
            Type.SIGNAL, Ui.STANDARD, List.of(), WorkflowSpectralAnalysis::inverse, realCoefficients()),
    WAVELET("signal.wavelet", "Wavelet Analysis", "Signal/Transforms", block -> "Ricker", Ui.STANDARD,
            List.of(Parameter.decimal("first", "Smallest width (samples)", 1, Math.nextUp(0.0), 1),
                    Parameter.decimal("last", "Largest width (samples)", 32, Math.nextUp(0.0), 1),
                    Parameter.integer("count", "Widths", 16, 2, 128)),
            List.of(new Port("tensor", "Coefficients", Type.TENSOR)), options -> {}, WorkflowSpectralAnalysis::wavelet,
            new Port("signal", "Signal", Type.MONO)),
    CROSS_SPECTRUM("view.crossSpectrum", "Cross Spectrum", "Visualization", block -> "Magnitude · phase", null, Ui.LABELED_INPUTS,
            WorkflowSpectrumOptions.PAIR, WorkflowSpectralAnalysis::crossSpectrum, monoA(), monoB()),
    COHERENCE("view.coherence", "Coherence", "Visualization", block -> "Magnitude squared", null, Ui.LABELED_INPUTS,
            WorkflowSpectrumOptions.PAIR.subList(0, WorkflowSpectrumOptions.PAIR.size() - 1), WorkflowSpectralAnalysis::coherence, monoA(), monoB()),
    ZOOM_FFT("view.zoomFft", "Zoom FFT / CZT", "Visualization", block -> "Frequency interval", null, Ui.STANDARD,
            List.of(Parameter.decimal("lowerHz", "Lower edge (Hz)", 900, 0, 1),
                    Parameter.decimal("upperHz", "Upper edge (Hz)", 1100, Math.nextUp(0.0), 1),
                    Parameter.integer("bins", "Frequency points", 512, 2, 16384)), WorkflowSpectralAnalysis::zoom, signalInput()),
    LOMB("view.lombScargle", "Lomb–Scargle", "Visualization", block -> "Irregular timestamps", null, Ui.STANDARD,
            List.of(Parameter.text("times", "Time (s)", "0 .13 .21 .39 .55 .63 .79 .91"),
                    Parameter.text("values", "Amplitude", "0 1 .48 -.98 .59 1 -.48 -.90"),
                    Parameter.decimal("lowerHz", "Lower edge (Hz)", 0.1, Math.nextUp(0.0), 0.1),
                    Parameter.decimal("upperHz", "Upper edge (Hz)", 8, Math.nextUp(0.0), 0.1),
                    Parameter.integer("bins", "Frequency points", 256, 2, 16384),
                    Parameter.select("mean", "Mean", "Floating", "Fixed"),
                    Parameter.select("normalization", "Normalization", "NORMALIZED", "POWER", "AMPLITUDE")), WorkflowSpectralAnalysis::lomb),
    SPLIT("signal.splitChannels", "Split Channels", "Signal/Channels", block -> "Stereo → 2 mono",
            Ui.STANDARD, List.of(), List.of(new Port("left", "Left", Type.MONO), new Port("right", "Right", Type.MONO)),
            options -> {}, WorkflowRun::split, new Port("signal", "Signal", Type.STEREO)),
    JOIN("signal.joinChannels", "Join Channels", "Signal/Channels", block -> "2 mono → stereo",
            Type.STEREO, Ui.LABELED_INPUTS, List.of(), WorkflowRun::join,
            new Port("left", "Left", Type.MONO), new Port("right", "Right", Type.MONO)),
    CHANNEL_MAP("signal.channelMap", "Channel Map", "Signal/Channels", block -> block.parameters().get("mode"), Type.SIGNAL, Ui.STANDARD,
            List.of(Parameter.select("mode", "Mode", "Left", "Right", "Swap", "Weighted mono", "Duplicate mono"),
                    Parameter.decimal("left", "Left weight", 0.5, -10, 10, 0.01).when(p -> p.get("mode").equals("Weighted mono")),
                    Parameter.decimal("right", "Right weight", 0.5, -10, 10, 0.01).when(p -> p.get("mode").equals("Weighted mono"))),
            WorkflowBasic::mapChannels, signalInput()),
    FIR("signal.fir", "FIR Filter", "Signal/Filters/FIR", WorkflowFir::summary, Type.SIGNAL, Ui.STANDARD,
            WorkflowFir.PARAMETERS, WorkflowFir::validate, WorkflowFir::run, signalInput()),
    CONVOLUTION("signal.convolution", "Convolution", "Signal/Filters", block -> block.parameters().get("mode"), Type.SIGNAL,
            Ui.LABELED_INPUTS, List.of(Parameter.select("mode", "Output", "FULL", "SAME", "VALID"),
                    Parameter.select("method", "Method", "AUTO", "DIRECT", "FFT", "Overlap-add")), WorkflowFilters::convolution,
            signalInput(), new Port("kernel", "Kernel", Type.SIGNAL)),
    FILTER_DESIGN("signal.filterDesign", "Filter Design", "Signal/Filters", block -> block.parameters().get("strategy"), Ui.STANDARD,
            WorkflowFilters.DESIGN, List.of(filterPort()), options -> {}, WorkflowFilters::design),
    APPLY_FILTER("signal.applyFilter", "Apply Filter", "Signal/Filters", block -> block.parameters().get("phase"), Type.SIGNAL,
            Ui.LABELED_INPUTS, List.of(Parameter.select("phase", "Phase", "Causal", "Zero phase")), WorkflowFilters::apply, signalInput(), filterPort()),
    BUTTERWORTH("signal.butterworth", "IIR Filter (SOS)", "Signal/Filters/IIR", WorkflowIir::summary,
            Type.SIGNAL, Ui.STANDARD, WorkflowIir.PARAMETERS, WorkflowIir::validate, WorkflowIir::run,
            signalInput()),
    NOTCH("signal.iirNotch", "IIR notch", "Signal/Filters/IIR",
            WorkflowCatalog::notchSummary, Type.SIGNAL, Ui.NOTCH,
            List.of(Parameter.decimal("frequency", "Frequency (Hz)", 1000, Math.nextUp(0.0), 0.1),
                    Parameter.decimal("quality", "Q", 24, Math.nextUp(0.0), 0.1)),
            WorkflowRun::notch, signalInput(), new Port("frequency", "Frequency", Type.HZ, false)),
    IIR_PEAK("signal.iirPeak", "Peak", "Signal/Filters/IIR", block -> "IIR resonator", Type.SIGNAL, Ui.STANDARD,
            List.of(Parameter.decimal("frequency", "Center (Hz)", 1000, Math.nextUp(0.0), 1),
                    Parameter.decimal("quality", "Q", 24, Math.nextUp(0.0), 0.1),
                    Parameter.select("phase", "Phase", "Causal", "Zero phase")), WorkflowFilters::peak, signalInput()),
    IIR_COMB("signal.iirComb", "Comb", "Signal/Filters/IIR", block -> block.parameters().get("mode"), Type.SIGNAL, Ui.STANDARD,
            List.of(Parameter.decimal("frequency", "Spacing (Hz)", 1000, Math.nextUp(0.0), 1),
                    Parameter.decimal("quality", "Q", 24, Math.nextUp(0.0), 0.1),
                    Parameter.select("mode", "Mode", "Notches", "Peaks"), Parameter.select("dc", "DC", "Reject", "Pass"),
                    Parameter.select("phase", "Phase", "Causal", "Zero phase")), WorkflowFilters::comb, signalInput()),
    WIENER("signal.wiener", "Wiener Filter", "Signal/Denoising", block -> "White noise",
            Type.SIGNAL, Ui.LABELED_INPUTS, List.of(), WorkflowRun::wiener, signalInput(),
            new Port("noiseReference", "Noise reference", Type.SIGNAL)),
    LOCAL_WIENER("signal.localWiener", "Local Wiener", "Signal/Denoising", block -> "Auto noise",
            Type.SIGNAL, Ui.STANDARD, List.of(smoothingWindow(3)), WorkflowCatalog::validateSmoothingWindow,
            WorkflowRun::localWiener, signalInput()),
    MEDIAN("signal.median", "Median Filter", "Signal/Smoothing", block -> "Window " + block.parameters().get("window"),
            Type.SIGNAL, Ui.STANDARD, List.of(smoothingWindow(5)), WorkflowCatalog::validateSmoothingWindow,
            WorkflowRun::median, signalInput()),
    SAVITZKY_GOLAY("signal.savitzkyGolay", "Savitzky–Golay", "Signal/Smoothing", WorkflowCatalog::savitzkyGolaySummary,
            Type.SIGNAL, Ui.STANDARD, List.of(smoothingWindow(11), Parameter.integer("order", "Polynomial degree", 3, 0, 8),
            Parameter.integer("derivative", "Derivative order", 0, 0, 8)), WorkflowCatalog::validateSavitzkyGolay,
            WorkflowRun::savitzkyGolay, signalInput()),
    WHITTAKER("signal.whittaker", "Whittaker–Henderson", "Signal/Smoothing", block -> block.parameters().get("mode"),
            Type.SIGNAL, Ui.WAVEFORM, List.of(Parameter.select("mode", "Penalty selection", "Manual", "Automatic"),
                    Parameter.decimal("penalty", "Penalty", 10, 0, 1).when(p -> p.get("mode").equals("Manual")),
                    Parameter.integer("order", "Difference order", 2, 1, 8),
                    Parameter.text("weights", "Weights (optional)", "")), WorkflowFilters::whittaker, signalInput()),
    KALMAN_FILTER("signal.kalman", "Kalman Filter", "Signal/State Estimation", block -> "Random walk",
            Type.SIGNAL, Ui.STANDARD, kalmanParameters(), WorkflowRun::kalmanFilter, signalInput()),
    KALMAN_SMOOTHER("signal.kalmanSmoother", "Kalman Smoother", "Signal/State Estimation", block -> "Random walk · RTS",
            Type.SIGNAL, Ui.STANDARD, kalmanParameters(), WorkflowRun::kalmanSmoother, signalInput()),
    LTI_SYSTEM("signal.ltiSystem", "LTI System", "Signal/Systems", block -> block.parameters().get("domain"), Ui.STANDARD,
            List.of(Parameter.select("domain", "Domain", "Continuous", "Discrete"),
                    Parameter.select("representation", "Definition", "Transfer function", "State space", "ZPK", "SOS"),
                    Parameter.decimal("period", "Sample period (s)", .001, Math.nextUp(0.0), .001).when(p -> p.get("domain").equals("Discrete")),
                    Parameter.text("numerator", "Numerator", "157.91367").when(p -> lti(p, "Transfer function")),
                    Parameter.text("denominator", "Denominator", "1 3.141593 157.91367").when(p -> lti(p, "Transfer function")),
                    Parameter.text("a", "A (rows with |)", "0 1 | -157.91367 -3.141593").when(p -> lti(p, "State space")),
                    Parameter.text("b", "B (rows with |)", "0 | 157.91367").when(p -> lti(p, "State space")),
                    Parameter.text("c", "C (rows with |)", "1 0").when(p -> lti(p, "State space")),
                    Parameter.text("d", "D (rows with |)", "0").when(p -> lti(p, "State space")),
                    Parameter.text("zeros", "Zeros (Re Im | …)", "").when(p -> lti(p, "ZPK")),
                    Parameter.text("poles", "Poles (Re Im | …)", "-2 -12 | -2 12").when(p -> lti(p, "ZPK")),
                    Parameter.decimal("gain", "Gain", 150, -Double.MAX_VALUE, 1).when(p -> lti(p, "ZPK")),
                    Parameter.text("sos", "SOS rows (6 values)", "0 0 157.91367 1 3.141593 157.91367").when(p -> lti(p, "SOS")),
                    Parameter.select("view", "Display as", "State space", "Transfer function", "ZPK", "SOS")),
            List.of(systemPort()), options -> {}, WorkflowSystems::define),
    DISCRETIZE("signal.discretize", "Discretize System", "Signal/Systems", block -> block.parameters().get("method"), Ui.STANDARD,
            List.of(Parameter.select("method", "Method", "ZOH", "TUSTIN", "EULER", "BACKWARD_EULER", "FOH", "IMPULSE", "GBT",
                            "Matched pole-zero", "Least squares"),
                    Parameter.decimal("period", "Sample period (s)", .001, Math.nextUp(0.0), .001),
                    Parameter.decimal("alpha", "GBT alpha", 0.5, 0, 1, .05).when(p -> p.get("method").equals("GBT"))),
            List.of(systemPort()), options -> {}, WorkflowSystems::discretize, systemPort()),
    SYSTEM_RESPONSE("signal.systemResponse", "System Response", "Signal/Systems", block -> block.parameters().get("view"), Ui.STANDARD,
            List.of(Parameter.select("view", "Output view", "Time responses", "Bode", "Pole–zero"),
                    Parameter.integer("input", "Input index", 0, 0, 255), Parameter.integer("output", "Output index", 0, 0, 255),
                    Parameter.integer("samples", "Response samples", 512, 1, 65536),
                    Parameter.decimal("period", "Continuous step (s)", .001, Math.nextUp(0.0), .001),
                    Parameter.decimal("lowerHz", "Lower edge (Hz)", .1, Math.nextUp(0.0), .1).when(p -> p.get("view").equals("Bode")),
                    Parameter.decimal("upperHz", "Upper edge (Hz)", 200, Math.nextUp(0.0), 1).when(p -> p.get("view").equals("Bode"))),
            List.of(new Port("impulse", "Impulse", Type.MONO), new Port("step", "Step", Type.MONO)), options -> {},
            WorkflowSystems::response, systemPort()),
    SIMULATE_SYSTEM("signal.simulateSystem", "Simulate System", "Signal/Systems", block -> "Output · states", Ui.LABELED_INPUTS,
            List.of(Parameter.text("initial", "Initial state (optional)", ""),
                    Parameter.integer("output", "Output (0 = all)", 0, 0, 256)),
            List.of(signalInput(), new Port("states", "States", Type.TENSOR), new Port("final", "Final state", Type.TENSOR)),
            options -> {}, WorkflowSystems::simulate, systemPort(), signalInput(), new Port("initial", "Initial state", Type.TENSOR, false)),
    POLE_PLACEMENT("signal.polePlacement", "Pole Placement", "Signal/Systems", block -> block.parameters().get("method"), Ui.STANDARD,
            List.of(Parameter.select("method", "Method", "YT", "KNV0"),
                    Parameter.text("poles", "Poles (Re Im | …)", "-4 | -6")),
            List.of(systemPort(), new Port("gain", "Feedback K", Type.TENSOR)), options -> {}, WorkflowSystems::place, systemPort()),
    CSV_INPUT("data.csvInput", "CSV Input", "Data/Tables", block -> "Delimited text", Ui.FILE_INPUT,
            csvParameters(), List.of(tablePort()), options -> {}, WorkflowData::csv),
    TEXT_CORPUS("data.textCorpus", "Text Corpus", "Data/Text", block -> "One word per line", Ui.FILE_INPUT,
            List.of(), List.of(tablePort()), options -> {}, WorkflowTextData::corpus),
    CHARACTER_DATASET("data.characterDataset", "Character Dataset", "Data/Text", block -> "Tokenize · split · batch", Ui.STANDARD,
            List.of(Parameter.integer("batch", "Batch size", 32, 1, 256),
                    Parameter.integer("context", "Context length", 36, 2, 256),
                    Parameter.integer("validation", "Validation (%)", 10, 1, 50),
                    Parameter.integer("seed", "Split seed", 42, 0, Integer.MAX_VALUE)),
            List.of(new Port("train", "Training batches", Type.CHARACTER_BATCHES),
                    new Port("validation", "Validation batches", Type.CHARACTER_BATCHES), vocabularyPort()),
            options -> {}, WorkflowTextData::dataset, tablePort()),
    CSV_EXPORT("data.csvExport", "CSV Export", "Data/Tables", block -> "Table or sampled data", null, Ui.STANDARD,
            List.of(csvSeparator()), WorkflowData::csvExport, new Port("data", "Table or signal", Type.VALUE)),
    CSV_SIGNAL("data.csvSignal", "Signal from CSV", "Data/Tables", block -> "Columns → samples", Type.SIGNAL, Ui.STANDARD,
            List.of(Parameter.text("left", "Signal column", "1"), Parameter.text("right", "Second channel (optional)", ""),
                    Parameter.text("time", "Time column in seconds (optional)", ""), Parameter.integer("rate", "Sample rate (Hz)", 16000, 1, 1000000)),
            WorkflowData::signal, tablePort()),
    TABLE_TENSOR("data.tableTensor", "Table to Tensor", "Data/Tensors", block -> "Numeric columns", Ui.STANDARD,
            List.of(Parameter.text("columns", "Columns (comma-separated, blank = all)", "")), List.of(tensorPort()),
            options -> {}, WorkflowData::tensorFromTable, tablePort()),
    CAST("data.cast", "Cast", "Data/Tensors", block -> "Convert signal or tensor elements", Ui.STANDARD,
            List.of(WorkflowCast.outputTypeParameter()), List.of(signalOrTensorPort()), options -> {}, WorkflowCast::run, signalOrTensorPort()),
    TENSOR_TRANSFORM("data.tensorTransform", "Tensor Inspect / Transform", "Data/Tensors", WorkflowData::tensorTransformSummary, Ui.STANDARD,
            List.of(Parameter.text("shape", "Reshape (optional)", ""), Parameter.text("axes", "Permute axes (optional)", ""),
                    Parameter.text("meanAxes", "Mean over axes (optional)", ""),
                    Parameter.select("dtype", "Data type", "Keep", "FLOAT32", "FLOAT64", "INT32", "INT64")),
            List.of(tensorPort()), options -> {}, WorkflowData::tensorTransform, tensorPort()),
    AUDIO_DATASET("data.audioDataset", "Audio Dataset", "Data/Datasets", block -> "WAV files · class folders", Ui.FILE_INPUT,
            List.of(), List.of(new Port("clips", "Labeled WAV files", Type.AUDIO_DATASET)), options -> {}, WorkflowData::audioDataset),
    DATASET_INPUT("data.datasetInput", "Dataset Input", "Data/Datasets", block -> block.parameters().get("mode"), Ui.FILE_INPUT,
            List.of(Parameter.select("mode", "Source", "CSV", "Images", "Text"), csvSeparator(), csvHeader(),
                    Parameter.text("columns", "Feature columns (blank = all except target)", ""),
                    Parameter.text("target", "Target column (optional)", ""),
                    Parameter.integer("classes", "One-hot classes (0 = numeric target)", 0, 0, 4096),
                    Parameter.select("textLabel", "Text line format", "Text only", "Label + tab + text").when(p -> p.get("mode").equals("Text")),
                    Parameter.integer("width", "Image width", 32, 1, 1024), Parameter.integer("height", "Image height", 32, 1, 1024)),
            List.of(datasetPort()), options -> {}, WorkflowData::dataset, new Port("table", "Table", Type.TABLE, false)),
    TENSOR_DATASET("data.tensorDataset", "Tensor Dataset", "Data/Datasets", block -> "Inputs in model order · target", Ui.LABELED_INPUTS,
            List.of(), List.of(datasetPort()), options -> {}, WorkflowTensorData::tensors,
            new Port("input", "Input 1", Type.TENSOR), new Port("target", "Target", Type.TENSOR),
            new Port("input2", "Input 2", Type.TENSOR, false), new Port("input3", "Input 3", Type.TENSOR, false)),
    BATCH_FILE("data.batchFile", "Batch File", "Data/Datasets", block -> ".synbatches · target last", Ui.FILE_INPUT,
            List.of(), List.of(datasetPort()), options -> {}, WorkflowTensorData::file),
    DATASET_SPLIT("data.datasetSplit", "Dataset Split", "Data/Datasets", block -> "Seed " + block.parameters().get("seed"), Ui.LABELED_INPUTS,
            List.of(Parameter.integer("train", "Training (%)", 70, 0, 100), Parameter.integer("validation", "Validation (%)", 15, 0, 100),
                    Parameter.integer("seed", "Seed", 42, 0, Integer.MAX_VALUE)),
            List.of(new Port("train", "Train", Type.DATASET), new Port("validation", "Validation", Type.DATASET),
                    new Port("test", "Test", Type.DATASET)), options -> {}, WorkflowData::split, datasetPort()),
    DATASET_BATCH("data.datasetBatch", "Dataset Batch", "Data/Datasets", block -> block.parameters().get("size") + " samples per batch", Ui.STANDARD,
            List.of(Parameter.integer("size", "Batch size", 16, 1, 1024), Parameter.integer("batch", "Preview batch (zero-based)", 0, 0, Integer.MAX_VALUE),
                    Parameter.select("padding", "Sequence length", "Exact", "Zero pad"),
                    Parameter.integer("padLength", "Padded length (0 = longest in dataset)", 0, 0, 65536)
                            .when(p -> p.get("padding").equals("Zero pad"))),
            List.of(datasetPort(), new Port("features", "Features / Input 1", Type.TENSOR),
                    new Port("targets", "Targets", Type.TENSOR, false), new Port("features2", "Input 2", Type.TENSOR, false),
                    new Port("features3", "Input 3", Type.TENSOR, false)),
            options -> {}, WorkflowData::batch, datasetPort()),
    IMAGE_INPUT("image.input", "Image Input", "Image/Input & Output", block -> "Raster image", Ui.FILE_INPUT,
            List.of(), List.of(imagePort()), options -> {}, WorkflowImages::read),
    IMAGE_OUTPUT("image.output", "Image Output", "Image/Input & Output", block -> "Preview · PNG export", null, Ui.STANDARD,
            List.of(), WorkflowImages::write, imagePort()),
    IMAGE_GEOMETRY("image.geometry", "Resize / Crop / Warp", "Image/Geometry", block -> block.parameters().get("mode"), Ui.STANDARD,
            List.of(Parameter.select("mode", "Operation", "Resize", "Crop", "Warp"),
                    Parameter.integer("width", "Width", 64, 1, 2048), Parameter.integer("height", "Height", 64, 1, 2048),
                    Parameter.integer("x", "Crop x", 0, 0, Integer.MAX_VALUE).when(p -> p.get("mode").equals("Crop")),
                    Parameter.integer("y", "Crop y", 0, 0, Integer.MAX_VALUE).when(p -> p.get("mode").equals("Crop")),
                    Parameter.select("interpolation", "Interpolation", "LINEAR", "NEAREST", "CUBIC").when(p -> p.get("mode").equals("Resize")),
                    Parameter.text("affine", "Affine matrix (two rows, target → source)", "1 0 0 0 1 0").when(p -> p.get("mode").equals("Warp"))),
            List.of(imagePort()), options -> {}, WorkflowImages::geometry, imagePort()),
    IMAGE_NORMALIZE("image.normalize", "Image Normalize", "Image/Preparation", block -> block.parameters().get("layout"), Ui.STANDARD,
            List.of(Parameter.select("layout", "Channel layout", "NCHW", "NHWC"),
                    Parameter.select("colors", "Color channels", "RGB", "BGR", "Gray", "RGBA"),
                    Parameter.decimal("low", "Output minimum", 0, -10000, .1),
                    Parameter.decimal("high", "Output maximum", 1, -10000, .1)),
            List.of(tensorPort()), options -> {}, WorkflowImages::normalize, imagePort()),
    IMAGE_OVERLAY("image.overlay", "Image Overlay", "Image/Visualization", block -> "Mask · boxes · labels", Ui.LABELED_INPUTS,
            List.of(Parameter.text("labels", "Box labels (comma-separated)", ""),
                    Parameter.select("coordinates", "Box coordinates", "Pixels", "Normalized")), List.of(imagePort()), options -> {},
            WorkflowImages::overlay, imagePort(), new Port("mask", "Mask", Type.TENSOR, false),
            new Port("boxes", "Boxes (y1 x1 y2 x2)", Type.TENSOR, false)),
    WORKFLOW_INPUT("workflow.input", "Workflow Input", "Workflow/Composition", block -> block.parameters().get("name"), Ui.STANDARD,
            List.of(Parameter.text("name", "Port name", "Input")), List.of(valuePort()), options -> {}, WorkflowComposition::input),
    WORKFLOW_OUTPUT("workflow.output", "Workflow Output", "Workflow/Composition", block -> block.parameters().get("name"), null, Ui.STANDARD,
            List.of(Parameter.text("name", "Port name", "Output")), WorkflowComposition::output, valuePort()),
    SUBWORKFLOW("workflow.call", "Subworkflow", "Workflow/Composition", block -> block.parameters().get("outputName"), Ui.FILE_INPUT,
            List.of(Parameter.text("inputName", "Input 1 name", "Input"), Parameter.text("inputName2", "Input 2 name", ""),
                    Parameter.text("inputName3", "Input 3 name", ""), Parameter.text("outputName", "Output 1 name", "Output"),
                    Parameter.text("outputName2", "Output 2 name", ""), Parameter.text("outputName3", "Output 3 name", "")),
            List.of(valuePort(), new Port("value2", "Output 2", Type.VALUE, false), new Port("value3", "Output 3", Type.VALUE, false)),
            options -> {}, WorkflowComposition::run, new Port("input", "Input 1", Type.VALUE, false),
            new Port("input2", "Input 2", Type.VALUE, false), new Port("input3", "Input 3", Type.VALUE, false)),
    LOAD_MODEL("ml.loadModel", "Model", "Neural Networks/Models", block -> ".synmodel · ONNX", Ui.FILE_INPUT,
            List.of(Parameter.select(WorkflowModels.ONNX_BATCH_SHAPE, "ONNX batch shape",
                    "Use declared shape", WorkflowModels.REPAIR_ONNX_BATCH)),
            List.of(modelPort()), options -> {}, WorkflowModels::load),
    SAVE_MODEL("ml.saveModel", "Save Model", "Neural Networks/Models", block -> block.parameters().get("format"), null, Ui.STANDARD,
            List.of(Parameter.select("format", "Format", "Synaptik", "ONNX inference")), WorkflowModels::save, modelPort()),
    MODEL_BUILDER("ml.modelBuilder", "Model Builder", "Neural Networks/Models", block -> "Input · " + block.parameters().get("shape"), Ui.STANDARD,
            List.of(Parameter.text("shape", "Input shape (e.g. batch features)", "0 2"),
                    Parameter.text("layers", "Layers (| separated)", "Dense 8 | Tanh | Dense 1"),
                    Parameter.integer("seed", "Seed", 42, 0, Integer.MAX_VALUE)),
            List.of(modelPort()), options -> {}, WorkflowModels::build, new Port("example", "Shape example", Type.TENSOR, false)),
    MODEL_DIAGRAM("ml.modelDiagram", "Model Diagram", "Neural Networks/Models", block -> "Architecture · signature", null, Ui.STANDARD,
            List.of(), WorkflowModels::diagram, modelPort()),
    CHARACTER_TRANSFORMER("ml.characterTransformer", "Character Transformer", null, block -> "Causal decoder",
            Ui.STANDARD, List.of(Parameter.integer("width", "Embedding width", 32, 4, 256),
                    Parameter.integer("heads", "Attention heads", 4, 1, 16),
                    Parameter.integer("layers", "Decoder layers", 2, 1, 8),
                    Parameter.integer("feedForward", "Feed-forward width", 64, 4, 1024),
                    Parameter.integer("seed", "Model seed", 42, 0, Integer.MAX_VALUE)), List.of(modelPort()),
            options -> {}, WorkflowTextData::transformer, new Port("batches", "Training batches", Type.CHARACTER_BATCHES)),
    INFERENCE("ml.inference", "Inference", "Neural Networks/Execution", block -> "Named tensor inputs / outputs", Ui.LABELED_INPUTS,
            WorkflowCompiler.append(List.of(Parameter.integer("maxSamples", "Max samples (0 = all)", 0, 0, Integer.MAX_VALUE),
                    Parameter.text("input1", "Input 1 name (blank = signature order)", ""), Parameter.text("input2", "Input 2 name", ""),
                    Parameter.text("input3", "Input 3 name", ""), Parameter.text("output1", "Output 1 name (blank = signature order)", ""),
                    Parameter.text("output2", "Output 2 name", ""), Parameter.text("output3", "Output 3 name", ""))),
            List.of(new Port("prediction", "Prediction 1", Type.TENSOR), new Port("prediction2", "Prediction 2", Type.TENSOR, false),
                    new Port("prediction3", "Prediction 3", Type.TENSOR, false),
                    new Port("usedInputs", "Used inputs", Type.TENSOR, false)), options -> {}, WorkflowModels::infer, modelPort(),
            new Port("input", "Input 1", Type.TENSOR), new Port("input2", "Input 2", Type.TENSOR, false), new Port("input3", "Input 3", Type.TENSOR, false)),
    GENERATE_TEXT("ml.generateText", "Generate Text", "Neural Networks/Execution", block -> "Character model",
            Ui.FILE_INPUT, List.of(Parameter.text("prefix", "Prefix", ""),
                    Parameter.integer("samples", "Words", 12, 1, 256),
                    Parameter.integer("characters", "Max new characters", 24, 1, 512),
                    Parameter.decimal("temperature", "Temperature", .85, .05, 5, .05),
                    Parameter.integer("seed", "Seed", 42, 0, Integer.MAX_VALUE)),
            List.of(new Port("words", "Words", Type.TABLE)), options -> {}, WorkflowText::generate, modelPort(),
            new Port("vocabulary", "Vocabulary", Type.VOCABULARY, false)),
    TRAIN("ml.train", "Train", "Neural Networks/Execution", block -> block.file().isBlank() ? "Model or checkpoint" : "Resume saved run", Ui.LABELED_INPUTS,
            WorkflowCompiler.append(List.of(Parameter.text(WorkflowModels.BOUND_INPUT, "Bound input dimensions", ""),
                    Parameter.select(WorkflowLearning.RUN_MODE, "Run mode", WorkflowLearning.FROM_SOURCE,
                            WorkflowLearning.NEW_RUN, WorkflowLearning.RESUME_RUN),
                    Parameter.integer("epochs", "Epochs", 20, 1, 2000),
                    Parameter.integer("epoch", "Target epoch (0 = saved plan)", 0, 0, Integer.MAX_VALUE),
                    Parameter.select("loss", "Objective", "MSE", "MAE", "Cross entropy", "Quantile"),
                    Parameter.text("quantiles", "Quantiles in output order", "0.1, 0.5, 0.9")
                            .when(p -> p.get("loss").equals("Quantile")),
                    Parameter.select("optimizer", "Optimizer", "Adam", "SGD", "AdamW"),
                    Parameter.decimal("rate", "Learning rate", .01, 1e-8, .001),
                    Parameter.decimal("weightDecay", "Weight decay", 0, 0, .001),
                    Parameter.decimal("beta1", "Beta 1", .9, 0, Math.nextDown(1.0), .01).when(WorkflowCatalog::isAdam),
                    Parameter.decimal("beta2", "Beta 2", .999, 0, Math.nextDown(1.0), .001).when(WorkflowCatalog::isAdam),
                    Parameter.decimal("epsilon", "Epsilon", 1e-8, Double.MIN_NORMAL, 1e-8).when(WorkflowCatalog::isAdam),
                    Parameter.decimal("momentum", "Momentum", 0, 0, Math.nextDown(1.0), .01).when(p -> !isAdam(p)),
                    Parameter.select("lastBatch", "Incomplete batch", "Require full", "Drop"))),
            List.of(modelPort(), checkpointPort()), options -> {}, WorkflowLearning::train,
            new Port("source", "Model or checkpoint", Type.TRAINING_SOURCE, false),
            new Port("dataset", "Training data", Type.TRAINING_DATA), new Port("validation", "Validation", Type.TRAINING_DATA, false)),
    EVALUATE("ml.evaluate", "Evaluate", "Neural Networks/Execution", block -> block.parameters().get("metric"), null, Ui.LABELED_INPUTS,
            List.of(Parameter.select("metric", "Metrics", "Regression", "Classification"),
                    Parameter.integer("plottedTarget", "Plotted target (1-based)", 1, 1, Integer.MAX_VALUE)
                            .when(p -> p.get("metric").equals("Regression"))),
            WorkflowLearning::evaluate, modelPort(), datasetPort()),
    FEATURE_SCALING("ml.features", "Feature Extraction / Scaling", "ML/Features", block -> "Columns · offset · scale", Ui.STANDARD,
            List.of(Parameter.text("indices", "Feature indices (zero-based, optional)", ""),
                    Parameter.text("offsets", "Offsets to subtract (optional)", ""), Parameter.text("scales", "Multipliers (optional)", "")),
            List.of(tensorPort()), options -> {}, WorkflowFeatures::scale, tensorPort()),
    MEL_FEATURES("ml.mel", "Mel Features", "ML/Features", block -> block.parameters().get("bands") + " bands", Ui.STANDARD,
            List.of(Parameter.integer("bands", "Mel bands", 24, 1, 512), Parameter.decimal("lower", "Lower edge (Hz)", 0, 0, 1),
                    Parameter.decimal("upper", "Upper edge (Hz, 0 = Nyquist)", 0, 0, 1),
                    Parameter.select("log", "Scale", "Log power", "Power")),
            List.of(tensorPort()), options -> {}, WorkflowFeatures::mel, timeFrequencyPort()),
    PREDICTION_VIEW("ml.predictionView", "Prediction View", "ML/Visualization", block -> block.parameters().get("mode"), null, Ui.LABELED_INPUTS,
            List.of(Parameter.select("mode", "Display", "Scores", "Logits", "Regression", "Mask", "Detections"),
                    Parameter.text("labels", "Prediction labels (comma-separated)", ""),
                    Parameter.text("featureLabels", "Input labels (comma-separated)", "").when(p -> p.get("mode").equals("Regression")),
                    Parameter.integer("top", "Top K per example or class", 5, 1, 200),
                    Parameter.decimal("iou", "Detection IoU threshold", .5, 0, .05),
                    Parameter.decimal("threshold", "Detection score threshold", .25, -100000, .05)), WorkflowFeatures::predictions,
            tensorPort(), new Port("boxes", "Boxes (y1 x1 y2 x2)", Type.TENSOR, false),
            new Port("features", "Input values", Type.TENSOR, false)),
    SPECTRUM("view.spectrum", "Spectrum", "Visualization",
            block -> SpectrumMethod.valueOf(block.parameters().get("method")).label, null, Ui.STANDARD,
            WorkflowSpectrumOptions.SPECTRUM, WorkflowRun::spectrum, signalInput()),
    SPECTRUM_COMPARISON("view.spectrumComparison", "Compare Spectra", "Visualization", block -> "PSD · FFT amplitude",
            null, Ui.STANDARD, List.of(), WorkflowRun::spectrumComparison, signalInput()),
    WAVEFORM("view.waveform", "Waveform", "Visualization", block -> "Left · Right", null, Ui.WAVEFORM,
            List.of(), WorkflowRun::waveform, signalInput()),
    SPECTROGRAM("view.spectrogram", "Spectrogram", "Visualization", block -> "STFT · Left · Right", null, Ui.STANDARD,
            WorkflowSpectrumOptions.SPECTROGRAM, WorkflowRun::spectrogram, signalInput()),
    COMPARE("view.beforeAfter", "Before / after", "Visualization", block -> "Waveform · STFT", null, Ui.LABELED_INPUTS,
            List.of(), WorkflowRun::compare,
            new Port("before", "Before", Type.SIGNAL), new Port("after", "After", Type.SIGNAL)),
    ALIGNMENT("view.alignment", "Waveform Overlay", "Visualization", block -> "Waveform overlay", null, Ui.LABELED_INPUTS,
            List.of(), WorkflowRun::alignment, new Port("original", "A", Type.SIGNAL),
            new Port("delayed", "B", Type.SIGNAL), new Port("filtered", "C", Type.SIGNAL, false)),
    PLAYBACK("audio.playback", "Playback & export", null, block -> "Stereo", null, Ui.PLAYBACK,
            List.of(), WorkflowRun::playLegacy, signalInput());

    enum Ui {
        STANDARD, WAV_INPUT, FILE_INPUT, AUDIO_OUTPUT, EXPORT, NOTCH, LABELED_INPUTS, PLAYBACK, WAVEFORM;

        boolean exportOnTile() { return this == AUDIO_OUTPUT || this == EXPORT; }
        boolean waveformCharts() { return this == WAV_INPUT || this == AUDIO_OUTPUT || this == WAVEFORM; }
    }

    final String id;
    final String label;
    final String category;
    final Function<Block, String> summary;
    final List<Port> outputs;
    final Ui ui;
    final List<Parameter> parameters;
    private final Consumer<Map<String, String>> validate;
    final WorkflowRun.Operation operation;
    final List<Port> inputs;

    WorkflowCatalog(String id, String label, String category, Function<Block, String> summary, Type output, Ui ui,
                    List<Parameter> parameters, WorkflowRun.Operation operation, Port... inputs) {
        this(id, label, category, summary, output, ui, parameters, options -> {}, operation, inputs);
    }

    WorkflowCatalog(String id, String label, String category, Function<Block, String> summary, Type output, Ui ui,
                    List<Parameter> parameters, Consumer<Map<String, String>> validate,
                    WorkflowRun.Operation operation, Port... inputs) {
        this(id, label, category, summary, ui, parameters,
                output == null ? List.of() : List.of(new Port(output == Type.HZ ? "frequency" : "signal", "Signal", output)),
                validate, operation, inputs);
    }

    WorkflowCatalog(String id, String label, String category, Function<Block, String> summary, Ui ui,
                    List<Parameter> parameters, List<Port> outputs, Consumer<Map<String, String>> validate,
                    WorkflowRun.Operation operation, Port... inputs) {
        this.id = id;
        this.label = label;
        this.category = category;
        this.summary = summary;
        this.outputs = outputs;
        this.ui = ui;
        this.parameters = parameters;
        this.validate = validate;
        this.operation = operation;
        this.inputs = List.of(inputs);
    }

    private static Port tablePort() { return new Port("table", "Table", Type.TABLE); }
    private static Port tensorPort() { return new Port("tensor", "Tensor", Type.TENSOR); }
    private static Port signalOrTensorPort() { return new Port("value", "Value", Type.SIGNAL_OR_TENSOR); }
    private static Port imagePort() { return new Port("image", "Image", Type.IMAGE); }
    private static Port datasetPort() { return new Port("dataset", "Dataset", Type.DATASET); }
    private static Port vocabularyPort() { return new Port("vocabulary", "Vocabulary", Type.VOCABULARY); }
    private static Port checkpointPort() { return new Port("checkpoint", "Checkpoint", Type.CHECKPOINT); }
    private static Port modelPort() { return new Port("model", "Model", Type.MODEL); }
    private static Port valuePort() { return new Port("value", "Value", Type.VALUE); }
    private static Parameter csvSeparator() { return Parameter.select("separator", "Separator", "Comma", "Semicolon", "Tab"); }
    private static Parameter csvHeader() { return Parameter.select("header", "First row contains names", "Yes", "No"); }
    private static List<Parameter> csvParameters() { return List.of(csvSeparator(), csvHeader()); }
    private static Port signalInput() { return new Port("signal", "Signal", Type.SIGNAL); }
    private static Port timeFrequencyPort() { return new Port("frames", "Frames", Type.TIME_FREQUENCY); }
    private static Port spectrumPort() { return new Port("spectrum", "Spectrum", Type.COMPLEX_SPECTRUM); }
    private static Port maskPort() { return new Port("frames", "Frequency data", Type.FREQUENCY_DATA); }
    private static Port realCoefficients() { return new Port("coefficients", "Coefficients", Type.REAL_TRANSFORM); }
    private static Port filterPort() { return new Port("filter", "Coefficients", Type.FILTER); }
    private static Port systemPort() { return new Port("model", "Model", Type.LTI_MODEL); }
    private static boolean lti(Map<String, String> parameters, String representation) {
        return parameters.get("representation").equals(representation);
    }
    private static Port monoA() { return new Port("a", "A", Type.MONO); }
    private static Port monoB() { return new Port("b", "B", Type.MONO); }
    private static boolean trigonometric(Map<String, String> parameters) { return !parameters.get("family").equals("Hankel"); }

    private static String resampleSummary(Block block) {
        int rate = Integer.parseInt(block.parameters().get("sampleRate"));
        return NumberFormat.getIntegerInstance(Locale.ROOT).format(rate) + " Hz";
    }

    private static Parameter smoothingWindow(int size) {
        return Parameter.integer("window", "Window (samples)", size, 1, 127);
    }

    private static void validateSmoothingWindow(Map<String, String> options) {
        if (Integer.parseInt(options.get("window")) % 2 == 0)
            throw new IllegalArgumentException("Use an odd number of samples for the window.");
    }

    private static void validateSavitzkyGolay(Map<String, String> options) {
        validateSmoothingWindow(options);
        int order = Integer.parseInt(options.get("order"));
        if (order >= Integer.parseInt(options.get("window")))
            throw new IllegalArgumentException("The polynomial degree must be smaller than the window.");
        if (Integer.parseInt(options.get("derivative")) > order)
            throw new IllegalArgumentException("The derivative order must be at most the polynomial degree.");
    }

    private static String savitzkyGolaySummary(Block block) {
        var derivative = block.parameters().get("derivative");
        return derivative.equals("0") ? "Window " + block.parameters().get("window") : "Derivative " + derivative;
    }

    private static List<Parameter> kalmanParameters() {
        return List.of(Parameter.decimal("processVariance", "Process variance", 0.0004, 0, 0.0001),
                Parameter.decimal("measurementVariance", "Measurement variance", 0.04, Math.nextUp(0.0), 0.01),
                Parameter.decimal("initialVariance", "Initial variance", 0.04, 0, 0.01));
    }

    private static String notchSummary(Block block) {
        var format = NumberFormat.getNumberInstance(Locale.ROOT);
        format.setMaximumFractionDigits(2);
        return format.format(block.frequency()) + " Hz · Q " + format.format(block.quality());
    }

    private static boolean isAdam(Map<String, String> options) { return !options.get("optimizer").equals("SGD"); }

    static WorkflowCatalog byId(String id) {
        if ("ml.resumeTraining".equals(id)) return TRAIN;
        if ("ml.loadCheckpoint".equals(id)) return LOAD_MODEL;
        for (var definition : values()) if (definition.id.equals(id)) return definition;
        throw new IllegalArgumentException("Unknown block type: " + id);
    }

    int inputIndex(String id) {
        if (this == TRAIN && ("checkpoint".equals(id) || "model".equals(id))) return 0;
        for (int i = 0; i < inputs.size(); i++) if (inputs.get(i).id().equals(id)) return i;
        throw new IllegalArgumentException("Unknown input port: " + id);
    }

    Port outputPort(String id) {
        for (var output : outputs) if (output.id().equals(id)) return output;
        return null;
    }

    List<Preset> presets() {
        if (this == FIR || this == BUTTERWORTH) {
            return parameters.stream().filter(parameter -> parameter.id().equals("mode")).findFirst().orElseThrow().choices()
                    .stream().map(choice -> new Preset(this, choice.label(), Map.of("mode", choice.id()))).toList();
        }
        return List.of(new Preset(this, this == NOTCH ? "Notch" : label, Map.of()));
    }

    record Preset(WorkflowCatalog kind, String label, Map<String, String> parameters) {
        @Override public String toString() { return label; }
    }

    Map<String, String> options(Map<String, String> supplied) {
        var options = new LinkedHashMap<String, String>();
        for (var parameter : parameters)
            options.put(parameter.id(), parameter.normalize(supplied.getOrDefault(parameter.id(), parameter.defaultValue())));
        if (!options.keySet().containsAll(supplied.keySet())) throw new IllegalArgumentException("Unknown block parameter.");
        validate.accept(options);
        return Collections.unmodifiableMap(options);
    }

    @Override public String toString() { return label; }

    record Choice(String id, String label) {
        @Override public String toString() { return label; }
    }

    record Parameter(String id, String label, String defaultValue, double min, double max, double step, boolean integer,
                     List<Choice> choices, Predicate<Map<String, String>> enabled) {
        static Parameter decimal(String id, String label, double value, double min, double step) {
            return decimal(id, label, value, min, Double.MAX_VALUE, step);
        }

        static Parameter decimal(String id, String label, double value, double min, double max, double step) {
            return new Parameter(id, label, Double.toString(value), min, max, step, false, List.of(),
                    options -> true);
        }

        static Parameter integer(String id, String label, int value, int min, int max) {
            return new Parameter(id, label, Integer.toString(value), min, max, 1, true, List.of(), options -> true);
        }

        static Parameter choice(String id, String label, String value, List<Choice> choices) {
            return new Parameter(id, label, value, 0, 0, 0, false, choices, options -> true);
        }

        static Parameter select(String id, String label, String... values) {
            return choice(id, label, values[0], Arrays.stream(values).map(value -> new Choice(value, value)).toList());
        }

        static Parameter text(String id, String label, String value) {
            return new Parameter(id, label, value, 0, 0, 0, false, List.of(), options -> true);
        }

        boolean text() { return choices.isEmpty() && step == 0; }

        Parameter when(Predicate<Map<String, String>> condition) {
            return new Parameter(id, label, defaultValue, min, max, step, integer, choices, condition);
        }

        String normalize(String value) {
            if (text()) return value.strip();
            if (!choices.isEmpty()) {
                if (choices.stream().anyMatch(choice -> choice.id().equals(value))) return value;
            } else {
                try {
                    if (integer) {
                        int number = Integer.parseInt(value);
                        if (number >= min && number <= max) return Integer.toString(number);
                    } else {
                        double number = Double.parseDouble(value);
                        if (Double.isFinite(number) && number >= min && number <= max) return Double.toString(number);
                    }
                } catch (NumberFormatException ignored) {
                    // Report the same field name for malformed and out-of-range values.
                }
            }
            throw new IllegalArgumentException("Invalid value for " + label + ".");
        }
    }
}
