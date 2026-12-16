package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class WorkflowSignalStagesTest {
    private static final Path EXAMPLES = Path.of("examples").toAbsolutePath();
    private static final Path GUITAR_EXAMPLE = EXAMPLES.resolve("guitar/Guitar Effects.workflow.json");

    @Test void signalAnalysisComposesMonoEditingEnvelopePeaksAndOverlappingFrames() throws Exception {
        var result = example("signal-analysis");
        var signal = result.get("normalize").samples().signal();
        assertEquals(1, signal.channels());
        assertEquals(144, signal.frames());
        assertEquals(.9, Arrays.stream(signal.samples()).map(Math::abs).max().orElseThrow(), 1e-12);
        assertEquals(0, Arrays.stream(signal.samples()).average().orElseThrow(), 1e-12);
        var envelope = result.get("envelope").samples().signal().samples();
        assertTrue(Arrays.stream(envelope).allMatch(x -> x >= 0));
        var peaks = (WorkflowValue.PeakEvents) result.get("peaks").value();
        assertTrue(peaks.indices().toLongArray().length > 0);
        var frames = ((WorkflowValue.TensorValue) result.get("frames").value()).tensor();
        assertEquals(Shape.of(8, 32, 1), frames.descriptor().shape());
        assertArrayEquals(Arrays.copyOfRange(signal.samples(), 16, 48),
                Arrays.copyOfRange(frames.toDoubleArray(), 32, 64));
    }

    @Test void spectralWorkflowRoundTripsComplexAndRealTransformsAndMasksBothSides() throws Exception {
        var path = EXAMPLES.resolve("spectral-analysis.workflow.json");
        var workflow = Workflow.read(path);
        assertEquals(Workflow.Type.COMPLEX_SPECTRUM, workflow.outputType("mask", "frames"));
        assertThrows(IllegalArgumentException.class, () -> workflow.connect("mask", "frames", "spectrogram", 0));
        var result = run(workflow, EXAMPLES, Map.of());
        var source = result.get("tone").samples().signal().samples();
        var fft = (WorkflowValue.ComplexSpectrum) result.get("fft").value();
        assertTrue(fft.centered());
        assertEquals(1024, fft.fftSize());
        assertArrayEquals(source, result.get("fft-roundtrip").samples().signal().samples(), 1e-9);
        assertArrayEquals(source, result.get("inverse-real").samples().signal().samples(), 1e-9);
        var masked = result.get("ifft").samples().signal().samples();
        assertTrue(Arrays.stream(masked).map(x -> x * x).sum() < .05 * Arrays.stream(source).map(x -> x * x).sum());
        assertEquals(2, result.get("cross").figures().size());
        assertEquals(1, result.get("coherence").figures().size());
        var zoom = (Figure.Plot) result.get("zoom").figures().getFirst();
        assertEquals(900, zoom.x()[0], 1e-10);
        assertEquals(1100, zoom.x()[zoom.x().length - 1], 1e-10);
        assertEquals(Shape.of(8, 512), ((WorkflowValue.TensorValue) result.get("wavelet").value()).tensor().descriptor().shape());
        assertEquals(1024 / 2 + 1, ((Figure.PlotLines) result.get("spectrum").figures().getFirst()).x().length);
        assertEquals(65, ((Figure.Spectrogram) result.get("spectrogram").figures().getFirst()).frequencyBins());

        var graph = new Workflow();
        var input = graph.add(WorkflowCatalog.GENERATOR, 0, 0);
        var transform = graph.add(WorkflowCatalog.REAL_TRANSFORM, 150, 0);
        var inverse = graph.add(WorkflowCatalog.INVERSE_REAL_TRANSFORM, 300, 0);
        graph.connect(input.id(), transform.id(), 0);
        graph.connect(transform.id(), "coefficients", inverse.id(), 0);
        for (String family : List.of("DST", "Hankel")) {
            graph.update(transform.withParameters(Map.of("family", family)));
            var outputs = run(graph, EXAMPLES, Map.of(input.id(), result.get("tone")));
            assertArrayEquals(source, outputs.get(inverse.id()).samples().signal().samples(), 1e-8, family);
        }
    }

    @Test void filterDesignAndLinearSystemBlocksExchangeTypedModelsCoefficientsAndStates() throws Exception {
        var result = example("linear-systems");
        assertTrue(result.get("discrete").value() instanceof WorkflowValue.DiscreteSystem);
        var impulse = result.get("time").atOutput("impulse").samples().signal().samples();
        var simulated = result.get("simulate").samples().signal().samples();
        assertArrayEquals(Arrays.copyOf(impulse, simulated.length), simulated, 1e-11);
        assertNotNull(result.get("simulate").output("final"));
        assertEquals(3, result.get("bode").figures().size());
        var closed = (Figure.PoleZero) result.get("poles").figures().getFirst();
        var poles = closed.poles().stream().mapToDouble(root -> root.real()).sorted().toArray();
        assertArrayEquals(new double[]{-6, -4}, poles, 1e-8);
        var coefficients = ((WorkflowValue.Filter) result.get("design").value()).coefficients().toDoubleArray();
        assertArrayEquals(coefficients, Arrays.copyOf(result.get("apply").samples().signal().samples(), coefficients.length), 1e-12);
        var convolved = result.get("convolve").samples().signal().samples();
        assertArrayEquals(Arrays.copyOf(impulse, convolved.length), convolved, 1e-10);
        assertTrue(result.get("auto-smooth").figures().getFirst() instanceof Figure.ValuesTable);
    }

    @Test void filterDesignOffersLeastSquaresEquirippleAndSos() {
        var workflow = new Workflow();
        for (String mode : List.of("Least squares FIR", "Equiripple FIR", "SOS design"))
            workflow.add(WorkflowCatalog.FILTER_DESIGN, 0, 0, Map.of("strategy", mode, "taps", "31"));
        var result = run(workflow, EXAMPLES, Map.of());
        for (var entry : result.values()) {
            var filter = (WorkflowValue.Filter) entry.value();
            assertTrue(Arrays.stream(filter.coefficients().toDoubleArray()).allMatch(Double::isFinite));
            assertEquals(2, entry.figures().size());
        }
    }

    @ParameterizedTest
    @MethodSource("io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRuntimeFixtures#cpuProviders")
    void float32StereoSamplesKeepTheirTypeAndTimeGridAcrossBlocks(String provider, @TempDir Path directory) {
        var shape = Shape.of(3, 2);
        var samples = HostValue.floats(shape, .25f, -.5f, .125f, .75f, -.25f, .5f);
        var signal = new WorkflowSignal.Samples(Set.of(directory.resolve("input.wav")), 44100, samples);
        var workflow = new Workflow();
        var source = workflow.add(WorkflowCatalog.WAV, 0, 0);
        var gain = workflow.add(WorkflowCatalog.GAIN, 150, 0, Map.of("gainDb", "6.020599913279624"));
        var delay = workflow.add(WorkflowCatalog.DELAY, 300, 0, Map.of("samples", "1"));
        workflow.connect(source.id(), gain.id(), 0);
        workflow.connect(gain.id(), delay.id(), 0);

        var result = run(workflow, directory, Map.of(source.id(), WorkflowRun.stream(signal)), RuntimeConfiguration.cpu(provider));
        var amplified = result.get(gain.id()).samples().signal();
        var delayed = result.get(delay.id()).samples().signal();
        for (var stage : List.of(amplified, delayed)) {
            assertEquals(samples.descriptor(), stage.hostSamples().descriptor());
            assertEquals(44100f, stage.sampleRate());
            assertEquals(2, stage.channels());
            assertEquals(signal.sources(), stage.sources());
        }
        assertArrayEquals(new float[]{.5f, -1, .25f, 1.5f, -.5f, 1}, amplified.hostSamples().toFloatArray());
        assertArrayEquals(new float[]{0, 0, .5f, -1, .25f, 1.5f}, delayed.hostSamples().toFloatArray());
    }

    @ParameterizedTest
    @MethodSource("io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRuntimeFixtures#cpuProviders")
    void diagramTypesMatchEvaluatedSignalAndSpectrumPorts(String provider, @TempDir Path directory) {
        var graph = new Workflow();
        var wav = graph.add(WorkflowCatalog.WAV, 0, 0);
        var cast = graph.add(WorkflowCatalog.CAST, 150, 0, Map.of("dtype", "FLOAT32"));
        var gain = graph.add(WorkflowCatalog.GAIN, 300, 0);
        var fft = graph.add(WorkflowCatalog.FFT, 450, 0);
        var inverse = graph.add(WorkflowCatalog.INVERSE_FFT, 600, 0);
        var align = graph.add(WorkflowCatalog.ALIGN_SIGNALS, 750, 0);
        var mix = graph.add(WorkflowCatalog.MIX, 900, 0);
        var kalman = graph.add(WorkflowCatalog.KALMAN_FILTER, 900, 100);
        graph.connect(wav.id(), cast.id(), 0);
        graph.connect(cast.id(), "value", gain.id(), 0);
        graph.connect(gain.id(), fft.id(), 0);
        graph.connect(fft.id(), "spectrum", inverse.id(), 0);
        graph.connect(wav.id(), align.id(), 0);
        graph.connect(inverse.id(), align.id(), 1);
        graph.connect(align.id(), "a", mix.id(), 0);
        graph.connect(align.id(), "b", mix.id(), 1);
        graph.connect(align.id(), "b", kalman.id(), 0);
        var source = new WorkflowSignal.Samples(Set.of(), 16000, 2, new double[]{0, 1, .5, -.5, .25, 0, -1, 1});
        var results = run(graph, directory, Map.of(wav.id(), WorkflowRun.stream(source)), RuntimeConfiguration.cpu(provider));
        for (var types : List.of(new WorkflowDTypes(graph, Map.of()), new WorkflowDTypes(graph, results))) {
            assertEquals("FLOAT32", types.outputName(gain.id(), "signal"));
            assertEquals("FLOAT32", types.outputName(fft.id(), "spectrum"));
            assertEquals("FLOAT32", types.outputName(inverse.id(), "signal"));
            assertEquals("FLOAT64", types.outputName(align.id(), "a"));
            assertEquals("FLOAT32", types.outputName(align.id(), "b"));
            assertEquals("FLOAT64", types.outputName(mix.id(), "signal"));
            assertEquals("FLOAT32", types.inputName(kalman.id(), 0));
            assertEquals("FLOAT64", types.outputName(kalman.id(), "signal"));
        }
    }

    @ParameterizedTest(name = "Kalman blocks keep FLOAT64 estimates on {0}")
    @MethodSource("io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRuntimeFixtures#cpuProviders")
    void kalmanBlocksKeepEstimatesBetweenAdjacentFloat32Values(String provider, @TempDir Path directory) {
        var graph = new Workflow();
        var source = graph.add(WorkflowCatalog.WORKFLOW_INPUT, 0, 0);
        var variances = Map.of("processVariance", "1", "measurementVariance", "2", "initialVariance", "1");
        var filter = graph.add(WorkflowCatalog.KALMAN_FILTER, 200, 0, variances);
        var smoother = graph.add(WorkflowCatalog.KALMAN_SMOOTHER, 200, 100, variances);
        graph.connect(source.id(), "value", filter.id(), 0);
        graph.connect(source.id(), "value", smoother.id(), 0);
        double base = 1 << 24;
        var configuration = RuntimeConfiguration.cpu(provider);
        for (var type : List.of(DataType.FLOAT32, DataType.FLOAT64)) {
            var samples = HostValue.fromNestedArray(type, new double[][]{{base}, {base + 2}, {base + 2}});
            var input = new WorkflowSignal.Samples(Set.of(), 16000, samples);
            var results = run(graph, directory, Map.of(source.id(), WorkflowRun.stream(input)), configuration);
            var filtered = results.get(filter.id()).samples().signal().hostSamples();
            var smoothed = results.get(smoother.id()).samples().signal().hostSamples();
            assertEquals(DataType.FLOAT64, filtered.descriptor().dataType());
            assertEquals(DataType.FLOAT64, smoothed.descriptor().dataType());
            assertArrayEquals(new double[]{base, base + 1, base + 1.5}, filtered.toDoubleArray());
            assertArrayEquals(new double[]{base + .625, base + 1.25, base + 1.5}, smoothed.toDoubleArray());
        }
    }

    @ParameterizedTest(name = "Mel Features preserves FLOAT32 and FLOAT64 on {0}")
    @MethodSource("io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRuntimeFixtures#cpuProviders")
    void melPreservesStftPrecisionInPowerAndLogPower(String provider, @TempDir Path directory) {
        var graph = new Workflow();
        var wav = graph.add(WorkflowCatalog.WAV, 0, 0);
        var cast = graph.add(WorkflowCatalog.CAST, 150, 0);
        var stft = graph.add(WorkflowCatalog.STFT, 300, 0, Map.of("windowSize", "256"));
        // Below the first nonzero FFT bin, the single mel band selects DC.
        var power = graph.add(WorkflowCatalog.MEL_FEATURES, 450, 0, Map.of("bands", "1", "upper", "1", "log", "Power"));
        var log = graph.add(WorkflowCatalog.MEL_FEATURES, 450, 80, Map.of("bands", "1", "upper", "1"));
        graph.connect(wav.id(), cast.id(), 0);
        graph.connect(cast.id(), "value", stft.id(), 0);
        graph.connect(stft.id(), "frames", power.id(), 0);
        graph.connect(stft.id(), "frames", log.id(), 0);
        double impulse = 1.00000001;
        var source = new WorkflowSignal.Samples(Set.of(), 8000, 1, new double[]{impulse});
        var configuration = RuntimeConfiguration.cpu(provider);
        for (var type : List.of(DataType.FLOAT32, DataType.FLOAT64)) {
            graph.update(cast.withParameters(Map.of("dtype", type.name())));
            var results = run(graph, directory, Map.of(wav.id(), WorkflowRun.stream(source)), configuration);
            var predicted = new WorkflowDTypes(graph, Map.of());
            var actual = new WorkflowDTypes(graph, results);
            for (var block : List.of(power, log)) {
                assertEquals(type.name(), predicted.inputName(block.id(), 0));
                assertEquals(type.name(), predicted.outputName(block.id(), "tensor"));
                assertEquals(type.name(), actual.inputName(block.id(), 0));
                assertEquals(type.name(), actual.outputName(block.id(), "tensor"));
            }
            // The impulse lands at the Hann window's peak in the first frame and at zero in the second.
            double sample = type == DataType.FLOAT32 ? (float) impulse : impulse;
            double expected = sample * sample;
            double tolerance = type == DataType.FLOAT32 ? 3e-6 : 1e-12;
            var energies = WorkflowModels.tensor(results.get(power.id()).value());
            var logs = WorkflowModels.tensor(results.get(log.id()).value());
            assertEquals(Shape.of(1, 2, 1), energies.descriptor().shape());
            assertArrayEquals(new double[]{expected, 0}, WorkflowSignal.amplitudes(energies), tolerance);
            assertArrayEquals(new double[]{Math.log(expected + 1e-12), Math.log(1e-12)}, WorkflowSignal.amplitudes(logs), tolerance);
        }
    }

    @Test void typedSamplesRequireNonemptyTimeByChannelData() {
        for (var shape : List.of(Shape.of(4), Shape.of(4, 1, 1), Shape.of(0, 2), Shape.of(1, 3))) {
            var value = HostValue.floats(shape, new float[Math.toIntExact(shape.elementCount())]);
            assertThrows(IllegalArgumentException.class, () -> new WorkflowSignal.Samples(Set.of(), 44100, value));
        }
    }

    @Test void monoWavAndReferenceMetricsUseTheirRealChannelAndSampleValues(@TempDir Path directory) throws Exception {
        var clip = new WorkflowSignal.Samples(Set.of(), 8000, 1, new double[]{-.5, .25, -.25, .5});
        Files.write(directory.resolve("mono.wav"), WorkflowSignal.encode(clip));
        var workflow = new Workflow();
        var source = workflow.add(WorkflowCatalog.WAV, 0, 0, Map.of("channels", "Mono"));
        workflow.update(source.withFile("mono.wav"));
        var gain = workflow.add(WorkflowCatalog.GAIN, 150, 0, Map.of("gainDb", "6.020599913279624"));
        var metrics = workflow.add(WorkflowCatalog.SIGNAL_METRICS, 300, 0);
        workflow.connect(source.id(), gain.id(), 0);
        workflow.connect(gain.id(), metrics.id(), 0);
        workflow.connect(source.id(), metrics.id(), 3);
        var output = run(workflow, directory, Map.of());
        assertEquals(Workflow.Type.MONO, workflow.outputType(source.id(), "signal"));
        assertArrayEquals(clip.samples(), output.get(source.id()).samples().signal().samples());
        var measured = (Figure.SignalMetrics) output.get(metrics.id()).figures().getFirst();
        assertTrue(measured.reference());
        var row = measured.rows().getFirst();
        assertEquals(0, row.dc(), 1e-12);
        assertEquals(2, row.clipped());
        assertEquals(0, row.snr(), 1e-12);
    }

    @Test void guitarExampleProducesTwoPlayableVersionsOfTheMonoInput() throws Exception {
        var result = run(Workflow.read(GUITAR_EXAMPLE), GUITAR_EXAMPLE.getParent(), Map.of());
        var input = result.get("guitar").samples().signal();
        var cabinet = result.get("play-cabinet").samples();
        var delay = result.get("play-delay").samples();
        assertEquals(1, input.channels());
        assertEquals(input.frames(), cabinet.signal().frames());
        assertEquals(input.frames() + 17_280, delay.signal().frames());
        assertTrue(cabinet.wav().length > 44);
        assertTrue(delay.wav().length > cabinet.wav().length);
        assertTrue(!Arrays.equals(result.get("guitar").samples().wav(), cabinet.wav()));
    }

    @Test void guitarEffectsKeepStereoChannelsIndependentAndEchoesDecay() throws Exception {
        var workflow = Workflow.read(GUITAR_EXAMPLE);
        var samples = new double[768 * 2];
        samples[0] = .5;
        var stereo = new WorkflowSignal.Samples(Set.of(), 32000, 2, samples);
        var result = run(workflow, GUITAR_EXAMPLE.getParent(), Map.of("guitar", WorkflowRun.stream(stereo)));
        var echoes = result.get("play-delay").samples().signal();
        var expected = new double[(stereo.frames() + 17_280) * 2];
        expected[0] = .31;
        expected[8_640 * 2] = .1254;
        expected[17_280 * 2] = .0646;
        assertEquals(2, echoes.channels());
        assertArrayEquals(expected, echoes.samples(), 1e-12);
        var cabinet = result.get("play-cabinet").samples().signal();
        assertEquals(2, cabinet.channels());
        assertEquals(stereo.frames(), cabinet.frames());
        var processed = cabinet.samples();
        for (int i = 1; i < processed.length; i += 2) assertEquals(0, processed[i], 1e-12);
    }

    private static Map<String, WorkflowRun.Node> example(String name) throws Exception {
        return run(Workflow.read(EXAMPLES.resolve(name + ".workflow.json")), EXAMPLES, Map.of());
    }

    private static Map<String, WorkflowRun.Node> run(Workflow workflow, Path base, Map<String, WorkflowRun.Node> cache) {
        return run(workflow, base, cache, RuntimeConfiguration.defaults());
    }

    private static Map<String, WorkflowRun.Node> run(Workflow workflow, Path base, Map<String, WorkflowRun.Node> cache,
                                                      RuntimeConfiguration configuration) {
        var nodes = WorkflowRun.evaluate(workflow.snapshot(), base, cache, configuration);
        nodes.forEach((id, node) -> assertNull(node.error(), id));
        return nodes;
    }
}
