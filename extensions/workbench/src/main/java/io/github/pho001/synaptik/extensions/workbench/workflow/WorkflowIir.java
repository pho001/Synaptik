package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.extensions.workbench.ui.Figure.Plot;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowCatalog.Choice;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowCatalog.Parameter;
import io.github.pho001.synaptik.signal.Fourier;
import io.github.pho001.synaptik.signal.Iir;
import io.github.pho001.synaptik.signal.IirDesign.Band;
import io.github.pho001.synaptik.signal.IirDesign;
import io.github.pho001.synaptik.signal.SignalBoundary;
import io.github.pho001.synaptik.signal.TransferFunction;
import io.github.pho001.synaptik.signal.Waveforms;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.stream.IntStream;

final class WorkflowIir {
    private enum Family { BUTTERWORTH, CHEBYSHEV_I, CHEBYSHEV_II, ELLIPTIC, BESSEL }

    static final List<Parameter> PARAMETERS = List.of(
            Parameter.choice("mode", "Filter type", "LOW_PASS",
                    Arrays.stream(Band.values()).map(band -> new Choice(band.name(), label(band))).toList()),
            Parameter.choice("family", "Design family", "BUTTERWORTH", List.of(
                    new Choice("BUTTERWORTH", "Butterworth"), new Choice("CHEBYSHEV_I", "Chebyshev I"),
                    new Choice("CHEBYSHEV_II", "Chebyshev II"), new Choice("ELLIPTIC", "Elliptic"), new Choice("BESSEL", "Bessel"))),
            Parameter.select("phase", "Phase", "Causal", "Zero phase"),
            Parameter.integer("order", "Order", 4, 1, 32),
            Parameter.decimal("cutoffHz", "Cutoff / lower edge (Hz)", 900, Math.nextUp(0.0), 10),
            Parameter.decimal("upperHz", "Upper edge (Hz)", 1100, Math.nextUp(0.0), 10)
                    .when(options -> twoEdges(band(options))),
            Parameter.decimal("rippleDb", "Passband ripple (dB)", 1, Math.nextUp(0.0), 0.1)
                    .when(options -> family(options) == Family.CHEBYSHEV_I || family(options) == Family.ELLIPTIC),
            Parameter.decimal("attenuationDb", "Stopband attenuation (dB)", 40, Math.nextUp(0.0), 1)
                    .when(options -> family(options) == Family.CHEBYSHEV_II || family(options) == Family.ELLIPTIC));

    private WorkflowIir() {}

    static String summary(Workflow.Block block) { return label(band(block.parameters())); }

    private static String label(Band band) {
        return switch (band) {
            case LOW_PASS -> "Low-pass";
            case HIGH_PASS -> "High-pass";
            case BAND_PASS -> "Band-pass";
            case BAND_STOP -> "Band-stop";
        };
    }

    private static Band band(Map<String, String> options) { return Band.valueOf(options.get("mode")); }

    private static Family family(Map<String, String> options) { return Family.valueOf(options.get("family")); }

    private static boolean twoEdges(Band band) { return band == Band.BAND_PASS || band == Band.BAND_STOP; }

    static void validate(Map<String, String> options) {
        if (twoEdges(band(options)) && Double.parseDouble(options.get("upperHz")) <= Double.parseDouble(options.get("cutoffHz")))
            throw new IllegalArgumentException("The upper band edge must exceed the lower band edge.");
        if (family(options) == Family.ELLIPTIC
                && Double.parseDouble(options.get("attenuationDb")) <= Double.parseDouble(options.get("rippleDb")))
            throw new IllegalArgumentException("Stopband attenuation must exceed passband ripple.");
    }

    static WorkflowRun.Node run(Workflow.Block block, WorkflowRun.Context context, WorkflowRun.Inputs inputs) {
        var source = inputs.signal(0);
        var options = block.parameters();
        double sampleRate = source.sampleRate();
        boolean zeroPhase = options.get("phase").equals("Zero phase");
        var sections = sections(options, sampleRate);
        var input = source.input();
        var filtered = apply(input, sections, zeroPhase);

        int impulseSamples = 512;
        int center = zeroPhase ? impulseSamples / 2 : 0;
        var impulse = apply(Waveforms.unitImpulse(Shape.of(impulseSamples), DataType.FLOAT64, center), sections, zeroPhase);
        var frequency = Fourier.rfftfreq(2048, 1 / sampleRate);
        var gainDb = magnitude(sections, frequency, sampleRate).maximum(1e-8).log().mul((zeroPhase ? 40 : 20) / Math.log(10));
        var values = context.execution().compute(List.of(filtered, impulse, frequency, gainDb), source.bind(input));
        var result = source.withValues(values.getFirst());
        var time = IntStream.range(0, impulseSamples).mapToDouble(i -> 1000 * (i - center) / sampleRate).toArray();
        return new WorkflowRun.Node(new WorkflowRun.SignalOutput(result, null), null,
                List.of(new Plot("Impulse response", time, values.get(1).toDoubleArray(), "Time (ms)", "Amplitude"),
                        new Plot("Frequency response", values.get(2).toDoubleArray(), values.get(3).toDoubleArray(),
                                "Frequency (Hz)", "Gain (dB)")), null);
    }

    static Tensor sections(Map<String, String> options, double sampleRate) {
        validate(options);
        var band = band(options);
        int order = Integer.parseInt(options.get("order"));
        double cutoff = Double.parseDouble(options.get("cutoffHz"));
        double[] edges = twoEdges(band) ? new double[]{cutoff, Double.parseDouble(options.get("upperHz"))}
                : new double[]{cutoff};
        double ripple = Double.parseDouble(options.get("rippleDb"));
        double attenuation = Double.parseDouble(options.get("attenuationDb"));
        var prototype = switch (family(options)) {
            case BUTTERWORTH -> IirDesign.butterworthPrototype(order);
            case CHEBYSHEV_I -> IirDesign.chebyshev1Prototype(order, ripple);
            case CHEBYSHEV_II -> IirDesign.chebyshev2Prototype(order, attenuation);
            case ELLIPTIC -> IirDesign.ellipticPrototype(order, ripple, attenuation);
            case BESSEL -> IirDesign.besselPrototype(order, IirDesign.BesselNormalization.MAGNITUDE);
        };
        return IirDesign.digital(prototype, band, sampleRate, edges).toSos();
    }

    static Tensor magnitude(Tensor sections, Tensor frequency, double sampleRate) {
        var magnitude = Tensor.scalar(ScalarValue.float64(1));
        long count = sections.descriptor().shape().dimension(0).staticSize().orElseThrow();
        for (long i = 0; i < count; i++) {
            var row = sections.select(0, i);
            var section = new TransferFunction.Discrete(row.sliceAxis(0, 0, 3), row.sliceAxis(0, 3, 6), 1 / sampleRate);
            magnitude = magnitude.mul(section.frequencyResponse(frequency).magnitude());
        }
        return magnitude;
    }

    static Tensor apply(Tensor input, Tensor sections, boolean zeroPhase) {
        sections = sections.cast(input.descriptor().dataType());
        if (!zeroPhase) return Iir.sosFilter(input, sections, 0);
        long length = input.descriptor().shape().dimension(0).staticSize().orElseThrow();
        long count = sections.descriptor().shape().dimension(0).staticSize().orElseThrow();
        return Iir.sosFilterZeroPhase(input, sections, 0, SignalBoundary.ANTISYMMETRIC_REFLECT, Math.min(length - 1, 6 * count));
    }
}
