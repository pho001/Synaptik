package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.extensions.workbench.ui.Figure.Plot;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.PoleZero;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.ValuesTable;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRun.Context;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRun.Node;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRun.SignalOutput;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.ContinuousSystem;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.DiscreteSystem;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.TensorValue;
import io.github.pho001.synaptik.signal.Lti;
import io.github.pho001.synaptik.signal.TransferFunction;
import io.github.pho001.synaptik.signal.Zpk;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Set;

import static io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowBasic.integer;
import static io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowBasic.number;
import static io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowParameters.matrix;
import static io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowParameters.numbers;
import static io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowParameters.vector;

final class WorkflowSystems {
    private WorkflowSystems() {}

    static Node define(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var options = block.parameters();
        boolean discrete = options.get("domain").equals("Discrete");
        double period = number(block, "period");
        var system = switch (options.get("representation")) {
            case "State space" -> {
                var a = matrix(options.get("a"));
                var b = matrix(options.get("b"));
                var c = matrix(options.get("c"));
                var d = matrix(options.get("d"));
                yield discrete ? new DiscreteSystem(new Lti.Discrete(a, b, c, d, period))
                        : new ContinuousSystem(new Lti.Continuous(a, b, c, d));
            }
            case "Transfer function" -> {
                var n = vector(numbers(options.get("numerator")));
                var d = vector(numbers(options.get("denominator")));
                yield discrete ? new DiscreteSystem(new TransferFunction.Discrete(n, d, period).toStateSpace())
                        : new ContinuousSystem(new TransferFunction.Continuous(n, d).toStateSpace());
            }
            case "ZPK" -> {
                var zero = roots(options.get("zeros"));
                var pole = roots(options.get("poles"));
                double gain = number(block, "gain");
                yield discrete ? new DiscreteSystem(new Zpk.Discrete(zero, pole, gain, period).toTransferFunction().toStateSpace())
                        : new ContinuousSystem(new Zpk.Continuous(zero, pole, gain).toTransferFunction().toStateSpace());
            }
            case "SOS" -> {
                var sos = numbers(options.get("sos").replace('|', ' '));
                yield discrete ? new DiscreteSystem(Zpk.Discrete.fromSos(sos, period).toTransferFunction().toStateSpace())
                        : new ContinuousSystem(Zpk.Continuous.fromSos(sos).toTransferFunction().toStateSpace());
            }
            default -> throw new IllegalStateException("Unknown LTI representation.");
        };
        var view = options.get("view");
        var figures = view.equals("State space") ? matrixTables(context, system) : converted(context, system, view);
        return new Node(system, null, figures, null);
    }

    static Node discretize(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        if (!(inputs.get(0) instanceof ContinuousSystem source))
            throw new IllegalArgumentException("Connect a continuous LTI model.");
        double period = number(block, "period");
        var method = block.parameters().get("method");
        if ((method.equals("Matched pole-zero") || method.equals("Least squares"))
                && (size(source.model().b(), 1) != 1 || size(source.model().c(), 0) != 1))
            throw new IllegalArgumentException("This method requires one input and one output.");
        var model = switch (method) {
            case "Matched pole-zero" -> continuousRoots(context, source.model().toTransferFunction())
                    .discretizeMatched(period).toTransferFunction().toStateSpace();
            case "Least squares" -> continuousRoots(context, source.model().toTransferFunction())
                    .discretizeLeastSquares(period).toStateSpace();
            default -> source.model().discretize(period, Lti.Discretization.valueOf(method), number(block, "alpha"));
        };
        var evaluated = context.execution().compute(List.of(model.a(), model.b(), model.c(), model.d()), Map.of());
        for (var value : evaluated)
            if (Arrays.stream(value.toDoubleArray()).anyMatch(x -> !Double.isFinite(x)))
                throw new IllegalArgumentException("The selected discretization produced nonfinite coefficients.");
        var output = new DiscreteSystem(model);
        return new Node(output, null, matrixTables(context, output), null);
    }

    static Node response(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var system = inputs.get(0);
        int in = integer(block, "input"), out = integer(block, "output");
        int length = integer(block, "samples");
        var figures = new ArrayList<Figure>();
        double period;
        Tensor time, impulse, step;
        TransferFunction.Discrete discreteTf = null;
        TransferFunction.Continuous continuousTf = null;
        double feedthrough = 0;
        if (system instanceof ContinuousSystem continuous) {
            var model = continuous.model();
            period = number(block, "period");
            var response = model.impulseResponse(length, period, in);
            time = response.time();
            impulse = response.output().select(1, out);
            step = model.stepResponse(length, period, in).output().select(1, out);
            continuousTf = model.toTransferFunction(in, out);
            feedthrough = context.execution().compute(response.feedthrough().select(0, out), Map.of()).toDoubleArray()[0];
        } else {
            var model = ((DiscreteSystem) system).model();
            period = model.samplePeriod();
            var response = model.impulseResponse(length, in);
            time = response.time();
            impulse = response.output().select(1, out);
            step = model.stepResponse(length, in).output().select(1, out);
            discreteTf = model.toTransferFunction(in, out);
        }
        var values = context.execution().compute(List.of(time, impulse, step), Map.of());
        var impulseSignal = new WorkflowSignal.Samples(Set.of(), sampleRate(period), 1, values.get(1).toDoubleArray());
        var stepSignal = new WorkflowSignal.Samples(Set.of(), sampleRate(period), 1, values.get(2).toDoubleArray());
        switch (block.parameters().get("view")) {
            case "Time responses" -> {
                var t = values.getFirst().toDoubleArray();
                figures.add(new Plot("Impulse response", t, impulseSignal.samples(), "Time (s)", "Amplitude"));
                if (feedthrough != 0) figures.add(new ValuesTable("Dirac feedthrough", List.of("Weight"),
                        List.of(List.of(WorkflowBasic.format(feedthrough)))));
                figures.add(new Plot("Step response", t, stepSignal.samples(), "Time (s)", "Amplitude"));
            }
            case "Bode" -> figures.addAll(bode(block, context, continuousTf, discreteTf));
            case "Pole–zero" -> figures.add(rootsPlot(context, continuousTf, discreteTf));
            default -> throw new IllegalStateException("Unknown view.");
        }
        return new Node(null, null, figures, null, Map.of(
                "impulse", new SignalOutput(impulseSignal, null), "step", new SignalOutput(stepSignal, null)));
    }

    static Node simulate(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var source = inputs.signal(1);
        var value = inputs.get(0);
        var model = value instanceof ContinuousSystem continuous ? continuous.model().discretize(1.0 / source.sampleRate())
                : ((DiscreteSystem) value).model();
        if (sampleRate(model.samplePeriod()) != source.sampleRate())
            throw new IllegalArgumentException("Use Resample to match the discrete model's sample rate.");
        var input = source.input();
        var initial = numbers(block.parameters().get("initial"));
        var bindings = new java.util.HashMap<>(source.bind(input));
        Tensor state = initial.length == 0 ? null : vector(initial);
        if (inputs.get(2) != null) {
            var supplied = ((TensorValue) inputs.get(2)).tensor();
            state = Tensor.input(supplied.descriptor());
            bindings.put(state, supplied);
        }
        var response = state == null ? model.simulate(input) : model.simulate(input, state);
        var output = response.output();
        int channels = size(output, 1);
        int selected = integer(block, "output");
        if (selected > 0) {
            output = output.select(1, selected - 1).expandDims(1);
            channels = 1;
        }
        if (channels > 2) throw new IllegalArgumentException("Select one output channel for a model with more than two outputs.");
        var values = context.execution().compute(List.of(output, response.states(), response.finalState()), bindings);
        var signal = new WorkflowSignal.Samples(source.sources(), source.sampleRate(), channels, values.getFirst().toDoubleArray());
        var primary = new SignalOutput(signal, null);
        var waveforms = WorkflowSignal.waveforms(signal);
        return Node.withPreviews("signal", Map.of("signal", primary, "states", new TensorValue(values.get(1)), "final", new TensorValue(values.get(2))),
                waveforms, Map.of("signal", waveforms));
    }

    static Node place(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var source = inputs.get(0);
        var matrices = matrices(source);
        var a = matrices.get(0);
        var b = matrices.get(1);
        var c = matrices.get(2);
        var d = matrices.get(3);
        var values = context.execution().compute(List.of(a, b), Map.of());
        var result = Lti.placePoles(rows(a, values.getFirst().toDoubleArray()), rows(b, values.getLast().toDoubleArray()),
                roots(block.parameters().get("poles")), Lti.PoleMethod.valueOf(block.parameters().get("method")));
        var gain = result.gain();
        var updatedA = a.sub(b.matmul(gain));
        var updatedC = c.sub(d.matmul(gain));
        WorkflowValue closed = source instanceof DiscreteSystem discrete
                ? new DiscreteSystem(new Lti.Discrete(updatedA, b, updatedC, d, discrete.model().samplePeriod()))
                : new ContinuousSystem(new Lti.Continuous(updatedA, b, updatedC, d));
        var k = context.execution().compute(gain, Map.of());
        var poles = new PoleZero("Closed-loop poles", List.of(), result.computedPoles(), closed instanceof DiscreteSystem);
        var gainTable = table("Feedback gain K", rows(gain, k.toDoubleArray()));
        return Node.withPreviews("model", Map.of("model", closed, "gain", new TensorValue(k)), List.of(poles, gainTable),
                Map.of("model", List.of(poles), "gain", List.of(gainTable)));
    }

    private static List<Figure> converted(Context context, WorkflowValue system, String view) {
        boolean discrete = system instanceof DiscreteSystem;
        var continuousTf = discrete ? null : ((ContinuousSystem) system).model().toTransferFunction();
        var discreteTf = discrete ? ((DiscreteSystem) system).model().toTransferFunction() : null;
        var coefficients = context.execution().compute(List.of(discrete ? discreteTf.numerator() : continuousTf.numerator(),
                discrete ? discreteTf.denominator() : continuousTf.denominator()), Map.of());
        var n = coefficients.getFirst().toDoubleArray();
        var d = coefficients.getLast().toDoubleArray();
        if (view.equals("Transfer function")) return List.of(new ValuesTable("Transfer function", List.of("Polynomial", "Coefficients"),
                List.of(List.of("Numerator", Arrays.toString(n)), List.of("Denominator", Arrays.toString(d)))));
        var zpkD = discrete ? Zpk.Discrete.fromTransferFunction(n, d, discreteTf.samplePeriod()) : null;
        var zpkC = discrete ? null : Zpk.Continuous.fromTransferFunction(n, d);
        if (view.equals("ZPK")) return List.of(new PoleZero("Zeros and poles", discrete ? zpkD.zeros() : zpkC.zeros(),
                        discrete ? zpkD.poles() : zpkC.poles(), discrete),
                new ValuesTable("Gain", List.of("Value"), List.of(List.of(WorkflowBasic.format(discrete ? zpkD.gain() : zpkC.gain())))));
        var sos = discrete ? zpkD.toSos() : zpkC.toSos();
        return List.of(table("Second-order sections", rows(sos, context.execution().compute(sos, Map.of()).toDoubleArray())));
    }

    private static List<Figure> bode(Workflow.Block block, Context context, TransferFunction.Continuous continuous,
                                     TransferFunction.Discrete discrete) {
        double low = number(block, "lowerHz");
        double high = discrete == null ? number(block, "upperHz") : Math.min(number(block, "upperHz"), .5 / discrete.samplePeriod());
        if (high <= low) throw new IllegalArgumentException("Use an upper frequency above the lower bound and within Nyquist.");
        var axis = Tensor.iota(Shape.of(256), 0, DataType.INT64).cast(DataType.FLOAT64).mul(Math.log(high / low) / 255).exp().mul(low);
        var response = discrete == null ? continuous.frequencyResponse(axis) : discrete.frequencyResponse(axis);
        var gain = response.magnitude().maximum(1e-14).log().mul(20 / Math.log(10));
        var plots = new ArrayList<>(List.of(axis, gain, response.unwrappedPhaseDegrees()));
        if (discrete != null) plots.add(discrete.groupDelay(axis));
        var result = context.execution().compute(plots, Map.of());
        var hz = result.getFirst().toDoubleArray();
        var phase = result.get(2).toDoubleArray();
        var delay = discrete == null ? new double[hz.length] : result.get(3).toDoubleArray();
        if (discrete == null) {
            for (int i = 0; i < delay.length; i++) {
                int left = Math.max(0, i - 1), right = Math.min(delay.length - 1, i + 1);
                delay[i] = -1000 * (phase[right] - phase[left]) / (360 * (hz[right] - hz[left]));
            }
        }
        return List.of(logPlot("Bode magnitude", hz, result.get(1).toDoubleArray(), "Gain (dB)"),
                logPlot("Bode phase", hz, phase, "Phase (°)"), logPlot("Group delay", hz, delay, discrete == null ? "Delay (ms)" : "Delay (samples)"));
    }

    private static Plot logPlot(String title, double[] x, double[] y, String label) {
        return new Plot(title, x, y, "Frequency (Hz)", label, new int[0], true);
    }

    private static PoleZero rootsPlot(Context context, TransferFunction.Continuous continuous, TransferFunction.Discrete discrete) {
        if (discrete == null) {
            var roots = continuousRoots(context, continuous);
            return new PoleZero("Zeros and poles", roots.zeros(), roots.poles(), false);
        }
        var coefficients = context.execution().compute(List.of(discrete.numerator(), discrete.denominator()), Map.of());
        var roots = Zpk.Discrete.fromTransferFunction(coefficients.getFirst().toDoubleArray(), coefficients.getLast().toDoubleArray(),
                discrete.samplePeriod());
        return new PoleZero("Zeros and poles", roots.zeros(), roots.poles(), true);
    }

    private static Zpk.Continuous continuousRoots(Context context, TransferFunction.Continuous tf) {
        var values = context.execution().compute(List.of(tf.numerator(), tf.denominator()), Map.of());
        return Zpk.Continuous.fromTransferFunction(values.getFirst().toDoubleArray(), values.getLast().toDoubleArray());
    }

    private static List<Tensor> matrices(WorkflowValue system) {
        if (system instanceof ContinuousSystem continuous) {
            var model = continuous.model();
            return List.of(model.a(), model.b(), model.c(), model.d());
        }
        var model = ((DiscreteSystem) system).model();
        return List.of(model.a(), model.b(), model.c(), model.d());
    }

    private static List<Figure> matrixTables(Context context, WorkflowValue system) {
        var matrices = matrices(system);
        var values = context.execution().compute(matrices, Map.of());
        var figures = new ArrayList<Figure>();
        for (int i = 0; i < matrices.size(); i++)
            figures.add(table(Character.toString('A' + i), rows(matrices.get(i), values.get(i).toDoubleArray())));
        return figures;
    }

    private static double[][] rows(Tensor matrix, double[] data) {
        int rows = size(matrix, 0), columns = size(matrix, 1);
        var output = new double[rows][columns];
        for (int i = 0; i < rows; i++) System.arraycopy(data, i * columns, output[i], 0, columns);
        return output;
    }

    private static ValuesTable table(String name, double[][] values) {
        var result = new ArrayList<List<String>>();
        for (var row : values) result.add(List.of(Arrays.toString(row)));
        return new ValuesTable(name, List.of("Rows"), result);
    }

    private static int size(Tensor tensor, int axis) {
        return Math.toIntExact(tensor.descriptor().shape().dimension(axis).staticSize().orElseThrow());
    }

    private static float sampleRate(double period) {
        return (float) (1.0 / period);
    }

    private static List<Zpk.Root> roots(String text) {
        if (text.isBlank()) return List.of();
        return Arrays.stream(text.split("\\|")).map(value -> {
            var parts = numbers(value);
            if (parts.length < 1 || parts.length > 2) throw new IllegalArgumentException("Use one real value or a real/imaginary pair per root.");
            return new Zpk.Root(parts[0], parts.length == 1 ? 0 : parts[1]);
        }).toList();
    }
}
