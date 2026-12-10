package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.Plot;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.ValuesTable;
import io.github.pho001.synaptik.extensions.workbench.ui.Figures;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRun.Context;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRun.Node;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRun.SignalOutput;
import io.github.pho001.synaptik.signal.Peaks;
import io.github.pho001.synaptik.signal.Signal;
import io.github.pho001.synaptik.signal.SignalProcessing;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.stream.IntStream;

final class WorkflowBasic {
    private WorkflowBasic() {}

    static Node normalize(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var source = inputs.signal(0);
        var input = source.input();
        var measure = block.parameters().get("measure").equals("Peak") ? input.abs().max(0) : rms(input, 0);
        if (block.parameters().get("channels").equals("Linked")) measure = measure.max();
        var result = input.div(nonzeroScale(measure)).mul(WorkflowSignal.scalar(input, number(block, "target")));
        return evaluated(context, source, input, result);
    }

    static Tensor rms(Tensor input, int axis) {
        // Scale first so squaring does not overflow or erase small nonzero samples.
        var scale = nonzeroScale(input.abs().max(axis, true));
        var scaled = input.div(scale);
        return scaled.mul(scaled).mean(axis, true).sqrt().mul(scale).squeeze(axis);
    }

    private static Tensor nonzeroScale(Tensor scale) {
        if (scale.descriptor().dataType() == DataType.FLOAT64) return scale.maximum(Double.MIN_NORMAL);
        var type = scale.descriptor().dataType();
        return Tensor.where(scale.equalTo(Tensor.scalar(ScalarValue.zero(type))), Tensor.scalar(ScalarValue.one(type)), scale);
    }

    static Node trim(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var source = inputs.signal(0);
        int start = sampleCount(block, "start", source.sampleRate());
        int length = sampleCount(block, "length", source.sampleRate());
        int before = sampleCount(block, "before", source.sampleRate());
        int after = sampleCount(block, "after", source.sampleRate());
        if (length == 0 && number(block, "length") == 0) length = source.frames() - start;
        if (start >= source.frames() || length < 1 || start + (long) length > source.frames())
            throw new IllegalArgumentException("The selected interval must contain samples from the input.");
        if (before + (long) length + after > WorkflowSignal.maxAudioFrames(source.channels()))
            throw new IllegalArgumentException("The padded result is too long.");
        var input = source.input();
        var result = input.sliceAxis(0, start, start + length).pad(new long[]{before, 0}, new long[]{after, 0}, ScalarValue.zero(input.descriptor().dataType()));
        return evaluated(context, source, input, result);
    }

    private static int sampleCount(Workflow.Block block, String key, float rate) {
        double value = number(block, key);
        if (block.parameters().get("unit").equals("Milliseconds")) value *= rate / 1000.0;
        else if (value != Math.rint(value)) throw new IllegalArgumentException("Sample counts must be whole numbers.");
        if (value > Integer.MAX_VALUE) throw new IllegalArgumentException("Sample count is too large.");
        return (int) Math.round(value);
    }

    static Node mapChannels(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var source = inputs.signal(0);
        var input = source.input();
        var mode = block.parameters().get("mode");
        int required = mode.equals("Duplicate mono") ? 1 : mode.equals("Left") ? source.channels() : 2;
        if (source.channels() != required)
            throw new IllegalArgumentException("This channel map requires " + (required == 1 ? "mono" : "stereo") + " input.");
        var left = input.select(1, 0);
        var result = switch (mode) {
            case "Left" -> left.expandDims(1);
            case "Right" -> input.sliceAxis(1, 1, 2);
            case "Swap" -> input.flip(1);
            case "Weighted mono" -> left.mul(WorkflowSignal.scalar(input, number(block, "left")))
                    .add(input.select(1, 1).mul(WorkflowSignal.scalar(input, number(block, "right")))).expandDims(1);
            case "Duplicate mono" -> Tensor.concat(1, input, input);
            default -> throw new IllegalStateException(mode);
        };
        return evaluated(context, source, input, result);
    }

    static Node envelope(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var source = inputs.signal(0);
        var input = source.input();
        var analytic = Signal.hilbert(input, 0);
        var output = analytic.mul(analytic).sum(-1).sqrt();
        var signal = source.withValues(context.execution().compute(output, source.bind(input)));
        return new Node(new SignalOutput(signal, null), null, WorkflowSignal.waveforms(signal), null);
    }

    static Node detrend(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var source = inputs.signal(0);
        var input = source.input();
        var trend = SignalProcessing.Trend.valueOf(block.parameters().get("trend").toUpperCase(Locale.ROOT));
        return evaluated(context, source, input, SignalProcessing.detrend(input, 0, trend));
    }

    static Node segment(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var source = inputs.signal(0);
        int size = integer(block, "length"), overlap = integer(block, "overlap");
        if (overlap >= size || size > source.frames())
            throw new IllegalArgumentException("Use an overlap smaller than the frame and a frame no longer than the signal.");
        int hop = size - overlap;
        int frames = 1 + (source.frames() - size) / hop;
        if ((long) frames * size * source.channels() > 8_388_608)
            throw new IllegalArgumentException("Reduce overlap or trim the input to keep the framed tensor within 64 MiB.");
        var input = source.input();
        var starts = Tensor.iota(Shape.of(frames), 0, DataType.INT64).mul(ScalarValue.int64(hop)).expandDims(1);
        var offsets = Tensor.iota(Shape.of(size), 0, DataType.INT64);
        var value = context.execution().compute(input.gather(starts.add(offsets), 0), source.bind(input));
        return new Node(new WorkflowValue.TensorValue(value), null, List.of(), null);
    }

    static Node peaks(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var signal = inputs.signal(0);
        var input = signal.input();
        var options = new Peaks.Options(integer(block, "distance"), number(block, "prominence"), number(block, "width"));
        var result = Peaks.findPeaks(input.select(1, 0), new Peaks.Criteria(options,
                new Peaks.Bounds(number(block, "height"), Double.POSITIVE_INFINITY), null, null, null, null, 0));
        List<HostValue> values;
        if (signal.frames() < 3) {
            var empty = HostValue.doubles(Shape.of(0));
            values = List.of(HostValue.longs(Shape.of(0)), empty, empty, empty);
        } else {
            try (var find = context.execution().function(result.indices(), result.heights(), result.prominences(), result.widths())
                    .inputs(input).compilePolymorphic()) {
                values = find.run(List.of(signal.hostSamples()));
            }
        }
        var indices = values.get(0).toLongArray();
        var heights = values.get(1).toDoubleArray();
        var prominences = values.get(2).toDoubleArray();
        var widths = values.get(3).toDoubleArray();
        var events = new WorkflowValue.PeakEvents(signal.sampleRate(), values.get(0), values.get(1), values.get(2), values.get(3));
        int preview = Math.min(signal.frames(), 65536);
        var x = IntStream.range(0, preview).mapToDouble(i -> i * 1000.0 / signal.sampleRate()).toArray();
        var marks = Arrays.stream(indices).filter(index -> index < preview).mapToInt(Math::toIntExact).toArray();
        var plot = new Plot("Detected peaks", x, Arrays.copyOf(signal.samples(), preview), "Time (ms)", "Amplitude", marks, false);
        var rows = IntStream.range(0, Math.min(100, indices.length)).mapToObj(i -> List.of(Long.toString(indices[i]),
                format(heights[i]), format(prominences[i]), format(widths[i]))).toList();
        var table = new ValuesTable("Peaks · " + indices.length, List.of("Sample", "Height", "Prominence", "Width"), rows);
        return new Node(events, null, List.of(plot, table), null);
    }

    static Node evaluated(Context context, WorkflowSignal.Samples source, Tensor input, Tensor output) {
        return WorkflowRun.stream(source.withValues(context.execution().compute(output, source.bind(input))));
    }

    static int integer(Workflow.Block block, String key) { return Integer.parseInt(block.parameters().get(key)); }
    static double number(Workflow.Block block, String key) { return Double.parseDouble(block.parameters().get(key)); }
    static String format(double value) { return Figures.number(value); }
}
