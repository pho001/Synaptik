package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import java.text.Normalizer;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Random;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;
import java.util.function.Function;

/** Autoregressive generation through the ordinary batched inference signature. */
final class TextGeneration {
    enum Selection { SAMPLE, GREEDY }
    record Settings(String prefix, int samples, int maxCharacters, Selection selection, double temperature, long seed) {}
    record Sample(String text, boolean ended) {}

    private final TensorDescriptor input;
    private final List<Integer> vocabulary;
    private final Settings settings;
    private final int batch, context, classes;
    private final int[] initial;
    private final String prefix;

    TextGeneration(List<TensorDescriptor> inputs, List<Integer> characters, Settings settings) {
        if (inputs.size() != 1) throw new IllegalArgumentException("Text generation requires one input of token IDs.");
        input = inputs.getFirst();
        if (!input.shape().isFullyStatic() || input.shape().rank() != 2
                || input.dataType() != DataType.INT32 && input.dataType() != DataType.INT64)
            throw new IllegalArgumentException("Text generation requires a concrete INT32 or INT64 [batch, context] input. Model: " + input);
        long[] dims = input.shape().toLongArray();
        if (dims[0] <= 0 || dims[1] <= 0 || input.shape().elementCount() > 4_194_304)
            throw new IllegalArgumentException("Model batch and context must be positive and fit the interactive input size.");
        batch = Math.toIntExact(dims[0]); context = Math.toIntExact(dims[1]);
        vocabulary = List.copyOf(characters);
        classes = vocabulary.size() + TextSequences.FIRST_CHARACTER_ID;
        if ((long) batch * classes > 4_194_304) throw new IllegalArgumentException("Model batch and vocabulary exceed the interactive output size.");
        if (settings.samples() < 1 || settings.samples() > 256 || settings.maxCharacters() < 1 || settings.maxCharacters() > 512)
            throw new IllegalArgumentException("Use 1–256 samples and 1–512 new characters per sample.");
        if (!Double.isFinite(settings.temperature()) || settings.temperature() <= 0)
            throw new IllegalArgumentException("Temperature must be positive and finite.");
        this.settings = settings;
        prefix = Normalizer.normalize(settings.prefix(), Normalizer.Form.NFC);
        var ids = new HashMap<Integer, Integer>();
        for (int i = 0; i < vocabulary.size(); i++) ids.put(vocabulary.get(i), i + TextSequences.FIRST_CHARACTER_ID);
        int[] codePoints = prefix.codePoints().toArray();
        initial = new int[context];
        for (int i = 0; i < codePoints.length; i++) {
            Integer id = ids.get(codePoints[i]);
            if (id == null) throw new IllegalArgumentException("Prefix character is missing from the vocabulary: " + TextSequences.symbol(codePoints[i]));
            int position = context - codePoints.length + i;
            if (position >= 0) initial[position] = id;
        }
    }

    int batch() { return batch; }
    HostValue example() { return value(contexts()); }

    List<Sample> generate(Function<HostValue, HostValue> predict, BooleanSupplier cancelled, Consumer<String> progress) {
        var random = new Random(settings.seed());
        var result = new ArrayList<Sample>();
        while (result.size() < settings.samples()) {
            int count = Math.min(batch, settings.samples() - result.size());
            int[] contexts = contexts();
            boolean[] complete = new boolean[count];
            var text = new ArrayList<StringBuilder>(count);
            for (int i = 0; i < count; i++) text.add(new StringBuilder(prefix));
            int remaining = count;
            for (int step = 0; step < settings.maxCharacters() && remaining > 0; step++) {
                ExperimentData.check(cancelled);
                progress.accept("Samples " + (result.size() + 1) + "–" + (result.size() + count) + " of "
                        + settings.samples() + " · character " + (step + 1) + "/" + settings.maxCharacters());
                double[] logits = logits(predict.apply(value(contexts)));
                for (int row = 0; row < count; row++) {
                    if (complete[row]) continue;
                    int id = select(logits, row * classes, random);
                    int character = vocabulary.get(id - TextSequences.FIRST_CHARACTER_ID);
                    if (character == TextSequences.END_OF_WORD) {
                        complete[row] = true;
                        remaining--;
                    } else {
                        text.get(row).appendCodePoint(character);
                        int offset = row * context;
                        System.arraycopy(contexts, offset + 1, contexts, offset, context - 1);
                        contexts[offset + context - 1] = id;
                    }
                }
            }
            for (int row = 0; row < count; row++) result.add(new Sample(text.get(row).toString(), complete[row]));
        }
        return List.copyOf(result);
    }

    private int[] contexts() {
        int[] values = new int[batch * context];
        for (int row = 0; row < batch; row++) System.arraycopy(initial, 0, values, row * context, context);
        return values;
    }

    private HostValue value(int[] ids) {
        if (input.dataType() == DataType.INT32) return HostValue.ints(input.shape(), ids);
        long[] longs = new long[ids.length];
        for (int i = 0; i < ids.length; i++) longs[i] = ids[i];
        return HostValue.longs(input.shape(), longs);
    }

    void checkOutput(TensorDescriptor descriptor) {
        var shape = descriptor.shape();
        if (!descriptor.dataType().isFloating() || !shape.isFullyStatic() || shape.rank() != 2 || shape.toLongArray()[0] != batch)
            throw new IllegalArgumentException("Text generation needs floating-point logits [" + batch + ", " + classes
                    + "] on output 0. Model output: " + descriptor);
        long outputs = shape.toLongArray()[1];
        if (outputs != classes)
            throw new IllegalArgumentException("Model output 0 has " + outputs + " classes. The selected vocabulary defines " + classes
                    + " IDs. Use a matching model and training vocabulary.");
    }

    private double[] logits(HostValue value) {
        var descriptor = value.descriptor();
        checkOutput(descriptor);
        var type = descriptor.dataType();
        var data = value.data();
        int width = type.bitWidth() / Byte.SIZE;
        double[] scores = new double[batch * classes];
        for (int i = 0; i < scores.length; i++) scores[i] = TensorValues.floatingValue(data, type, (long) i * width);
        return scores;
    }

    private int select(double[] logits, int offset, Random random) {
        int first = TextSequences.FIRST_CHARACTER_ID;
        int best = first;
        for (int id = first; id < classes; id++) {
            if (!Double.isFinite(logits[offset + id])) throw new IllegalArgumentException("Model returned a non-finite character score.");
            if (logits[offset + id] > logits[offset + best]) best = id;
        }
        if (settings.selection() == Selection.GREEDY) return best;
        double maximum = logits[offset + best], total = 0;
        for (int id = first; id < classes; id++) total += Math.exp((logits[offset + id] - maximum) / settings.temperature());
        double threshold = random.nextDouble() * total;
        for (int id = first; id < classes; id++) {
            threshold -= Math.exp((logits[offset + id] - maximum) / settings.temperature());
            if (threshold < 0) return id;
        }
        return best;
    }
}
