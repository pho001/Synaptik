package io.github.pho001.synaptik.examples;

import io.github.pho001.synaptik.data.text.WhitespaceTokenizer;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.TreeSet;

/** One continuous token stream; each adjacent-token transition is trained exactly once per epoch. */
final class LanguageModelData {
    private LanguageModelData() {}

    record Windows(List<List<HostValue>> rows, int sequences, long transitions) {}

    static WhitespaceTokenizer fit(String text) {
        if (text.isBlank()) throw new IllegalArgumentException("Empty training corpus");
        var vocabulary = new TreeSet<>(Arrays.asList(text.strip().split("\\p{javaWhitespace}+")));
        return WhitespaceTokenizer.of(List.copyOf(vocabulary));
    }

    static Windows windows(String text, WhitespaceTokenizer tokenizer, int length, int batchSize) {
        if (length < 1 || batchSize < 1) throw new IllegalArgumentException("Positive sequence length and batch size required");
        long[] stream = tokenizer.encode(text);
        if (stream.length < 2) throw new IllegalArgumentException("Corpus needs at least two tokens");
        int transitions = stream.length - 1;
        int sequences = Math.ceilDiv(transitions, length);
        int paddedSequences = Math.multiplyExact(Math.ceilDiv(sequences, batchSize), batchSize);
        var rows = new ArrayList<List<HostValue>>(paddedSequences);
        Shape shape = Shape.of(length);
        for (int row = 0; row < paddedSequences; row++) {
            long[] inputs = new long[length], targets = new long[length];
            boolean[] valid = new boolean[length];
            long start = (long) row * length;
            int count = (int) Math.min(length, Math.max(0L, transitions - start));
            if (count > 0) {
                System.arraycopy(stream, (int) start, inputs, 0, count);
                System.arraycopy(stream, (int) start + 1, targets, 0, count);
                Arrays.fill(valid, 0, count, true);
            }
            rows.add(List.of(HostValue.longs(shape, inputs), HostValue.fromNestedArray(valid),
                    HostValue.longs(shape, targets)));
        }
        return new Windows(List.copyOf(rows), sequences, transitions);
    }
}
