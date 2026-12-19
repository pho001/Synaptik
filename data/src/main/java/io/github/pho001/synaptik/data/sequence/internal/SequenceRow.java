package io.github.pho001.synaptik.data.sequence.internal;

import io.github.pho001.synaptik.data.sequence.PaddingSide;
import io.github.pho001.synaptik.data.sequence.TruncationSide;

/** Retained source span and its placement in one padded row. */
public record SequenceRow(int sourceStart, int validStart, int retainedLength) {
    /** Computes the span after the caller has admitted the sequence length and output width. */
    public static SequenceRow layout(int length, int width, PaddingSide padding, TruncationSide truncation) {
        int retained = retainedLength(length, width);
        int source = truncation == TruncationSide.LEFT ? length - retained : 0;
        return new SequenceRow(source, validStart(width, retained, padding), retained);
    }

    public static int retainedLength(int length, int width) {
        return Math.min(length, width);
    }

    public static int validStart(int width, int retainedLength, PaddingSide padding) {
        return padding == PaddingSide.LEFT ? width - retainedLength : 0;
    }
}
