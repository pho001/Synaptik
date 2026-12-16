package io.github.pho001.synaptik.tensor.dtype;

/** Rounds unsigned binary significands to nearest, breaking ties toward even. */
final class BinaryRounding {
    private BinaryRounding() {}

    static long right(long value, int shift) {
        if (shift <= 0) return value << -shift;
        if (shift >= Long.SIZE) return 0;
        long retained = value >>> shift;
        long discarded = value & ((1L << shift) - 1);
        long midpoint = 1L << (shift - 1);
        int comparison = Long.compareUnsigned(discarded, midpoint);
        if (comparison > 0 || (comparison == 0 && (retained & 1) != 0)) retained++;
        return retained;
    }
}
