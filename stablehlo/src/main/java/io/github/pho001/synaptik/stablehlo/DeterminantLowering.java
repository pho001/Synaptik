package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.List;

import static io.github.pho001.synaptik.stablehlo.MlirContext.Value;

/** Batched Gaussian elimination with partial pivoting over the final two axes. */
final class DeterminantLowering {
    private DeterminantLowering() {}

    static Value lower(MlirContext c, Value data, TensorDescriptor out) {
        long n = MlirContext.dim(data.shape(), data.shape().rank() - 1);
        long batches = out.shape().elementCount();
        if (n == 0) return c.one(out.dataType(), out.shape());
        if (batches == 0) return c.zero(out.dataType(), out.shape());
        Value work = c.work(data);
        DataType type = work.dataType();
        Value zero = c.zero(type, Shape.scalar());
        if (n == 1) {
            Value pivot = c.reshape(work, out.shape());
            return c.finish(c.select(c.compare("EQ", pivot, zero), zero, pivot), out);
        }

        Shape batch = Shape.of(batches);
        Shape vectors = Shape.of(batches, n);
        Shape row = Shape.of(batches, 1, n);
        Shape column = Shape.of(batches, n, 1);
        Shape batchColumn = Shape.of(batches, 1);
        Value matrix = c.reshape(work, Shape.of(batches, n, n));
        Value one = c.one(type, Shape.scalar());
        // Check the full input: a NaN must not be hidden by an earlier singular pivot.
        Value inputNaN = c.reduce(NumericCasts.isNaN(c, matrix), List.of(1, 2), "or", ScalarValue.bool(false));
        Value initial = c.select(inputNaN, c.number(type, Double.NaN, Shape.scalar()), one);
        Value indexZero = c.integer(0);
        Value indexLimit = c.integer(n);
        Value positions = c.iota(Shape.of(n), 0, DataType.INT64);
        Value rowOffsets = c.binary("multiply", c.iota(batch, 0, DataType.INT64), indexLimit);
        Shape flatRows = Shape.of(Math.multiplyExact(batches, n), n);
        boolean wide = type == DataType.FLOAT64;
        ScalarValue zeroScore = wide ? ScalarValue.int64(0) : ScalarValue.int32(0);
        Value scoreZero = c.scalar(zeroScore);
        Value scoreMask = c.scalar(wide ? ScalarValue.int64(Long.MAX_VALUE) : ScalarValue.int32(Integer.MAX_VALUE));
        List<Value> state = c.fixedLoop(n - 1, List.of(matrix, initial, c.unary("not", inputNaN)), (k, carry) -> {
            Value a = carry.get(0);
            Value product = carry.get(1);
            Value active = carry.get(2);
            Value entries = c.reshape(c.dynamicSlice(a, List.of(indexZero, indexZero, k),
                    new long[]{batches, n, 1}), vectors);
            // Signless IEEE encodings order magnitudes, with NaNs above infinity. Keep rows
            // at or below k, and pick the first row in a tie (including an all-zero column).
            Value bits = c.oneRaw("bitcast_convert", List.of(entries), scoreZero.elementType(), vectors, "");
            Value magnitude = c.binary("and", bits, scoreMask);
            Value eligible = c.compare("GE", positions, k);
            Value scores = c.select(eligible, magnitude, scoreZero);
            Value best = c.reduce(scores, List.of(1), "maximum", zeroScore);
            Value candidate = c.binary("and", eligible, c.compare("EQ", scores, c.reshape(best, batchColumn)));
            Value pivotIndex = c.reduce(c.select(candidate, positions, indexLimit), List.of(1), "minimum",
                    ScalarValue.int64(n));

            Value offsets = c.binary("add", rowOffsets, pivotIndex);
            Value pivotRow = NativeIndexing.gather(c, c.reshape(a, flatRows), offsets, vectors,
                    List.of(1), List.of(0), List.of(0), new long[]{1, n});
            Value pivot = c.reshape(c.dynamicSlice(pivotRow, List.of(indexZero, k), new long[]{batches, 1}), batch);
            Value signedPivot = c.select(c.compare("NE", pivotIndex, k), c.unary("negate", pivot), pivot);
            Value nextProduct = accumulate(c, product, active, signedPivot, zero);
            Value nextActive = c.binary("and", active, c.compare("GT", c.unary("abs", pivot), zero));
            Value safePivot = c.select(nextActive, pivot, one);

            // The completed row k is never read again. Only the old pivot row's trailing
            // entries need replacement by row k before the rank-one elimination update.
            Value currentRow = c.dynamicSlice(a, List.of(indexZero, k, indexZero), new long[]{batches, 1, n});
            Value diagonal = c.reshape(c.dynamicSlice(currentRow, List.of(indexZero, indexZero, k),
                    new long[]{batches, 1, 1}), batchColumn);
            Value replaces = c.compare("EQ", positions, c.reshape(pivotIndex, batchColumn));
            Value numerator = c.select(replaces, diagonal, entries);
            Value ratio = c.binary("divide", numerator, c.reshape(safePivot, batchColumn));
            Value base = c.select(c.reshape(replaces, column), currentRow, a);
            Value updated = c.binary("subtract", base, c.binary("multiply",
                    c.reshape(ratio, column), c.reshape(pivotRow, row)));
            // Exact zero multipliers leave the row intact, even if the pivot row contains infinity.
            updated = c.select(c.reshape(c.compare("EQ", numerator, zero), column), base, updated);
            Value below = c.compare("GT", positions, k);
            Value trailing = c.binary("and", c.reshape(below, Shape.of(n, 1)), below);
            Value update = c.binary("and", trailing, c.reshape(nextActive, Shape.of(batches, 1, 1)));
            return List.of(c.select(update, updated, a), nextProduct, nextActive);
        });

        Value last = c.reshape(c.slice(state.getFirst(), new long[]{0, n - 1, n - 1},
                new long[]{batches, n, n}, new long[]{1, 1, 1}), batch);
        Value det = accumulate(c, state.get(1), state.get(2), last, zero);
        return c.finish(c.reshape(det, out.shape()), out);
    }

    private static Value accumulate(MlirContext c, Value product, Value active, Value pivot, Value zero) {
        // Select typed zero even if an earlier multiplication overflowed to infinity.
        Value next = c.select(c.compare("EQ", pivot, zero), zero, c.binary("multiply", product, pivot));
        return c.select(active, next, product);
    }
}
