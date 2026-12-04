package io.github.pho001.synaptik.stablehlo;

import static io.github.pho001.synaptik.stablehlo.MlirContext.Value;
import static io.github.pho001.synaptik.stablehlo.NumericCasts.*;

/** Stored-value key order for stable sorting/index selection, not ordinary floating arithmetic. */
final class NumericOrdering {
    private NumericOrdering() {}

    static Value less(MlirContext c, Value x, Value y) {
        if (!x.dataType().isFloating()) return c.compare("LT", x, y);
        long signMask = 1L << (x.dataType().bitWidth() - 1);
        long magnitudeMask = signMask - 1;
        Value xb = bits(c, x), yb = bits(c, y);
        Value xm = mask(c, xb, magnitudeMask), ym = mask(c, yb, magnitudeMask);
        Value xs = c.compare("NE", mask(c, xb, signMask), u(c, 0));
        Value ys = c.compare("NE", mask(c, yb, signMask), u(c, 0));
        Value representedLess = c.select(c.compare("NE", xs, ys), xs,
                c.select(xs, c.compare("GT", xm, ym), c.compare("LT", xm, ym)));
        var limit = u(c, x.dataType().floatingOrderedMagnitudeLimit());
        Value xn = c.compare("GT", xm, limit), yn = c.compare("GT", ym, limit);
        return and(c, not(c, xn), or(c, yn, representedLess));
    }

    static Value equal(MlirContext c, Value x, Value y) {
        if (!x.dataType().isFloating()) return c.compare("EQ", x, y);
        var xb = bits(c, x);
        var yb = bits(c, y);
        long magnitudeMask = (1L << (x.dataType().bitWidth() - 1)) - 1;
        var limit = u(c, x.dataType().floatingOrderedMagnitudeLimit());
        return or(c, c.compare("EQ", xb, yb), and(c,
                c.compare("GT", mask(c, xb, magnitudeMask), limit), c.compare("GT", mask(c, yb, magnitudeMask), limit)));
    }
}
