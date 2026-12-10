package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.signal.Zpk.Root;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;

import java.math.BigDecimal;
import java.math.MathContext;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;

final class SosConversion {
    private SosConversion() {}

    static Zpk.Factors factor(double[] sections, boolean digital) {
        if (sections.length == 0 || sections.length % 6 != 0)
            throw new IllegalArgumentException("Expected one or more complete SOS rows of six coefficients");
        var zeros = new ArrayList<Root>();
        var poles = new ArrayList<Root>();
        var gain = BigDecimal.ONE;
        for (int i = 0; i < sections.length; i += 6) {
            double[] numerator = Arrays.copyOfRange(sections, i, i + 3);
            double[] denominator = Arrays.copyOfRange(sections, i + 3, i + 6);
            int b = Zpk.firstNonzero(numerator);
            int a = Zpk.firstNonzero(denominator);
            if (a == 3 || (digital && a != 0))
                throw new IllegalArgumentException("Invalid denominator in SOS row " + (i / 6));
            int length = 3;
            // Digital first-order rows share a padding factor z; unmatched origin roots encode real delays or zeros.
            if (digital) {
                while (length > 1 && numerator[length - 1] == 0 && denominator[length - 1] == 0) length--;
            }
            poles.addAll(PolynomialRoots.solve(Arrays.copyOf(denominator, length), a));
            if (b == 3) {
                gain = BigDecimal.ZERO;
            } else if (gain.signum() != 0) {
                zeros.addAll(PolynomialRoots.solve(Arrays.copyOf(numerator, length), b));
                gain = gain.multiply(new BigDecimal(numerator[b]), MathContext.DECIMAL128)
                        .divide(new BigDecimal(denominator[a]), MathContext.DECIMAL128);
            }
        }
        double result = gain.doubleValue();
        if (!Double.isFinite(result) || (result == 0 && gain.signum() != 0))
            throw new ArithmeticException("Cascade gain is outside the FLOAT64 range");
        return new Zpk.Factors(result == 0 ? List.of() : zeros, poles, result);
    }

    static Tensor sections(List<Root> zeros, List<Root> poles, double gain, boolean digital, DataType outputType) {
        if (gain == 0) zeros = List.of();
        boolean proper = zeros.size() <= poles.size();
        if (digital && !proper)
            throw new IllegalArgumentException("Causal digital SOS requires at least as many poles as zeros");

        var poleGroups = groups(poles);
        var zeroGroups = groups(zeros);
        var rows = new ArrayList<Section>();
        if (proper && !poleGroups.isEmpty() && poleGroups.getFirst().size() == 1) {
            var pole = poleGroups.removeFirst();
            var zero = !zeroGroups.isEmpty() && zeroGroups.getFirst().size() == 1 ? zeroGroups.removeFirst() : List.<Root>of();
            rows.add(new Section(zero, pole));
        }
        // Pair the most resonant pole groups first, then put them last in the cascade.
        poleGroups.sort(Comparator.comparingDouble(group -> boundaryDistance(group, digital)));
        for (var polesInRow : poleGroups) {
            int nearest = 0;
            for (int j = 1; j < zeroGroups.size(); j++) {
                if (distance(polesInRow, zeroGroups.get(j)) < distance(polesInRow, zeroGroups.get(nearest))) nearest = j;
            }
            rows.add(new Section(zeroGroups.isEmpty() ? List.of() : zeroGroups.remove(nearest), polesInRow));
        }
        for (var zero : zeroGroups) rows.add(new Section(zero, List.of()));
        if (rows.isEmpty()) rows.add(new Section(List.of(), List.of()));
        rows.sort(Comparator.comparingDouble((Section row) -> boundaryDistance(row.poles(), digital)).reversed());

        var tensors = new ArrayList<Tensor>();
        for (int i = 0; i < rows.size(); i++) tensors.add(Zpk.tensor(row(rows.get(i), i == 0 ? gain : 1, digital), outputType));
        return Tensor.stack(0, tensors.toArray(Tensor[]::new));
    }

    private record Section(List<Root> zeros, List<Root> poles) {}

    private static ArrayList<List<Root>> groups(List<Root> roots) {
        var real = new ArrayList<Root>();
        var groups = new ArrayList<List<Root>>();
        for (var group : Zpk.realGroups(roots)) {
            if (group.size() == 1) real.add(group.getFirst());
            else groups.add(group);
        }
        real.sort(Comparator.comparingDouble(Root::real));
        int first = real.size() % 2;
        if (first == 1) groups.addFirst(List.of(real.getFirst()));
        for (int i = first; i < real.size(); i += 2) groups.add(List.of(real.get(i), real.get(i + 1)));
        return groups;
    }

    private static double boundaryDistance(List<Root> poles, boolean digital) {
        double distance = Double.POSITIVE_INFINITY;
        for (var p : poles) distance = Math.min(distance, digital
                ? Math.abs(Math.hypot(p.real(), p.imaginary()) - 1) : Math.abs(p.real()));
        return distance;
    }

    private static double distance(List<Root> poles, List<Root> zeros) {
        double distance = 0;
        for (var z : zeros) {
            double nearest = Double.POSITIVE_INFINITY;
            for (var p : poles) nearest = Math.min(nearest, Math.hypot(z.real() - p.real(), z.imaginary() - p.imaginary()));
            distance += nearest;
        }
        return distance;
    }

    private static double[] row(Section section, double gain, boolean digital) {
        var b = polynomial(section.zeros());
        var a = polynomial(section.poles());
        var row = new double[6];
        int offset = (digital ? a.length : 3) - b.length;
        for (int i = 0; i < b.length; i++) {
            double scaled = b[i] * gain;
            if (!Double.isFinite(scaled) || (scaled == 0 && b[i] != 0 && gain != 0))
                throw new ArithmeticException("SOS numerator is outside the FLOAT64 range");
            row[offset + i] = scaled;
        }
        System.arraycopy(a, 0, row, digital ? 3 : 6 - a.length, a.length);
        return row;
    }

    private static double[] polynomial(List<Root> roots) {
        var coefficients = Zpk.coefficients(roots, 1);
        if (coefficients[coefficients.length - 1] == 0
                && roots.stream().noneMatch(root -> root.real() == 0 && root.imaginary() == 0))
            throw new ArithmeticException("SOS constant coefficient is outside the FLOAT64 range");
        return coefficients;
    }
}
