package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.signal.Zpk.Root;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.SplittableRandom;

final class RobustPolePlacement {
    private static final double EPSILON = Math.ulp(1.0);

    private RobustPolePlacement() {}

    static Lti.PolePlacement place(double[][] a, double[][] b, List<Root> requested, Lti.PoleMethod method,
                                  double tolerance, int maxIterations) {
        int n = a.length;
        if (n == 0 || b.length != n || requested.size() != n || b[0].length == 0)
            throw new IllegalArgumentException("Expected n states, at least one input, and n desired poles");
        if (!(tolerance >= 0 && tolerance <= 1) || maxIterations < 1)
            throw new IllegalArgumentException("Expected determinant tolerance in [0, 1] and a positive iteration limit");
        var poles = orderedPoles(requested, method);
        double inputScale = maxEntry(b, b[0].length);
        double stateScale = maxEntry(a, n);
        for (var pole : poles) stateScale = Math.max(stateScale, Math.max(Math.abs(pole.real()), Math.abs(pole.imaginary())));
        if (inputScale == 0) throw new IllegalArgumentException("The input matrix has zero rank");
        if (stateScale == 0) stateScale = 1;
        var states = scaled(a, stateScale);
        var inputs = scaled(b, inputScale);
        var inputBasis = basis(transpose(inputs));
        int rank = inputBasis.size();
        int realCount = (int) poles.stream().filter(pole -> pole.imaginary() == 0).count();
        for (int i = 0; i < realCount; ) {
            int j = i + 1;
            while (j < realCount && poles.get(i).real() == poles.get(j).real()) j++;
            if (j - i > rank) throw new IllegalArgumentException("A requested pole is repeated more than rank(B) times");
            i = j;
        }
        // Complex poles are stored in consecutive conjugate pairs, including for repeated pairs.
        for (int i = realCount; i < n; ) {
            int j = i + 2;
            while (j < n && poles.get(i).equals(poles.get(j))) j += 2;
            if ((j - i) / 2 > rank) throw new IllegalArgumentException("A requested pole is repeated more than rank(B) times");
            i = j;
        }

        var normalized = new ArrayList<Root>(n);
        for (var pole : poles) normalized.add(new Root(pole.real() / stateScale, pole.imaginary() / stateScale));
        double[][] columns;
        int iterations = 0;
        double change = 0;
        boolean converged = true;
        if (rank == n) {
            columns = identity(n);
            for (int i = realCount; i < n; i++) columns[i][i] = Math.sqrt(.5);
        } else {
            var complement = complement(inputBasis, n, n - rank);
            var constraints = constraints(states, normalized, complement);
            columns = initialize(constraints, normalized, n);
            if (rank > 1) {
                converged = false;
                double volume = new Factor(columns).logVolume;
                while (iterations < maxIterations) {
                    if (method == Lti.PoleMethod.KNV0) {
                        for (int i = 0; i < n; i++) updateOne(columns, constraints.get(i), i);
                    } else {
                        sweepPairs(columns, constraints, realCount);
                    }
                    iterations++;
                    double next = new Factor(columns).logVolume;
                    if (!Double.isFinite(next)) throw new ArithmeticException("The closed-loop eigenvector matrix is singular");
                    change = Math.abs(Math.expm1(volume - next));
                    volume = next;
                    if (change < tolerance) {
                        converged = true;
                        break;
                    }
                }
            }
        }
        var factor = new Factor(columns);
        var gain = feedback(states, inputs, inputBasis, normalized, columns, factor, stateScale, inputScale);
        double logAbsDet = factor.logVolume + (n - realCount) / 2 * Math.log(2);
        var computedPoles = closedLoopPoles(a, b, gain, columns, poles, stateScale);
        return new Lti.PolePlacement(tensor(gain), tensor(transpose(columns)), poles, logAbsDet, iterations, change,
                converged, computedPoles);
    }

    private static List<Root> closedLoopPoles(double[][] a, double[][] b, double[][] gain, double[][] columns,
                                               List<Root> requested, double scale) {
        int n = a.length;
        var closed = scaled(a, scale);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                for (int k = 0; k < gain.length; k++)
                    closed[i][j] = Math.fma(-b[i][k] / scale, gain[k][j], closed[i][j]);
            }
        }
        var product = identity(n);
        var polynomial = new double[n + 1];
        polynomial[0] = 1;
        for (int k = 1; k <= n; k++) {
            var next = new double[n][n];
            double trace = 0;
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n; j++)
                    for (int m = 0; m < n; m++) next[i][j] = Math.fma(closed[i][m], product[m][j], next[i][j]);
                trace += next[i][i];
            }
            polynomial[k] = -trace / k;
            for (int i = 0; i < n; i++) next[i][i] += polynomial[k];
            product = next;
        }
        List<Root> result;
        try {
            result = PolynomialRoots.solve(polynomial, 0).stream()
                    .map(pole -> new Root(pole.real() * scale, pole.imaginary() * scale)).toList();
        } catch (ArithmeticException | IllegalArgumentException illConditionedPolynomial) {
            // Recover Rayleigh–Ritz estimates in the assigned eigenvector subspaces.
            result = new ArrayList<>();
            var modal = new Factor(transpose(columns));
            for (int i = 0; i < n; i++) {
                var response = modal.solve(multiply(closed, columns[i]));
                if (requested.get(i).imaginary() == 0) result.add(new Root(response[i] * scale, 0));
                else {
                    var pair = modal.solve(multiply(closed, columns[i + 1]));
                    double center = (response[i] + pair[i + 1]) / 2;
                    double delta = (response[i] - pair[i + 1]) / 2;
                    double split = delta * delta + pair[i] * response[i + 1];
                    double gap = Math.sqrt(Math.abs(split));
                    result.add(split >= 0 ? new Root((center - gap) * scale, 0) : new Root(center * scale, -gap * scale));
                    result.add(split >= 0 ? new Root((center + gap) * scale, 0) : new Root(center * scale, gap * scale));
                    i++;
                }
            }
        }
        return result.stream().sorted(Comparator.comparing((Root pole) -> pole.imaginary() != 0)
                .thenComparingDouble(Root::real).thenComparingDouble(Root::imaginary)).toList();
    }

    private static double[] multiply(double[][] matrix, double[] vector) {
        var result = new double[matrix.length];
        for (int i = 0; i < result.length; i++) result[i] = dot(matrix[i], vector);
        return result;
    }

    private static List<Root> orderedPoles(List<Root> poles, Lti.PoleMethod method) {
        var groups = Zpk.realGroups(poles);
        if (method == Lti.PoleMethod.KNV0 && groups.stream().anyMatch(group -> group.size() == 2))
            throw new IllegalArgumentException("KNV0 requires real poles");
        var ordered = new ArrayList<Root>();
        poles.stream().filter(pole -> pole.imaginary() == 0).sorted(Comparator.comparingDouble(Root::real)).forEach(ordered::add);
        poles.stream().filter(pole -> pole.imaginary() > 0)
                .sorted(Comparator.comparingDouble(Root::real).thenComparingDouble(Root::imaginary)).forEach(pole -> {
                    ordered.add(pole);
                    ordered.add(new Root(pole.real(), -pole.imaginary()));
                });
        return List.copyOf(ordered);
    }

    private static List<List<double[]>> constraints(double[][] a, List<Root> poles, List<double[]> inputComplement) {
        int n = a.length;
        var result = new ArrayList<List<double[]>>();
        for (var pole : poles) {
            if (pole.imaginary() < 0) {
                result.add(result.getLast());
                continue;
            }
            boolean complex = pole.imaginary() > 0;
            var rows = new ArrayList<double[]>();
            for (var direction : inputComplement) {
                var row = multiplyTranspose(a, direction);
                addScaled(row, direction, -pole.real());
                if (complex) {
                    rows.add(join(row, scaled(direction, pole.imaginary())));
                    rows.add(join(scaled(direction, -pole.imaginary()), row));
                } else rows.add(row);
            }
            var normals = basis(rows.toArray(double[][]::new));
            if (normals.size() != inputComplement.size() * (complex ? 2 : 1))
                throw new IllegalArgumentException("The system is uncontrollable at a requested pole");
            result.add(normals);
        }
        return result;
    }

    private static double[][] initialize(List<List<double[]>> constraints, List<Root> poles, int n) {
        var random = new SplittableRandom(0);
        double[][] best = null;
        double volume = Double.NEGATIVE_INFINITY;
        for (int attempt = 0; attempt < 16; attempt++) {
            var columns = new double[n][];
            for (int i = 0; i < n; i++) {
                boolean complex = poles.get(i).imaginary() > 0;
                var sample = new double[complex ? 2 * n : n];
                for (int j = 0; j < sample.length; j++) sample[j] = random.nextDouble(-1, 1);
                var vector = unit(project(sample, constraints.get(i)));
                if (complex) {
                    columns[i++] = Arrays.copyOf(vector, n);
                    columns[i] = Arrays.copyOfRange(vector, n, 2 * n);
                } else columns[i] = vector;
            }
            double candidate = new Factor(columns).logVolume;
            if (candidate > volume) {
                volume = candidate;
                best = columns;
            }
        }
        if (best == null || basis(best).size() != n)
            throw new IllegalArgumentException("The requested poles do not admit a numerically independent eigenvector basis");
        return best;
    }

    private static void sweepPairs(double[][] columns, List<List<double[]>> constraints, int realCount) {
        int half = realCount / 2;
        int middle = realCount - half;
        if (realCount > 1) updateReal(columns, constraints, realCount - 1, 0);
        for (int i = 1; i < 2 * middle - 1; i += 2) updateReal(columns, constraints, i, i + 1);
        sweepComplex(columns, constraints, realCount);
        for (int i = 0; i < 2 * half; i += 2) updateReal(columns, constraints, i, i + 1);
        sweepComplex(columns, constraints, realCount);
        for (int shift = 2; shift < middle; shift++)
            for (int i = 0; i < half; i++) updateReal(columns, constraints, i, i + shift);
        sweepComplex(columns, constraints, realCount);
        for (int shift = 2; shift < middle; shift++)
            for (int i = half; i < realCount; i++) updateReal(columns, constraints, i, (i + shift) % realCount);
        sweepComplex(columns, constraints, realCount);
        for (int i = 0; i < half; i++) updateReal(columns, constraints, i, i + half);
        sweepComplex(columns, constraints, realCount);
    }

    private static void sweepComplex(double[][] columns, List<List<double[]>> constraints, int realCount) {
        if (realCount == 1) updateOne(columns, constraints.getFirst(), 0);
        for (int i = realCount; i < columns.length; i += 2) updateComplexPair(columns, constraints.get(i), i);
    }

    private static void updateReal(double[][] columns, List<List<double[]>> constraints, int i, int j) {
        updateRealPair(columns, constraints.get(i), constraints.get(j), i, j);
    }

    private static void updateOne(double[][] columns, List<double[]> normals, int i) {
        var normal = freeDirections(columns, i, i).getFirst();
        var next = project(normal, normals);
        if (norm(next) > 32 * EPSILON) columns[i] = unit(next);
    }

    private static void updateRealPair(double[][] columns, List<double[]> first, List<double[]> second, int i, int j) {
        var free = freeDirections(columns, i, j);
        var u = free.get(0);
        var v = free.get(1);
        var left = plane(first, u, v);
        var right = plane(second, u, v);
        if (left.isEmpty() || right.isEmpty()) return;

        // The determinant update is the largest singular value of the projected skew form.
        var form = new double[2][2];
        for (int a = 0; a < left.size(); a++) {
            for (int b = 0; b < right.size(); b++) {
                form[a][b] = dot(left.get(a), u) * dot(right.get(b), v) - dot(left.get(a), v) * dot(right.get(b), u);
            }
        }
        double aa = form[0][0] * form[0][0] + form[1][0] * form[1][0];
        double bb = form[0][1] * form[0][1] + form[1][1] * form[1][1];
        double ab = form[0][0] * form[0][1] + form[1][0] * form[1][1];
        double gap = Math.hypot(aa - bb, 2 * ab);
        double singular = Math.sqrt((aa + bb + gap) / 2);
        if (!(singular > 32 * EPSILON)) return;
        double angle = .5 * Math.atan2(2 * ab, aa - bb);
        var z = new double[]{Math.cos(angle), Math.sin(angle)};
        if (right.size() == 1) z = new double[]{1, 0};
        if (right.size() == 2 && left.size() == 2 && gap <= 32 * EPSILON * (aa + bb)) {
            var aligned = new double[2];
            for (int k = 0; k < 2; k++) {
                aligned[k] = dot(right.get(k), columns[j]) + (form[0][k] * dot(left.get(0), columns[i])
                        + form[1][k] * dot(left.get(1), columns[i])) / singular;
            }
            if (norm(aligned) > 32 * EPSILON) z = unit(aligned);
        }
        var nextLeft = combine(left, unit(new double[]{dot(form[0], z), dot(form[1], z)}));
        var nextRight = combine(right, z);
        columns[i] = nextLeft;
        columns[j] = nextRight;
    }

    private static void updateComplexPair(double[][] columns, List<double[]> constraints, int i) {
        int n = columns.length;
        var free = freeDirections(columns, i, i + 1);
        var u = free.get(0);
        var v = free.get(1);
        var first = project(Arrays.copyOf(u, 2 * n), constraints);
        if (norm(first) <= 32 * EPSILON) return;
        first = unit(first);
        var second = project(Arrays.copyOf(v, 2 * n), constraints);
        second = project(second, List.of(first, rotate(first)));
        var vector = first;
        if (norm(second) > 32 * EPSILON) {
            second = unit(second);
            // In this complex plane the projected area is a 2-by-2 Hermitian form.
            double diagonal = dot(v, Arrays.copyOfRange(first, n, 2 * n));
            double re = .5 * dot(v, Arrays.copyOf(second, n));
            double im = .5 * dot(v, Arrays.copyOfRange(second, n, 2 * n));
            double eigenvalue = .5 * (diagonal + Math.copySign(Math.hypot(diagonal, 2 * Math.hypot(re, im)), diagonal));
            double length = Math.hypot(eigenvalue, Math.hypot(re, im));
            if (length > 32 * EPSILON) {
                vector = scaled(first, eigenvalue / length);
                addScaled(vector, second, im / length);
                addScaled(vector, rotate(second), re / length);
            }
        }
        columns[i] = Arrays.copyOf(vector, n);
        columns[i + 1] = Arrays.copyOfRange(vector, n, 2 * n);
    }

    private static List<double[]> plane(List<double[]> normals, double[] u, double[] v) {
        return basis(new double[][]{project(u, normals), project(v, normals)});
    }

    private static List<double[]> freeDirections(double[][] columns, int i, int j) {
        var remaining = new ArrayList<double[]>();
        for (int k = 0; k < columns.length; k++)
            if (k != i && k != j) remaining.add(columns[k]);
        return complement(basis(remaining.toArray(double[][]::new)), columns.length, i == j ? 1 : 2);
    }

    private static double[][] feedback(double[][] a, double[][] b, List<double[]> inputBasis, List<Root> poles,
                                       double[][] columns, Factor factor, double stateScale, double inputScale) {
        int n = columns.length, rank = inputBasis.size();
        var difference = new double[n][];
        for (int j = 0; j < n; j++) {
            var pole = poles.get(j);
            var column = columns[j];
            var value = new double[n];
            for (int i = 0; i < n; i++) value[i] = dot(a[i], column);
            addScaled(value, column, -pole.real());
            if (pole.imaginary() != 0) addScaled(value, columns[j + (pole.imaginary() > 0 ? 1 : -1)], pole.imaginary());
            difference[j] = value;
        }
        var rowBasis = new ArrayList<double[]>();
        var triangular = new double[rank][rank];
        var target = new double[rank][];
        for (int i = 0; i < rank; i++) {
            var direction = inputBasis.get(i);
            var row = multiplyTranspose(b, direction);
            var residual = project(row, rowBasis);
            triangular[i][i] = norm(residual);
            for (int k = 0; k < i; k++) triangular[k][i] = dot(rowBasis.get(k), row);
            rowBasis.add(unit(residual));
            var rhs = new double[n];
            for (int j = 0; j < n; j++) rhs[j] = dot(direction, difference[j]);
            target[i] = factor.solve(rhs);
        }
        // QR of (Q_B^T B)^T gives the minimum-norm gain even with redundant input channels.
        for (int i = 0; i < rank; i++) {
            for (int k = 0; k < i; k++) addScaled(target[i], target[k], -triangular[k][i]);
            target[i] = scaled(target[i], 1 / triangular[i][i]);
        }
        var gain = new double[b[0].length][n];
        double scale = stateScale / inputScale;
        for (int i = 0; i < gain.length; i++) {
            for (int j = 0; j < rank; j++) addScaled(gain[i], target[j], rowBasis.get(j)[i]);
            for (int j = 0; j < n; j++) {
                gain[i][j] *= scale;
                if (!Double.isFinite(gain[i][j])) throw new ArithmeticException("Pole placement gain is outside the FLOAT64 range");
            }
        }
        return gain;
    }

    private static List<double[]> basis(double[][] candidates) {
        var basis = new ArrayList<double[]>();
        var vectors = candidates.clone();
        double scale = 0;
        for (var vector : vectors) scale = Math.max(scale, norm(vector));
        for (int i = 0; i < vectors.length; i++) {
            int pivot = i;
            for (int j = i + 1; j < vectors.length; j++)
                if (norm(vectors[j]) > norm(vectors[pivot])) pivot = j;
            if (norm(vectors[pivot]) <= 32 * EPSILON * scale * vectors[pivot].length) break;
            var next = unit(vectors[pivot]);
            vectors[pivot] = vectors[i];
            basis.add(next);
            for (int j = i + 1; j < vectors.length; j++) vectors[j] = project(vectors[j], List.of(next));
        }
        return basis;
    }

    private static List<double[]> complement(List<double[]> normals, int size, int count) {
        var basis = new ArrayList<>(normals);
        var result = new ArrayList<double[]>();
        for (int k = 0; k < count; k++) {
            int pivot = 0;
            double maximum = Double.NEGATIVE_INFINITY;
            for (int i = 0; i < size; i++) {
                double residual = 1;
                for (var vector : basis) residual -= vector[i] * vector[i];
                if (residual > maximum) {
                    maximum = residual;
                    pivot = i;
                }
            }
            var sample = new double[size];
            sample[pivot] = 1;
            var direction = unit(project(sample, basis));
            result.add(direction);
            basis.add(direction);
        }
        return result;
    }

    private static double[] project(double[] vector, List<double[]> normals) {
        var residual = vector.clone();
        for (int pass = 0; pass < 2; pass++)
            for (var normal : normals) addScaled(residual, normal, -dot(residual, normal));
        return residual;
    }

    private static double[] combine(List<double[]> basis, double[] coordinates) {
        var value = new double[basis.getFirst().length];
        for (int i = 0; i < basis.size(); i++) addScaled(value, basis.get(i), coordinates[i]);
        return value;
    }

    private static double[] rotate(double[] vector) {
        int n = vector.length / 2;
        return join(scaled(Arrays.copyOfRange(vector, n, 2 * n), -1), Arrays.copyOf(vector, n));
    }

    private static double[] unit(double[] vector) {
        double length = norm(vector);
        if (!(length > 0)) throw new ArithmeticException("Zero or nonfinite vector in pole placement");
        return scaled(vector, 1 / length);
    }

    private static double norm(double[] vector) { return Math.sqrt(dot(vector, vector)); }

    private static double dot(double[] a, double[] b) {
        double value = 0;
        for (int i = 0; i < a.length; i++) value = Math.fma(a[i], b[i], value);
        return value;
    }

    private static void addScaled(double[] result, double[] vector, double factor) {
        for (int i = 0; i < result.length; i++) result[i] = Math.fma(factor, vector[i], result[i]);
    }

    private static double[] join(double[] first, double[] second) {
        var result = Arrays.copyOf(first, first.length + second.length);
        System.arraycopy(second, 0, result, first.length, second.length);
        return result;
    }

    private static double[] scaled(double[] vector, double factor) {
        var result = vector.clone();
        for (int i = 0; i < result.length; i++) result[i] *= factor;
        return result;
    }

    private static double[][] scaled(double[][] matrix, double divisor) {
        var result = new double[matrix.length][matrix[0].length];
        for (int i = 0; i < result.length; i++)
            for (int j = 0; j < result[i].length; j++) result[i][j] = matrix[i][j] / divisor;
        return result;
    }

    private static double[] multiplyTranspose(double[][] matrix, double[] vector) {
        var result = new double[matrix[0].length];
        for (int i = 0; i < vector.length; i++) addScaled(result, matrix[i], vector[i]);
        return result;
    }

    private static double[][] transpose(double[][] matrix) {
        var result = new double[matrix[0].length][matrix.length];
        for (int i = 0; i < matrix.length; i++)
            for (int j = 0; j < matrix[i].length; j++) result[j][i] = matrix[i][j];
        return result;
    }

    private static double[][] identity(int n) {
        var result = new double[n][n];
        for (int i = 0; i < n; i++) result[i][i] = 1;
        return result;
    }

    private static double maxEntry(double[][] matrix, int columns) {
        double result = 0;
        for (var row : matrix) {
            if (row.length != columns) throw new IllegalArgumentException("Incompatible state-space matrix shapes");
            for (double value : row) {
                if (!Double.isFinite(value)) throw new IllegalArgumentException("State-space matrices must be finite");
                result = Math.max(result, Math.abs(value));
            }
        }
        return result;
    }

    private static Tensor tensor(double[][] values) {
        return Zpk.tensor(Arrays.stream(values).flatMapToDouble(Arrays::stream).toArray()).reshape(values.length, values[0].length);
    }

    private static final class Factor {
        private final double[][] lu;
        private final int[] rows;
        private final double logVolume;

        private Factor(double[][] matrix) {
            int n = matrix.length;
            lu = new double[n][];
            rows = new int[n];
            for (int i = 0; i < n; i++) {
                lu[i] = matrix[i].clone();
                rows[i] = i;
            }
            double volume = 0;
            for (int i = 0; i < n; i++) {
                int pivot = i;
                for (int j = i + 1; j < n; j++)
                    if (Math.abs(lu[j][i]) > Math.abs(lu[pivot][i])) pivot = j;
                var row = lu[pivot];
                if (row[i] == 0) {
                    volume = Double.NEGATIVE_INFINITY;
                    break;
                }
                lu[pivot] = lu[i];
                lu[i] = row;
                int index = rows[pivot];
                rows[pivot] = rows[i];
                rows[i] = index;
                volume += Math.log(Math.abs(row[i]));
                for (int j = i + 1; j < n; j++) {
                    double scale = lu[j][i] / row[i];
                    lu[j][i] = scale;
                    for (int k = i + 1; k < n; k++) lu[j][k] = Math.fma(-scale, row[k], lu[j][k]);
                }
            }
            logVolume = volume;
        }

        private double[] solve(double[] rhs) {
            if (!Double.isFinite(logVolume)) throw new IllegalArgumentException("The closed-loop eigenvector matrix is singular");
            var values = new double[rhs.length];
            for (int i = 0; i < values.length; i++) {
                double value = rhs[rows[i]];
                for (int j = 0; j < i; j++) value = Math.fma(-lu[i][j], values[j], value);
                values[i] = value;
            }
            for (int i = values.length - 1; i >= 0; i--) {
                double value = values[i];
                for (int j = i + 1; j < values.length; j++) value = Math.fma(-lu[i][j], values[j], value);
                values[i] = value / lu[i][i];
            }
            return values;
        }
    }
}
