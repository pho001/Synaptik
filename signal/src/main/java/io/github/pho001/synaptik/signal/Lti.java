package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.ScanBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.While;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.ScanOps;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.function.Function;
import java.util.stream.Stream;

import static io.github.pho001.synaptik.signal.SignalShapes.integer;

/** Continuous and discrete linear time-invariant state-space systems. */
public final class Lti {
    private Lti() {}

    /** Robust pole-assignment algorithms for evaluated real state-space matrices. */
    public enum PoleMethod { YT, KNV0 }

    /**
     * The feedback gain and a real basis for the closed-loop eigenvectors. For each
     * positive-imaginary pole, consecutive basis columns hold the real and imaginary parts
     * of its eigenvector. The log determinant refers to the unit-norm complex eigenvectors.
     */
    public record PolePlacement(Tensor gain, Tensor basis, List<Zpk.Root> poles, double logAbsDeterminant,
                                int iterations, double relativeChange, boolean converged, List<Zpk.Root> computedPoles) {
        public PolePlacement {
            poles = List.copyOf(poles);
            computedPoles = List.copyOf(computedPoles);
        }

        /** Creates a result without closed-loop assessments. */
        public PolePlacement(Tensor gain, Tensor basis, List<Zpk.Root> poles, double logAbsDeterminant,
                             int iterations, double relativeChange, boolean converged) {
            this(gain, basis, poles, logAbsDeterminant, iterations, relativeChange, converged, List.of());
        }
    }

    /** Places poles with a relative determinant tolerance of 0.001 and at most 30 sweeps. */
    public static PolePlacement placePoles(double[][] a, double[][] b, List<Zpk.Root> poles, PoleMethod method) {
        return placePoles(a, b, poles, method, 1e-3, 30);
    }

    /**
     * Computes robust state feedback for evaluated matrices. YT accepts real poles and
     * conjugate pairs. KNV0 accepts real poles. A zero tolerance runs every requested sweep
     * when the gain needs iterative optimization.
     */
    public static PolePlacement placePoles(double[][] a, double[][] b, List<Zpk.Root> poles, PoleMethod method,
                                           double tolerance, int maxIterations) {
        return RobustPolePlacement.place(a, b, poles, Objects.requireNonNull(method), tolerance, maxIterations);
    }

    /** Completes omitted state-space matrices with zeros, inferring dimensions from the supplied matrices. */
    public static Continuous normalizeMatrices(Tensor a, Tensor b, Tensor c, Tensor d) {
        DataType type = null;
        for (var matrix : new Tensor[]{a, b, c, d}) {
            if (matrix == null) continue;
            var descriptor = matrix.descriptor();
            if (!descriptor.shape().isFullyStatic() || descriptor.shape().rank() != 2 || descriptor.hasLogicalFormat()
                    || descriptor.dataType() != DataType.FLOAT32 && descriptor.dataType() != DataType.FLOAT64
                    || type != null && descriptor.dataType() != type)
                throw new IllegalArgumentException("Expected static matrices of the same FLOAT32 or FLOAT64 dtype");
            type = descriptor.dataType();
        }
        long states = a != null ? size(a, 0) : b != null ? size(b, 0) : c != null ? size(c, 1) : -1;
        long inputs = b != null ? size(b, 1) : d != null ? size(d, 1) : -1;
        long outputs = c != null ? size(c, 0) : d != null ? size(d, 0) : -1;
        if (states < 0 || inputs < 0 || outputs < 0) throw new IllegalArgumentException("Cannot infer all state-space dimensions");
        return new Continuous(a == null ? Tensor.full(Shape.of(states, states), ScalarValue.zero(type)) : a,
                b == null ? Tensor.full(Shape.of(states, inputs), ScalarValue.zero(type)) : b,
                c == null ? Tensor.full(Shape.of(outputs, states), ScalarValue.zero(type)) : c,
                d == null ? Tensor.full(Shape.of(outputs, inputs), ScalarValue.zero(type)) : d);
    }

    /**
     * State feedback K of shape [inputs, states] for a controllable pair, placing the poles of A − BK.
     * Nonreal poles must occur in conjugate pairs. An uncontrollable or numerically singular pair
     * produces nonfinite gains on evaluation.
     */
    public static Tensor placePoles(Tensor a, Tensor b, List<Zpk.Root> poles) {
        var shape = a.descriptor().shape();
        var inputShape = b.descriptor().shape();
        var type = a.descriptor().dataType();
        int n = poles.size();
        if (n == 0 || !shape.equals(Shape.of(n, n)) || !inputShape.isFullyStatic() || inputShape.rank() != 2
                || size(b, 0) != n || size(b, 1) < 1 || a.descriptor().hasLogicalFormat() || b.descriptor().hasLogicalFormat()
                || type != b.descriptor().dataType() || type != DataType.FLOAT32 && type != DataType.FLOAT64)
            throw new IllegalArgumentException("Expected a real n-by-n A, n-by-inputs B, and n desired poles");
        var matrix = a.cast(DataType.FLOAT64);
        var inputs = b.cast(DataType.FLOAT64);
        if (size(b, 1) > 1) return placeMultiInput(matrix, inputs, poles).cast(type);
        var eye = identity(n);
        var coefficients = Zpk.coefficients(poles, 1);
        var controllability = new Tensor[n];
        controllability[0] = inputs;
        for (int i = 1; i < n; i++) controllability[i] = matrix.matmul(controllability[i - 1]);
        var transform = solve(Tensor.concat(1, controllability).transpose(), eye.sliceAxis(1, n - 1, n));
        return transform.transpose().matmul(matrixPolynomial(matrix, eye, coefficients)).cast(type);
    }

    private static Tensor placeMultiInput(Tensor a, Tensor b, List<Zpk.Root> poles) {
        int n = poles.size();
        long inputs = size(b, 1);
        double poleScale = poles.stream().mapToDouble(pole -> Math.hypot(pole.real(), pole.imaginary())).max().orElseThrow();
        // A common state scale keeps the polynomial evaluation and the Krylov basis on the same scale.
        var aScale = a.abs().max().maximum(real(poleScale)).maximum(real(Double.MIN_NORMAL));
        var bScale = b.abs().max().maximum(real(Double.MIN_NORMAL));
        var matrix = a.div(aScale);
        var inputMatrix = b.div(bScale);
        var channels = Tensor.iota(Shape.of(inputs), 0, DataType.INT64);
        var primary = inputMatrix.mul(inputMatrix).sum(0).argMax(0);
        var direction = channels.equalTo(primary).cast(DataType.FLOAT64).expandDims(1);
        var seed = inputMatrix.gather(primary, 1).expandDims(1);
        var pivotProduct = norm(seed);
        var current = seed.div(validPivot(pivotProduct));
        var basis = current;
        var feedback = Tensor.full(Shape.of(inputs, n), ScalarValue.float64(0));
        // Heymann's lemma reduces a controllable multi-input pair to a cyclic single-input pair.
        for (int i = 1; i < n; i++) {
            var stateResidual = orthogonalResidual(basis, matrix.matmul(current));
            var inputResidual = orthogonalResidual(basis, inputMatrix);
            var powers = inputResidual.mul(inputResidual).sum(0);
            var pivot = powers.argMax(0);
            var column = inputResidual.gather(pivot, 1).expandDims(1);
            var sign = Tensor.where(stateResidual.mul(column).sum().lessThan(real(0)), real(-1), real(1));
            var useInput = powers.gather(pivot, 0).greaterThan(stateResidual.mul(stateResidual).sum());
            var action = Tensor.where(useInput, sign, real(0));
            var control = channels.equalTo(pivot).cast(DataType.FLOAT64).mul(action).expandDims(1);
            feedback = feedback.add(control.mul(current.transpose()));
            var next = orthogonalResidual(basis, stateResidual.add(column.mul(action)));
            var pivotNorm = norm(next);
            pivotProduct = pivotProduct.mul(validPivot(pivotNorm));
            current = next.div(validPivot(pivotNorm));
            basis = Tensor.concat(1, basis, current);
        }
        var cyclic = matrix.add(inputMatrix.matmul(feedback));
        var eye = identity(n);
        // The last basis vector annihilates the first n−1 Krylov columns.
        var polynomial = eye;
        for (var pair : Zpk.realGroups(poles)) {
            var pole = pair.getFirst();
            var shift = cyclic.sub(eye.mul(real(pole.real()).div(aScale)));
            if (pair.size() == 1) polynomial = shift.matmul(polynomial);
            else {
                var imaginary = real(pole.imaginary()).div(aScale);
                polynomial = shift.matmul(shift).add(eye.mul(imaginary.mul(imaginary))).matmul(polynomial);
            }
        }
        var last = current.transpose().matmul(polynomial).div(pivotProduct);
        return direction.mul(last).sub(feedback).mul(aScale.div(bScale));
    }

    private static Tensor matrixPolynomial(Tensor matrix, Tensor eye, double[] coefficients) {
        var polynomial = eye;
        for (int i = 1; i < coefficients.length; i++) polynomial = matrix.matmul(polynomial).add(eye.mul(coefficients[i]));
        return polynomial;
    }

    private static Tensor orthogonalResidual(Tensor basis, Tensor values) {
        var transpose = basis.transpose();
        var residual = values.sub(basis.matmul(transpose.matmul(values)));
        return residual.sub(basis.matmul(transpose.matmul(residual)));
    }

    private static Tensor norm(Tensor values) { return values.mul(values).sum().sqrt(); }

    private static Tensor validPivot(Tensor pivot) {
        return Tensor.where(pivot.greaterThan(real(32 * Math.ulp(1.0))), pivot, real(Double.NaN));
    }

    /** State-space discretizations for a uniform sample period. */
    public enum Discretization {
        /** Exact transition for an input held constant between samples. */
        ZOH,
        /** Bilinear (Tustin) approximation. */
        TUSTIN,
        /** Explicit forward Euler approximation. */
        EULER,
        /** Implicit backward Euler approximation. */
        BACKWARD_EULER,
        /** Exact transition for an input interpolated linearly between samples. */
        FOH,
        /** Matches the sampled continuous impulse response, scaled by the sample period. */
        IMPULSE,
        /** Generalized bilinear transformation with an explicit weight alpha. */
        GBT
    }

    /**
     * Continuous dynamics {@code x' = A x + B u}, {@code y = C x + D u}.
     * The static matrix shapes are {@code [states, states]}, {@code [states, inputs]},
     * {@code [outputs, states]} and {@code [outputs, inputs]}. All must share FLOAT32 or FLOAT64.
     */
    public record Continuous(Tensor a, Tensor b, Tensor c, Tensor d) {
        public Continuous { validateMatrices(a, b, c, d); }

        /** Returns the transfer function from input zero to output zero. */
        public TransferFunction.Continuous toTransferFunction() { return toTransferFunction(0, 0); }

        /** Returns a transfer function for one zero-based input/output pair. */
        public TransferFunction.Continuous toTransferFunction(int input, int output) {
            var coefficients = TransferFunction.fromStateSpace(a, b, c, d, input, output);
            return new TransferFunction.Continuous(coefficients.numerator(), coefficients.denominator());
        }

        /** Samples the continuous dynamics exactly for zero-order hold using a native matrix exponential. */
        public Discrete discretize(double samplePeriod) {
            return discretize(samplePeriod, Discretization.ZOH);
        }

        /**
         * Discretizes the system with the selected method and a positive sample period in seconds.
         * FOH uses the causal state-space realization of a linearly interpolated input.
         * Tustin and backward Euler require their implicit matrix to be nonsingular.
         * IMPULSE requires zero direct feedthrough (absolute tolerance 1e-8).
         * A singular implicit solve or nonzero impulse feedthrough produces NaN coefficients on evaluation.
         * GBT requires the overload that takes alpha.
         */
        public Discrete discretize(double samplePeriod, Discretization method) {
            requirePeriod(samplePeriod);
            Objects.requireNonNull(method, "Discretization method");
            return switch (method) {
                case ZOH, FOH, IMPULSE -> hold(this, samplePeriod, method);
                case EULER -> bilinear(this, samplePeriod, 0);
                case TUSTIN -> bilinear(this, samplePeriod, .5);
                case BACKWARD_EULER -> bilinear(this, samplePeriod, 1);
                case GBT -> throw new IllegalArgumentException("GBT requires an explicit alpha in [0, 1]");
            };
        }

        /**
         * Discretizes with the supplied bilinear weight in [0, 1] for GBT.
         * Other methods use their usual conversion regardless of alpha.
         */
        public Discrete discretize(double samplePeriod, Discretization method, double alpha) {
            if (method != Discretization.GBT) return discretize(samplePeriod, method);
            requirePeriod(samplePeriod);
            if (!Double.isFinite(alpha) || alpha < 0 || alpha > 1)
                throw new IllegalArgumentException("GBT alpha must be finite and in [0, 1]");
            return bilinear(this, samplePeriod, alpha);
        }

        /** Simulates from rest on a uniform grid, holding each input through the next interval. */
        public Response simulate(Tensor input, double samplePeriod) { return discretize(samplePeriod).simulate(input); }

        /** Simulates on the same grid from a supplied state at time zero. */
        public Response simulate(Tensor input, double samplePeriod, Tensor initialState) {
            return discretize(samplePeriod).simulate(input, initialState);
        }

        /** Returns the unit step response on input zero. */
        public Response stepResponse(long samples, double samplePeriod) { return stepResponse(samples, samplePeriod, 0); }

        /** Returns the unit step response on the selected input with all other inputs zero. */
        public Response stepResponse(long samples, double samplePeriod, int channel) {
            return discretize(samplePeriod).stepResponse(samples, channel);
        }

        /** Returns the unit Dirac impulse response on input zero. */
        public ContinuousImpulse impulseResponse(long samples, double samplePeriod) {
            return impulseResponse(samples, samplePeriod, 0);
        }

        /** Returns the sampled regular response to a Dirac impulse and the separate feedthrough weights. */
        public ContinuousImpulse impulseResponse(long samples, double samplePeriod, int channel) {
            requireChannel(b, channel);
            var sampled = discretize(samplePeriod);
            var response = sampled.simulate(zeros(a.descriptor().dataType(), samples, size(b, 1)), b.select(1, channel));
            return new ContinuousImpulse(response.time(), response.output(), d.select(1, channel));
        }
    }

    /**
     * Discrete dynamics {@code x[k+1] = A x[k] + B u[k]}, {@code y[k] = C x[k] + D u[k]}.
     * Matrices have the same shapes and dtype rules as in {@link Continuous}.
     * The sample period is finite and positive, in seconds.
     */
    public record Discrete(Tensor a, Tensor b, Tensor c, Tensor d, double samplePeriod) {
        public Discrete {
            validateMatrices(a, b, c, d);
            requirePeriod(samplePeriod);
        }

        /** Returns the transfer function from input zero to output zero. */
        public TransferFunction.Discrete toTransferFunction() { return toTransferFunction(0, 0); }

        /** Returns a transfer function for one zero-based input/output pair with the same sampling period. */
        public TransferFunction.Discrete toTransferFunction(int input, int output) {
            var coefficients = TransferFunction.fromStateSpace(a, b, c, d, input, output);
            return new TransferFunction.Discrete(coefficients.numerator(), coefficients.denominator(), samplePeriod);
        }

        /** Simulates from rest on the system's sampling grid. */
        public Response simulate(Tensor input) { return simulate(input, zeros(a.descriptor().dataType(), size(a, 0))); }

        /**
         * Simulates from {@code initialState} of shape {@code [states]}.
         * The input is {@code [samples, inputs]}, or rank one for a single input.
         * Both use the matrix dtype. The time grid starts at zero seconds.
         */
        public Response simulate(Tensor input, Tensor initialState) {
            var type = a.descriptor().dataType();
            long inputs = size(b, 1);
            if (inputs == 1 && input.descriptor().shape().isRanked() && input.descriptor().shape().rank() == 1)
                input = input.expandDims(-1);
            var shape = input.descriptor().shape();
            if (!sameType(input, type) || !shape.isRanked() || shape.rank() != 2
                    || shape.dimension(1).staticSize().orElse(-1) != inputs)
                throw new IllegalArgumentException("LTI input must match the system dtype and have shape [samples, inputs]");
            if (!sameType(initialState, type) || !initialState.descriptor().shape().equals(Shape.of(size(a, 0))))
                throw new IllegalArgumentException("LTI initial state must match the system dtype and have shape [states]");

            var time = Tensor.iota(Shape.ofDimensions(shape.dimension(0)), 0, DataType.INT64)
                    .cast(DataType.FLOAT64).mul(samplePeriod);
            var state = Tensor.input(initialState.descriptor());
            var u = Tensor.input(type, Shape.of(inputs));
            var invariants = List.of(a, b, c, d);
            var formals = invariants.stream().map(value -> Tensor.input(value.descriptor())).toList();
            var next = formals.get(0).matmul(state).add(formals.get(1).matmul(u));
            var output = formals.get(2).matmul(state).add(formals.get(3).matmul(u));
            var body = new ScanBody(List.of(state), List.of(u), formals, List.of(next), List.of(output, state));
            var scan = ScanOps.apply(List.of(initialState), List.of(input), invariants, body, false);
            return new Response(time, scan.outputs().get(0), scan.outputs().get(1), scan.finalCarry().getFirst());
        }

        /** Returns the unit step response on input zero. */
        public Response stepResponse(long samples) { return stepResponse(samples, 0); }

        /** Returns the unit step response on the selected input with all other inputs zero. */
        public Response stepResponse(long samples, int channel) {
            var unit = channelVector(channel);
            return simulate(unit.expandDims(0).expand(Shape.of(samples, size(b, 1))));
        }

        /** Returns the unit-sample impulse response on input zero. */
        public Response impulseResponse(long samples) { return impulseResponse(samples, 0); }

        /** Returns the unit-sample impulse response on the selected input, including direct feedthrough at sample zero. */
        public Response impulseResponse(long samples, int channel) {
            var unit = channelVector(channel);
            var impulse = Tensor.iota(Shape.of(samples), 0, DataType.INT64).equalTo(integer(0));
            return simulate(impulse.cast(a.descriptor().dataType()).expandDims(1).mul(unit));
        }

        private Tensor channelVector(int channel) {
            requireChannel(b, channel);
            return Tensor.iota(Shape.of(size(b, 1)), 0, DataType.INT64).equalTo(integer(channel)).cast(a.descriptor().dataType());
        }
    }

    /**
     * Time in seconds (FLOAT64), output and pre-update state at every sample, and final state
     * after the last input interval. Pass the final state to the next block to continue simulation.
     */
    public record Response(Tensor time, Tensor output, Tensor states, Tensor finalState) {}

    /** Regular continuous response from time zero plus the weight of the Dirac impulse at each output. */
    public record ContinuousImpulse(Tensor time, Tensor output, Tensor feedthrough) {}

    private static Discrete hold(Continuous model, double period, Discretization method) {
        var type = model.a().descriptor().dataType();
        var matrix = model.a().cast(DataType.FLOAT64);
        long states = size(matrix, 0);
        if (states == 0) {
            return method == Discretization.IMPULSE ? sampledImpulse(model, matrix, period)
                    : new Discrete(model.a(), model.b(), model.c(), model.d(), period);
        }
        var scaling = iterate(List.of(real(period), integer(0)), List.of(matrix.abs().max()), args -> {
            var magnitude = args.get(2);
            return magnitude.isFinite().logicalAnd(magnitude.mul(args.get(0)).greaterThan(real(0.5 / states)));
        }, args -> List.of(args.get(0).mul(0.5), args.get(1).add(integer(1))));
        var step = scaling.getFirst();
        var scaledA = matrix.mul(step);
        var eye = identity(states);
        // The scaled matrix has infinity norm at most 1/2. Evaluate phi₁(z) = sum z^k/(k+1)!.
        var integral = holdSeries(scaledA, eye, 2);
        var ad = eye.add(scaledA.matmul(integral));
        if (method == Discretization.IMPULSE) {
            var transition = iterate(List.of(ad, scaling.get(1)), List.of(),
                    args -> args.get(1).greaterThan(integer(0)),
                    args -> List.of(args.get(0).matmul(args.get(0)), args.get(1).sub(integer(1)))).getFirst();
            return sampledImpulse(model, transition, period);
        }

        boolean linear = method == Discretization.FOH;
        var scaledB = model.b().cast(DataType.FLOAT64).mul(step);
        var bd = integral.matmul(scaledB);
        var initial = new ArrayList<>(List.of(ad, bd, scaling.get(1)));
        // The coefficient of the next input sample is h * phi₂(Ah) * B.
        if (linear) initial.add(holdSeries(scaledA, eye, 3).matmul(scaledB).mul(.5));
        // Doubling an interval composes its two identical held-input transitions.
        var result = iterate(initial, List.of(),
                args -> args.get(2).greaterThan(integer(0)), args -> {
                    var transition = args.get(0);
                    var input = args.get(1);
                    var doubled = new ArrayList<>(List.of(transition.matmul(transition), input.add(transition.matmul(input)),
                            args.get(2).sub(integer(1))));
                    if (linear) {
                        var weight = args.get(3);
                        // The midpoint input is the average of the two interval endpoints.
                        doubled.add(input.add(weight).add(transition.matmul(weight)).mul(.5));
                    }
                    return doubled;
                });
        ad = result.get(0);
        bd = result.get(1);
        var dd = model.d();
        if (linear) {
            var weight = result.get(3);
            // Shift the stored state by -weight*u[k] to remove dependency on u[k+1].
            bd = bd.sub(weight).add(ad.matmul(weight));
            dd = model.d().cast(DataType.FLOAT64).add(model.c().cast(DataType.FLOAT64).matmul(weight)).cast(type);
        }
        return new Discrete(ad.cast(type), bd.cast(type), model.c(), dd, period);
    }

    private static Discrete sampledImpulse(Continuous model, Tensor ad, double period) {
        var type = model.a().descriptor().dataType();
        var scaledB = model.b().cast(DataType.FLOAT64).mul(period);
        var bd = ad.matmul(scaledB);
        var dd = model.c().cast(DataType.FLOAT64).matmul(scaledB);
        var proper = model.d().cast(DataType.FLOAT64).abs().lessOrEqual(real(1e-8)).all();
        var invalid = real(Double.NaN).cast(type);
        return new Discrete(Tensor.where(proper, ad.cast(type), invalid), Tensor.where(proper, bd.cast(type), invalid),
                Tensor.where(proper, model.c(), invalid), Tensor.where(proper, dd.cast(type), invalid), period);
    }

    private static Tensor holdSeries(Tensor a, Tensor eye, int firstDivisor) {
        var integral = eye;
        for (int k = 17; k >= firstDivisor; k--) integral = eye.add(a.matmul(integral).div(k));
        return integral;
    }

    private static Discrete bilinear(Continuous model, double period, double alpha) {
        var type = model.a().descriptor().dataType();
        long states = size(model.a(), 0);
        if (states == 0) return new Discrete(model.a(), model.b(), model.c(), model.d(), period);
        var eye = identity(states);
        var scaledA = model.a().cast(DataType.FLOAT64).mul(period);
        var scaledB = model.b().cast(DataType.FLOAT64).mul(period);
        if (alpha == 0) return new Discrete(eye.add(scaledA).cast(type), scaledB.cast(type), model.c(), model.d(), period);

        var implicit = eye.sub(scaledA.mul(alpha));
        var numerator = alpha == 1 ? eye : eye.add(scaledA.mul(1 - alpha));
        var rhs = solve(implicit, Tensor.concat(1, numerator, scaledB));
        var bd = rhs.sliceAxis(1, states, states + size(model.b(), 1));
        var c = model.c().cast(DataType.FLOAT64);
        var cd = solve(implicit.transpose(), c.transpose()).transpose();
        var dd = model.d().cast(DataType.FLOAT64).add(c.matmul(bd).mul(alpha));
        return new Discrete(rhs.sliceAxis(1, 0, states).cast(type), bd.cast(type), cd.cast(type), dd.cast(type), period);
    }

    private static Tensor solve(Tensor matrix, Tensor rhs) {
        long states = size(matrix, 0);
        var augmented = Tensor.concat(1, matrix, rhs);
        var indices = Tensor.iota(Shape.of(states), 0, DataType.INT64);
        // Gauss–Jordan elimination with partial pivoting, applied to all right-hand sides together.
        var solved = iterate(List.of(augmented, integer(0)), List.of(indices),
                args -> args.get(1).lessThan(integer(states)), args -> {
                    var table = args.get(0);
                    var column = args.get(1);
                    var positions = args.get(2);
                    var entries = table.gather(column, 1);
                    var candidate = Tensor.where(positions.greaterOrEqual(column), entries.abs(), real(-1)).argMax(0);
                    var row = table.gather(candidate, 0);
                    var pivot = row.gather(column, 0);
                    var normalized = row.div(Tensor.where(pivot.equalTo(real(0)), real(Double.NaN), pivot));
                    var replaced = Tensor.where(positions.equalTo(candidate).expandDims(1), table.gather(column, 0), table);
                    var eliminated = replaced.sub(replaced.gather(column, 1).expandDims(1).mul(normalized));
                    var next = Tensor.where(positions.equalTo(column).expandDims(1), normalized, eliminated);
                    return List.of(next, column.add(integer(1)));
                }).getFirst();
        return solved.sliceAxis(1, states, states + size(rhs, 1));
    }

    static Tensor identity(long states) {
        var index = Tensor.iota(Shape.of(states), 0, DataType.INT64);
        return Tensor.where(index.expandDims(0).equalTo(index.expandDims(1)), real(1), real(0));
    }

    static List<Tensor> iterate(List<Tensor> carry, List<Tensor> invariants,
                                        Function<List<Tensor>, Tensor> condition, Function<List<Tensor>, List<Tensor>> step) {
        var signature = Stream.concat(carry.stream(), invariants.stream()).map(Tensor::descriptor).toList();
        var conditional = signature.stream().map(Tensor::input).toList();
        var body = signature.stream().map(Tensor::input).toList();
        return While.apply(carry, invariants, FunctionBody.recomputing(conditional, List.of(condition.apply(conditional))),
                FunctionBody.recomputing(body, step.apply(body)));
    }

    private static void validateMatrices(Tensor a, Tensor b, Tensor c, Tensor d) {
        var type = a.descriptor().dataType();
        for (var matrix : List.of(a, b, c, d)) {
            var shape = matrix.descriptor().shape();
            if ((type != DataType.FLOAT32 && type != DataType.FLOAT64) || !sameType(matrix, type)
                    || !shape.isFullyStatic() || shape.rank() != 2)
                throw new IllegalArgumentException("LTI matrices must be static rank-two tensors of the same FLOAT32 or FLOAT64 dtype");
        }
        long states = size(a, 0);
        long inputs = size(b, 1);
        long outputs = size(c, 0);
        if (inputs < 1 || outputs < 1 || size(a, 1) != states || size(b, 0) != states
                || size(c, 1) != states || size(d, 0) != outputs || size(d, 1) != inputs)
            throw new IllegalArgumentException("Expected LTI shapes [states,states], [states,inputs], [outputs,states], [outputs,inputs]");
    }

    private static boolean sameType(Tensor value, DataType type) {
        return !value.descriptor().hasLogicalFormat() && value.descriptor().dataType() == type;
    }

    static void requirePeriod(double period) {
        if (!Double.isFinite(period) || period <= 0) throw new IllegalArgumentException("LTI sample period must be finite and positive");
    }

    private static void requireChannel(Tensor b, int channel) {
        if (channel < 0 || channel >= size(b, 1)) throw new IllegalArgumentException("LTI input channel is out of range: " + channel);
    }

    private static long size(Tensor tensor, int axis) { return tensor.descriptor().shape().dimension(axis).staticSize().orElseThrow(); }
    private static Tensor zeros(DataType type, long... shape) { return Tensor.full(Shape.of(shape), ScalarValue.zero(type)); }
    private static Tensor real(double value) { return Tensor.scalar(ScalarValue.float64(value)); }
}
