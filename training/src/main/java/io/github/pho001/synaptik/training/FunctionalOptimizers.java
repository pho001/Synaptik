package io.github.pho001.synaptik.training;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;
import java.util.function.Function;

/**
 * Pure optimizer expressions over explicit parameters, gradients and history. No gradient is
 * computed and nothing is updated in place. Each call returns one result per input, in input order.
 *
 * <p>Each input tuple uses one FLOAT32 or FLOAT64 type and supports elementwise broadcasting.
 * Different tuples may use different types. The scalar floating learning rate is converted to
 * each tuple's type before its arithmetic; the update count is a scalar INT64. Optimizer
 * arithmetic does not participate in ambient autocasting.
 */
public final class FunctionalOptimizers {
    private FunctionalOptimizers() {}

    /** One parameter, its gradient, and its accumulated square (Adagrad) or velocity (Momentum). */
    public record Input(Tensor parameter, Tensor gradient, Tensor history) {
        public Input {
            var dtype = parameterType(parameter);
            requireType(gradient, dtype, "gradient");
            requireType(history, dtype, "history");
        }
    }

    /** The new parameter and its new accumulated square (Adagrad) or velocity (Momentum). */
    public record Update(Tensor parameter, Tensor history) {}

    /** One parameter, its gradient, and its first and second moment estimates. */
    public record AdamInput(Tensor parameter, Tensor gradient, Tensor firstMoment, Tensor secondMoment) {
        public AdamInput {
            var dtype = parameterType(parameter);
            requireType(gradient, dtype, "gradient");
            requireType(firstMoment, dtype, "first moment");
            requireType(secondMoment, dtype, "second moment");
        }
    }

    /** The new parameter and its new first and second moments. */
    public record AdamUpdate(Tensor parameter, Tensor firstMoment, Tensor secondMoment) {}

    /** Adagrad with time-decayed rate, coupled L2 regularization and epsilon outside the root. */
    public record Adagrad(double decayFactor, double epsilon, double l2) {
        public List<Update> apply(Tensor rate, Tensor iteration, List<Input> inputs) {
            validateControls(rate, iteration);
            return applyByType(inputs, Input::parameter, dtype -> {
                var one = Tensor.scalar(scalar(dtype, 1));
                var adjusted = rate.cast(dtype).div(one.add(iteration.cast(dtype).mul(scalar(dtype, decayFactor))));
                var regularization = scalar(dtype, l2);
                var stabilization = scalar(dtype, epsilon);
                return input -> {
                    var gradient = input.gradient().add(input.parameter().mul(regularization));
                    var next = input.history().add(gradient.mul(gradient));
                    return new Update(input.parameter().sub(adjusted.mul(gradient).div(next.sqrt().add(stabilization))), next);
                };
            });
        }
    }

    /** Adam with coupled L2 and post-update shrinkage. Bias correction applies only at positive steps. */
    public record Adam(double alpha, double beta, double epsilon, double l2, double postUpdateShrinkage) {
        public List<AdamUpdate> apply(Tensor rate, Tensor iteration, List<AdamInput> inputs) {
            validateControls(rate, iteration);
            var positive = positiveStep(iteration);
            var exponent = iteration.maximum(ScalarValue.int64(1));
            return applyByType(inputs, AdamInput::parameter, dtype -> {
                var castRate = rate.cast(dtype);
                var power = exponent.cast(dtype);
                var one = Tensor.scalar(scalar(dtype, 1));
                var firstDecay = scalar(dtype, alpha);
                var secondDecay = scalar(dtype, beta);
                var adjusted = Tensor.where(positive,
                        castRate.mul(one.sub(Tensor.scalar(secondDecay).pow(power)).sqrt())
                                .div(one.sub(Tensor.scalar(firstDecay).pow(power))), castRate);
                var firstWeight = scalar(dtype, 1.0 - alpha);
                var secondWeight = scalar(dtype, 1.0 - beta);
                var regularization = scalar(dtype, l2);
                var stabilization = scalar(dtype, epsilon);
                var shrinkage = scalar(dtype, 1.0 - postUpdateShrinkage);
                return input -> {
                    var gradient = input.gradient().add(input.parameter().mul(regularization));
                    var first = input.firstMoment().mul(firstDecay).add(gradient.mul(firstWeight));
                    var second = input.secondMoment().mul(secondDecay).add(gradient.mul(gradient).mul(secondWeight));
                    var parameter = input.parameter().sub(adjusted.mul(first.div(second.sqrt().add(stabilization)))).mul(shrinkage);
                    return new AdamUpdate(parameter, first, second);
                };
            });
        }
    }

    /** Selects whether the update direction is the velocity or a Nesterov lookahead. */
    public enum MomentumMode { STANDARD, NESTEROV }

    /** Momentum with coupled L2 and a current-gradient scale of one at nonpositive steps. */
    public record Momentum(double alpha, double beta, double l2, MomentumMode mode) {
        public Momentum {
            Objects.requireNonNull(mode, "mode");
        }

        public List<Update> apply(Tensor rate, Tensor iteration, List<Input> inputs) {
            validateControls(rate, iteration);
            var positive = positiveStep(iteration);
            return applyByType(inputs, Input::parameter, dtype -> {
                var castRate = rate.cast(dtype);
                var decay = scalar(dtype, alpha);
                var regularization = scalar(dtype, l2);
                var scale = Tensor.where(positive, Tensor.scalar(scalar(dtype, beta)), Tensor.scalar(scalar(dtype, 1)));
                return input -> {
                    var gradient = input.gradient().add(input.parameter().mul(regularization));
                    var velocity = input.history().mul(decay).add(scale.mul(gradient));
                    var direction = mode == MomentumMode.NESTEROV ? gradient.add(velocity.mul(decay)) : velocity;
                    return new Update(input.parameter().sub(castRate.mul(direction)), velocity);
                };
            });
        }
    }

    private static <I, O> List<O> applyByType(List<I> inputs, Function<I, Tensor> parameter,
                                             Function<DataType, Function<I, O>> prepare) {
        if (Autocast.isEnabled()) return Autocast.disabled().call(() -> applyByType(inputs, parameter, prepare));
        if (inputs.isEmpty()) throw new IllegalArgumentException("Expected at least one optimizer parameter");
        var results = new ArrayList<O>(inputs.size());
        // Share the scalar update expressions among all tuples of each precision.
        Function<I, O> fp32 = null, fp64 = null;
        for (var input : inputs) {
            if (parameter.apply(input).descriptor().dataType() == DataType.FLOAT32) {
                if (fp32 == null) fp32 = prepare.apply(DataType.FLOAT32);
                results.add(fp32.apply(input));
            } else {
                if (fp64 == null) fp64 = prepare.apply(DataType.FLOAT64);
                results.add(fp64.apply(input));
            }
        }
        return Collections.unmodifiableList(results);
    }

    private static void validateControls(Tensor rate, Tensor iteration) {
        var learningRate = rate.descriptor();
        var step = iteration.descriptor();
        if (!floating(learningRate.dataType()) || !learningRate.shape().equals(Shape.scalar())
                || step.dataType() != DataType.INT64 || !step.shape().equals(Shape.scalar())) {
            throw new IllegalArgumentException("Expected a FLOAT32 or FLOAT64 scalar learning rate and INT64 scalar step");
        }
    }

    private static DataType parameterType(Tensor parameter) {
        var dtype = parameter.descriptor().dataType();
        if (!floating(dtype)) throw new IllegalArgumentException("Optimizer parameter must be FLOAT32 or FLOAT64");
        return dtype;
    }

    private static void requireType(Tensor tensor, DataType dtype, String name) {
        if (tensor.descriptor().dataType() != dtype) {
            throw new IllegalArgumentException("Optimizer " + name + " must have the same dtype as its parameter: " + dtype);
        }
    }

    private static boolean floating(DataType type) {
        return type == DataType.FLOAT32 || type == DataType.FLOAT64;
    }

    private static Tensor positiveStep(Tensor iteration) {
        return iteration.greaterThan(Tensor.scalar(ScalarValue.int64(0)));
    }

    private static ScalarValue scalar(DataType dtype, double value) {
        return dtype == DataType.FLOAT32 ? ScalarValue.float32((float) value) : ScalarValue.float64(value);
    }
}
