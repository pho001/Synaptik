package io.github.pho001.synaptik.ml;

import io.github.pho001.synaptik.ml.FittedModels.Classification;
import io.github.pho001.synaptik.ml.FittedModels.ScoreTransform;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.While;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.List;

import static io.github.pho001.synaptik.ml.FittedModels.require;

/** Prediction for fitted support-vector and linear-margin models. */
public final class FittedSvm {
    private FittedSvm() {}

    public enum KernelType { LINEAR, POLY, RBF, SIGMOID }
    public enum Regression { MARGIN, ONE_CLASS_SIGN }

    /** Margin-to-score policy. The text policy preserves votes and uses the binary one-margin writer. */
    private enum ClassificationPolicy { INTEGER_LABELS, TEXT_ORDINALS }

    /** Fitted kernel parameters: gamma, additive offset, and polynomial degree. */
    public record Kernel(KernelType type, float gamma, float offset, int degree) {
        Tensor evaluate(Tensor x, Tensor vectors) {
            var dtype = x.descriptor().dataType();
            if (type == KernelType.RBF) {
                var difference = x.expandDims(1).sub(vectors);
                return difference.mul(difference).sum(-1).mul(scalar(dtype, -gamma)).exp();
            }
            var dot = x.matmul(vectors.transpose());
            if (type == KernelType.LINEAR) return dot;
            var scaled = dot.mul(scalar(dtype, gamma)).add(scalar(dtype, offset));
            return type == KernelType.POLY ? scaled.pow(scalar(dtype, degree)) : scaled.tanh();
        }
    }

    /** Coefficients, intercepts and support vectors use row-major fitted parameter order. */
    public record Parameters(List<Float> coefficients, List<Float> rho, List<Float> supports,
                             Kernel kernel, ScoreTransform scoreTransform) {
        public Parameters {
            coefficients = List.copyOf(coefficients);
            rho = List.copyOf(rho);
            supports = List.copyOf(supports);
            java.util.Objects.requireNonNull(kernel, "kernel");
            java.util.Objects.requireNonNull(scoreTransform, "scoreTransform");
        }
        Tensor linear(Tensor x, int rows) {
            require(supports.isEmpty(), "SVM requires support counts when support_vectors are supplied");
            require(rho.size() == 1, "SVM linear layout requires exactly one rho");
            return applyWeights(x, coefficients, rows, "SVM coefficients").add(scalar(x.descriptor().dataType(), rho.getFirst()));
        }

        Tensor kernels(Tensor x, int count) {
            int width = width(supports, count, "SVM support_vectors");
            x = featureWidth(x, width, "SVM support_vectors");
            var vectors = vector(supports, x.descriptor().dataType()).reshape(count, width);
            return kernel.evaluate(x, vectors);
        }

        Tensor transform(Tensor scores) {
            return FittedModels.transform(scores, scoreTransform).cast(DataType.FLOAT32);
        }
    }

    private static Tensor matrix(Tensor input) {
        var shape = FittedModels.vectorOrMatrix(input, "SVM");
        var x = FittedModels.computationInput(input);
        return shape.rank() == 1 ? x.expandDims(0) : x;
    }

    public static Tensor regress(Tensor input, Parameters model, long supports, Regression regression) {
        var x = matrix(input);
        require(supports >= 0 && supports <= model.supports().size(), "Invalid SVMRegressor n_supports");
        Tensor scores;
        if (supports == 0) {
            scores = model.linear(x, 1);
        } else {
            require(model.rho().size() == 1 && model.coefficients().size() == supports,
                    "SVMRegressor requires one rho and one coefficient per support vector");
            scores = applyWeights(model.kernels(x, (int) supports), model.coefficients(), 1,
                    "SVMRegressor coefficients").add(scalar(x.descriptor().dataType(), model.rho().getFirst()));
        }
        if (regression == Regression.ONE_CLASS_SIGN) {
            var type = scores.descriptor().dataType();
            scores = Tensor.where(scores.greaterThan(real(type, 0)), real(type, 1), real(type, -1));
        }
        return model.transform(scores);
    }

    /** Integer label predictions. Scores may be calibrated but the chosen class still comes from voting. */
    public static Classification classify(Tensor input, Parameters model, List<Long> counts, List<Long> labels,
                                          List<Float> probA, List<Float> probB) {
        var result = classifyIndices(input, model, counts, labels.size(), probA, probB, ClassificationPolicy.INTEGER_LABELS);
        var predicted = labels.size() == 1
                ? Tensor.scalar(ScalarValue.int64(labels.getFirst())).expand(result.labels().descriptor().shape())
                : FittedModels.integerVector(labels).gather(result.labels(), 0);
        return new Classification(predicted, result.scores());
    }

    /** Text-label score policy; project the returned ordinals onto the fitted label vocabulary. */
    public static Classification classifyOrdinals(Tensor input, Parameters model, List<Long> counts, int classes,
                                                  List<Float> probA, List<Float> probB) {
        return classifyIndices(input, model, counts, classes, probA, probB, ClassificationPolicy.TEXT_ORDINALS);
    }

    private static Classification classifyIndices(Tensor input, Parameters model, List<Long> counts, int classes,
                                                   List<Float> probA, List<Float> probB, ClassificationPolicy policy) {
        var x = matrix(input);
        boolean strings = policy == ClassificationPolicy.TEXT_ORDINALS;
        require(classes > 0, "SVMClassifier requires at least one class label");
        require(counts.isEmpty() || counts.size() == classes,
                "SVMClassifier vectors_per_class must contain one count per class");
        var starts = new int[classes + 1];
        if (!counts.isEmpty()) {
            for (int i = 0; i < classes; i++) {
                long count = counts.get(i);
                require(count >= 0 && count <= model.supports().size() - starts[i], "Invalid SVMClassifier support vector count");
                starts[i + 1] = starts[i] + (int) count;
            }
        }
        require(probA.size() == probB.size(), "SVMClassifier prob_a and prob_b must have equal lengths");
        boolean probabilities = !probA.isEmpty();
        boolean svc = starts[classes] != 0;
        require(!svc || classes >= 2,
                "SVMClassifier support vectors require at least two classes; one-class support-vector models use SVMRegressor");
        Tensor decision, scores;
        if (svc) {
            var pairwise = pairwise(x, model, starts);
            decision = pairwise.votes();
            scores = pairwise.scores();
            if (probabilities) {
                require(probA.size() == model.rho().size(), "SVMClassifier requires one Platt parameter pair per class pair");
                scores = probabilities(scores, classes, probA, probB);
            } else if (strings && classes == 2) {
                return new Classification(FittedModels.firstMaximum(decision), binaryStringScores(model, scores));
            } else if (classes == 2 && model.scoreTransform() != ScoreTransform.PROBIT) {
                // Binary SVC stores a single margin with positive sign favoring the first class.
                // ONNX expands it to [-margin, margin] before transforming the two output columns.
                scores = Tensor.concat(1, scores.neg(), scores);
            }
        } else {
            require(!probabilities, "SVMClassifier Platt probabilities require support vectors");
            decision = scores = model.linear(x, classes);
        }
        if (classes == 1) {
            // With one declared class there is no pairwise vote or binary decision.
            var label = Tensor.scalar(ScalarValue.int64(0));
            var predicted = label.expand(Shape.ofDimensions(x.descriptor().shape().dimension(0)));
            var result = switch (model.scoreTransform()) {
                // The historical one-score writer only applies PROBIT without a second score.
                case NONE, LOGISTIC, SOFTMAX, SOFTMAX_ZERO -> scores.cast(DataType.FLOAT32);
                case PROBIT -> svmProbit(model, scores);
            };
            return new Classification(predicted, result);
        }
        var indices = FittedModels.firstMaximum(decision);
        if (strings) return new Classification(indices, model.transform(scores));
        if (classes == 2 && !probabilities && model.coefficients().stream().allMatch(value -> value >= 0)) {
            // One of the two classes always wins a binary SVC vote, meeting the positive-weight threshold.
            var best = decision.max(1);
            var positive = best.greaterOrEqual(svc ? Tensor.scalar(ScalarValue.int32(1)) : real(best.descriptor().dataType(), 0.5));
            indices = Tensor.where(positive, Tensor.scalar(ScalarValue.int64(1)), indices);
        }
        return new Classification(indices, model.transform(scores));
    }

    private static Tensor binaryStringScores(Parameters model, Tensor margin) {
        var type = margin.descriptor().dataType();
        var one = real(type, 1);
        // Binary string SVC keeps the vote winner. Only NONE and LOGISTIC transform
        // the two signed scores; the other transforms use the one-margin writer.
        return switch (model.scoreTransform()) {
            case NONE, LOGISTIC -> model.transform(Tensor.concat(1, margin.neg(), margin));
            case SOFTMAX, SOFTMAX_ZERO -> Tensor.concat(1, one.sub(margin), margin).cast(DataType.FLOAT32);
            case PROBIT -> Tensor.concat(1, svmProbit(model, margin), margin.cast(DataType.FLOAT32));
        };
    }

    private static Tensor svmProbit(Parameters model, Tensor scores) {
        var type = scores.descriptor().dataType();
        return Tensor.where(scores.equalTo(real(type, 1)), real(DataType.FLOAT32, Double.POSITIVE_INFINITY),
                Tensor.where(scores.equalTo(real(type, 0)), real(DataType.FLOAT32, Double.NEGATIVE_INFINITY),
                        model.transform(scores)));
    }

    private record Pairwise(Tensor scores, Tensor votes) {}

    private static Pairwise pairwise(Tensor x, Parameters model, int[] starts) {
        int classes = starts.length - 1;
        int supports = starts[classes];
        require(model.rho().size() == (long) classes * (classes - 1) / 2,
                "SVMClassifier SVC requires one rho per class pair");
        require(model.coefficients().size() == (long) (classes - 1) * supports,
                "SVMClassifier SVC requires one coefficient block per other class");
        var type = x.descriptor().dataType();
        var kernels = model.kernels(x, supports);
        var weights = vector(model.coefficients(), type).reshape(classes - 1, supports);
        var terms = new Tensor[classes];
        // Each support vector contributes only to pairs involving its class. Evaluate that class's
        // coefficients as a block instead of constructing a dense, mostly zero pairwise weight matrix.
        for (int i = 0; i < classes; i++) {
            int start = starts[i], end = starts[i + 1];
            if (start != end) terms[i] = columns(kernels, start, end).matmul(columns(weights, start, end).transpose());
        }
        var margins = new Tensor[model.rho().size()];
        var votes = new Tensor[classes];
        int pair = 0;
        for (int i = 0; i < classes; i++) {
            for (int j = i + 1; j < classes; j++) {
                Tensor margin = real(type, model.rho().get(pair));
                if (terms[i] != null) margin = margin.add(terms[i].select(1, j - 1));
                if (terms[j] != null) margin = margin.add(terms[j].select(1, i));
                if (terms[i] == null && terms[j] == null) {
                    margin = margin.expand(Shape.ofDimensions(x.descriptor().shape().dimension(0)));
                }
                margins[pair++] = margin;
                var firstWins = margin.greaterThan(real(type, 0));
                votes[i] = addVote(votes[i], firstWins);
                votes[j] = addVote(votes[j], firstWins.logicalNot());
            }
        }
        return new Pairwise(Tensor.stack(1, margins), Tensor.stack(1, votes));
    }

    private static Tensor addVote(Tensor current, Tensor won) {
        var vote = won.cast(DataType.INT32);
        return current == null ? vote : current.add(vote);
    }

    private static Tensor probabilities(Tensor scores, int classes, List<Float> probA, List<Float> probB) {
        var type = scores.descriptor().dataType();
        var batch = scores.descriptor().shape().dimension(0);
        var one = real(type, 1);
        var pairwise = scores.mul(vector(probA, type)).add(vector(probB, type)).neg().sigmoid()
                .maximum(scalar(type, 1e-7)).minimum(scalar(type, 1 - 1e-7));
        var entries = new Tensor[Math.multiplyExact(classes, classes)];
        var zero = real(type, 0).expand(Shape.ofDimensions(batch));
        int pair = 0;
        for (int i = 0; i < classes; i++) {
            entries[i * classes + i] = zero;
            for (int j = i + 1; j < classes; j++) {
                var r = pairwise.select(1, pair++);
                entries[i * classes + j] = r;
                entries[j * classes + i] = one.sub(r);
            }
        }
        var r = Tensor.stack(1, entries).reshape(Shape.ofDimensions(batch, new StaticDimension(classes), new StaticDimension(classes)));
        var rt = r.permute(0, 2, 1);
        var classIds = Tensor.iota(Shape.of(classes), 0, DataType.INT64);
        var diagonal = classIds.expandDims(1).equalTo(classIds);
        // Wu–Lin–Weng method 2, as used by libsvm. ONNX 1.23.2's Python evaluator
        // accidentally broadcasts a dot product across the upper triangle rather than using each pair's product.
        var q = Tensor.where(diagonal, rt.mul(rt).sum(2, true), r.mul(rt).neg());
        return couple(q, classes, Shape.ofDimensions(batch, new StaticDimension(classes)));
    }

    private static Tensor couple(Tensor q, int classes, Shape probabilityShape) {
        var type = q.descriptor().dataType();
        var initial = List.of(Tensor.scalar(ScalarValue.int64(0)), Tensor.scalar(ScalarValue.bool(true)),
                Tensor.full(probabilityShape, scalar(type, 1.0 / classes)));
        var condition = List.of(Tensor.input(initial.get(0).descriptor()), Tensor.input(initial.get(1).descriptor()),
                Tensor.input(initial.get(2).descriptor()), Tensor.input(q.descriptor()));
        var test = condition.get(0).lessThan(Tensor.scalar(ScalarValue.int64(Math.max(100, classes))))
                .logicalAnd(condition.get(1));
        var formals = condition.stream().map(value -> Tensor.input(value.descriptor())).toList();
        var matrix = formals.get(3);
        var original = formals.get(2);
        var p = original;
        var qp = matrix.matmul(p.expandDims(-1)).squeeze(-1);
        var pqp = p.mul(qp).sum(1, true);
        var active = qp.sub(pqp).abs().max(1, true).greaterOrEqual(real(type, 0.005 / classes));
        var one = real(type, 1);
        var classIds = Tensor.iota(Shape.of(classes), 0, DataType.INT64);
        for (int i = 0; i < classes; i++) {
            var row = matrix.select(1, i);
            var qtt = row.select(1, i).expandDims(1);
            var qpt = qp.select(1, i).expandDims(1);
            var diff = pqp.sub(qpt).div(qtt);
            var scale = one.add(diff);
            pqp = pqp.add(diff.mul(diff.mul(qtt).add(qpt.add(qpt)))).div(scale.mul(scale));
            var selected = classIds.equalTo(Tensor.scalar(ScalarValue.int64(i)));
            p = Tensor.where(selected, p.add(diff), p).div(scale);
            qp = qp.add(row.mul(diff)).div(scale);
        }
        var next = List.of(formals.getFirst().add(ScalarValue.int64(1)), active.any(), Tensor.where(active, p, original));
        return While.apply(initial, List.of(q), new FunctionBody(condition, List.of(test)), new FunctionBody(formals, next)).get(2);
    }

    private static Tensor applyWeights(Tensor x, List<Float> weights, int rows, String description) {
        int width = width(weights, rows, description);
        var matrix = vector(weights, x.descriptor().dataType()).reshape(rows, width).transpose();
        return featureWidth(x, width, description).matmul(matrix);
    }

    private static int width(List<Float> values, int rows, String description) {
        require(!values.isEmpty() && values.size() % rows == 0, description + " must contain equal nonempty blocks");
        return values.size() / rows;
    }

    private static Tensor featureWidth(Tensor x, int width, String description) {
        var shape = x.descriptor().shape();
        if (shape.dimension(1) instanceof StaticDimension extent) {
            require(extent.size() == width, description + " width must match the input feature dimension");
            return x;
        }
        // Pin the feature width before broadcasting RBF inputs or using a symbolic contracting axis.
        return x.reshape(Shape.ofDimensions(shape.dimension(0), new StaticDimension(width)));
    }

    private static Tensor columns(Tensor matrix, int start, int end) {
        return matrix.slice(new long[]{start}, new long[]{end}, new int[]{1}, new long[]{1});
    }

    private static Tensor vector(List<Float> values, DataType type) {
        return Tensor.stack(0, values.stream().map(value -> real(type, value)).toArray(Tensor[]::new));
    }

    private static Tensor real(DataType type, double value) {
        return Tensor.scalar(scalar(type, value));
    }

    private static ScalarValue scalar(DataType type, double value) {
        return type == DataType.FLOAT64 ? ScalarValue.float64(value) : ScalarValue.float32((float) value);
    }
}
