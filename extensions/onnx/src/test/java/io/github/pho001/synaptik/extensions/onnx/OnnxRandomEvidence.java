package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Set;

/** Distribution checks shared by the native and reimport stages, never by the implementation. */
record OnnxRandomEvidence(Kind kind, NodeProto parameters) {
    // Keep the classification and statistical contract in sync with tools/random_reference.py.
    static final String POLICY = "synaptik-onnx-random-v1";
    private static final int MIN_SAMPLES = 256;
    private static final int BUCKETS = 8;
    private static final double[] UNIFORM_CDF = {0.25, 0.5, 0.75};
    private static final double[] NORMAL_CUTOFFS = {-3, -2, -1, 0, 1, 2, 3};
    private static final double[] NORMAL_CDF = {0.001349898, 0.022750132, 0.158655254, 0.5,
            0.841344746, 0.977249868, 0.998650102};
    private static final Set<String> EXPANDED_BERNOULLI = Set.of(
            "test_bernoulli_expanded", "test_bernoulli_double_expanded", "test_bernoulli_seed_expanded");
    private static final Set<String> UNIFORM_ATTRIBUTES = Set.of("low", "high", "dtype", "seed");

    enum Kind {
        BERNOULLI, COMPLEMENT_BERNOULLI, MULTINOMIAL, UNIFORM, UNIFORM_LIKE, NORMAL, NORMAL_LIKE
    }

    static OnnxRandomEvidence classify(Path source, ModelProto model, List<ValueInfoProto> inputs) {
        var graph = model.getGraph();
        var nodes = graph.getNodeList();
        if (graph.getOutputCount() != 1 || !graph.getOutput(0).getType().hasTensorType()
                || inputs.stream().anyMatch(port -> !port.getType().hasTensorType())
                || nodes.stream().anyMatch(node -> !node.getDomain().isEmpty() && !node.getDomain().equals("ai.onnx")))
            return null;
        var in = inputs.stream().map(ValueInfoProto::getName).toList();
        var out = List.of(graph.getOutput(0).getName());
        if (nodes.size() == 1) {
            var node = nodes.getFirst();
            var kind = switch (node.getOpType()) {
                case "Bernoulli" -> Kind.BERNOULLI;
                case "Multinomial" -> Kind.MULTINOMIAL;
                case "RandomUniform" -> Kind.UNIFORM;
                case "RandomUniformLike" -> Kind.UNIFORM_LIKE;
                case "RandomNormal" -> Kind.NORMAL;
                case "RandomNormalLike" -> Kind.NORMAL_LIKE;
                default -> null;
            };
            if (kind != null && in.size() == (kind == Kind.UNIFORM || kind == Kind.NORMAL ? 0 : 1)
                    && node.getInputList().equals(in) && node.getOutputList().equals(out))
                return new OnnxRandomEvidence(kind, node);
            return null;
        }
        var directory = source.getParent();
        if (nodes.size() != 3 || in.size() != 1 || directory == null || directory.getParent() == null
                || !directory.getParent().endsWith("node") || !EXPANDED_BERNOULLI.contains(directory.getFileName().toString()))
            return null;
        var uniform = nodes.get(0);
        var compare = nodes.get(1);
        var cast = nodes.get(2);
        int inputType = inputs.getFirst().getType().getTensorType().getElemType();
        int outputType = graph.getOutput(0).getType().getTensorType().getElemType();
        if (!uniform.getOpType().equals("RandomUniformLike") || !uniform.getInputList().equals(in)
                || uniform.getOutputCount() != 1 || uniform.getOutput(0).isEmpty()
                || uniform.getAttributeList().stream().anyMatch(a -> !UNIFORM_ATTRIBUTES.contains(a.getName()))
                || real(uniform, "low", 0) != 0 || real(uniform, "high", 1) != 1
                || integer(uniform, "dtype", inputType) != inputType
                || !compare.getInputList().equals(List.of(uniform.getOutput(0), in.getFirst()))
                || compare.getOutputCount() != 1 || compare.getOutput(0).isEmpty() || compare.getAttributeCount() != 0
                || !cast.getOpType().equals("Cast") || !cast.getInputList().equals(compare.getOutputList())
                || !cast.getOutputList().equals(out) || cast.getAttributeCount() != 1
                || integer(cast, "to", 0) != outputType)
            return null;
        // The pinned expansions use Greater(U, p), unlike standalone Bernoulli(p).
        return switch (compare.getOpType()) {
            case "Greater" -> new OnnxRandomEvidence(Kind.COMPLEMENT_BERNOULLI, cast);
            case "Less" -> new OnnxRandomEvidence(Kind.BERNOULLI, cast);
            default -> null;
        };
    }

    void compare(List<HostValue> inputs, HostValue actual) {
        var input = inputs.isEmpty() ? null : inputs.getFirst();
        var format = OnnxTensor.of(actual.descriptor().dataType());
        long dtype = switch (kind) {
            case UNIFORM, NORMAL -> OnnxTensor.FLOAT32.number;
            case MULTINOMIAL -> OnnxTensor.INT32.number;
            default -> OnnxTensor.of(input.descriptor().dataType()).number;
        };
        require(format.number == integer(parameters, parameters.getOpType().equals("Cast") ? "to" : "dtype", dtype),
                kind + " output dtype differs from operator");
        var shape = switch (kind) {
            case UNIFORM, NORMAL -> Shape.of(attr(parameters, "shape").getIntsList().stream().mapToLong(Long::longValue).toArray());
            case MULTINOMIAL -> {
                var dims = input.descriptor().shape().toLongArray();
                require(dims.length == 2 && dims[1] > 0, "Multinomial needs a rank-two input with at least one class");
                yield Shape.of(dims[0], integer(parameters, "sample_size", 1));
            }
            default -> input.descriptor().shape();
        };
        require(actual.descriptor().shape().equals(shape), kind + " output shape differs from operator: " + shape);
        var samples = bytes(actual);
        switch (kind) {
            case BERNOULLI, COMPLEMENT_BERNOULLI -> bernoulli(input, format, samples, kind == Kind.COMPLEMENT_BERNOULLI);
            case MULTINOMIAL -> multinomial(input, shape, format, samples);
            case UNIFORM, UNIFORM_LIKE -> continuous(format, samples, true, real(parameters, "low", 0), real(parameters, "high", 1));
            case NORMAL, NORMAL_LIKE -> continuous(format, samples, false, real(parameters, "mean", 0), real(parameters, "scale", 1));
        }
    }

    private static void bernoulli(HostValue input, OnnxTensor format, ByteBuffer output, boolean complement) {
        var probability = bytes(input);
        var inputFormat = OnnxTensor.of(input.descriptor().dataType());
        var groups = new Frequency[BUCKETS + 1];
        Arrays.setAll(groups, ignored -> new Frequency());
        for (int i = 0; output.hasRemaining(); i++) {
            double p = OnnxConformance.floating(inputFormat, probability);
            double got = number(format, output);
            if (!(p >= 0 && p <= 1))
                throw new IllegalStateException("Invalid Bernoulli probability at element " + i);
            if (got != 0 && got != 1)
                throw new IllegalStateException("Bernoulli sample outside {0,1} at element " + i);
            boolean success = got == (complement ? 0 : 1);
            if (p == 0 || p == 1) {
                if (success != (p == 1))
                    throw new IllegalStateException("Bernoulli probability endpoint differs at element " + i);
                continue;
            }
            groups[Math.min(BUCKETS - 1, (int) (p * BUCKETS))].add(p, success);
            groups[BUCKETS].add(p, success);
        }
        for (var group : groups) group.check("Bernoulli frequency");
    }

    private static void multinomial(HostValue input, Shape shape, OnnxTensor format, ByteBuffer output) {
        require(format == OnnxTensor.INT32 || format == OnnxTensor.INT64, "Multinomial output must be INT32 or INT64");
        var out = shape.toLongArray();
        if (out[0] == 0 || out[1] == 0) return;
        var logits = bytes(input);
        var inputFormat = OnnxTensor.of(input.descriptor().dataType());
        int classes = Math.toIntExact(input.descriptor().shape().toLongArray()[1]);
        var weights = new double[classes];
        var counts = new int[classes];
        for (int row = 0, samples = Math.toIntExact(out[1]); row < out[0]; row++) {
            Arrays.fill(counts, 0);
            double max = Double.NEGATIVE_INFINITY;
            for (int k = 0; k < classes; k++) {
                weights[k] = OnnxConformance.floating(inputFormat, logits);
                max = Math.max(weights[k], max);
            }
            require(Double.isFinite(max), "Invalid Multinomial logits in row " + row);
            for (int j = 0; j < samples; j++) {
                long k = OnnxConformance.integral(format, output, output.position());
                output.position(output.position() + format.width);
                if (k < 0 || k >= classes)
                    throw new IllegalStateException("Multinomial sample outside class range in row " + row + ": " + k);
                if (weights[(int) k] == Double.NEGATIVE_INFINITY)
                    throw new IllegalStateException("Multinomial sample selected a zero-probability class in row " + row + ": " + k);
                counts[(int) k]++;
            }
            double total = 0;
            for (int k = 0; k < classes; k++) total += weights[k] = Math.exp(weights[k] - max);
            for (int k = 0; k < classes; k++) {
                double p = weights[k] / total;
                checkCount(samples, counts[k], samples * p, samples * p * (1 - p),
                        "Multinomial frequency at row " + row + ", class " + k);
            }
        }
    }

    private static void continuous(OnnxTensor format, ByteBuffer output, boolean uniform, double center, double end) {
        var label = uniform ? "Uniform" : "Normal";
        var width = uniform ? end - center : end;
        require(Double.isFinite(center) && Double.isFinite(end) && width >= 0, "Invalid " + label + " parameters");
        var probabilities = uniform ? UNIFORM_CDF : NORMAL_CDF;
        var cutoffs = new double[probabilities.length];
        for (int i = 0; i < cutoffs.length; i++)
            cutoffs[i] = cast(format, center + width * (uniform ? probabilities[i] : NORMAL_CUTOFFS[i]));
        // Normal has unbounded support; a ten-sigma observation is nevertheless implausible here.
        double lower = cast(format, uniform ? center : center - 10 * width);
        double upper = cast(format, uniform ? end : center + 10 * width);
        // Narrow formats can round a valid draw up to the represented high endpoint.
        if (uniform && format == OnnxTensor.FLOAT64 && width > 0) upper = Math.nextDown(upper);
        var below = new int[cutoffs.length];
        var atMost = new int[cutoffs.length];
        int size = output.remaining() / format.width;
        for (int j = 0; output.hasRemaining(); j++) {
            var x = OnnxConformance.floating(format, output);
            if (!Double.isFinite(x))
                throw new IllegalStateException(label + " sample is not finite at element " + j);
            if (width == 0 && x != lower)
                throw new IllegalStateException(label + " point mass differs at element " + j);
            if (x < lower || x > upper)
                throw new IllegalStateException((uniform ? "Uniform sample outside bounds"
                        : "Normal sample is more than ten standard deviations from its mean") + " at element " + j);
            for (int i = 0; i < cutoffs.length; i++) {
                if (x < cutoffs[i]) below[i]++;
                if (x <= cutoffs[i]) atMost[i]++;
            }
        }
        if (width == 0 || size < MIN_SAMPLES) return;
        for (int i = 0; i < cutoffs.length; i++) {
            double p = probabilities[i];
            double mean = size * p;
            double tolerance = allowance(size * p * (1 - p));
            // The theoretical CDF must lie between strict/inclusive counts at a rounded output quantile.
            require(below[i] <= mean + tolerance && atMost[i] >= mean - tolerance,
                    label + " distribution differs at cutoff " + cutoffs[i] + ": " + below[i] + ".."
                            + atMost[i] + "/" + size + ", expected " + mean);
        }
    }

    private static final class Frequency {
        private int size, count;
        private double mean, variance;

        void add(double p, boolean success) {
            size++;
            if (success) count++;
            mean += p;
            variance += p * (1 - p);
        }

        void check(String label) { checkCount(size, count, mean, variance, label); }
    }

    private static void checkCount(int size, int count, double mean, double variance, String label) {
        require(size < MIN_SAMPLES || Math.abs(count - mean) <= allowance(variance),
                label + " differs: " + count + "/" + size + ", expected " + mean);
    }

    // Six standard deviations and a small integer margin, including rare outcomes with low variance.
    private static double allowance(double variance) { return 6 * Math.sqrt(variance) + 8; }

    private static ByteBuffer bytes(HostValue value) {
        return ByteBuffer.wrap(value.toByteArray()).order(ByteOrder.nativeOrder());
    }

    private static double number(OnnxTensor format, ByteBuffer bytes) {
        return switch (format) {
            case FLOAT16, BFLOAT16, FLOAT32, FLOAT64 -> OnnxConformance.floating(format, bytes);
            default -> {
                long n = OnnxConformance.integral(format, bytes, bytes.position());
                bytes.position(bytes.position() + format.width);
                yield n;
            }
        };
    }

    private static double cast(OnnxTensor format, double x) {
        return switch (format) {
            case FLOAT64 -> x;
            case FLOAT32 -> (float) x;
            case FLOAT16 -> Float.float16ToFloat(Float.floatToFloat16((float) x));
            case BFLOAT16 -> {
                int bits = Float.floatToRawIntBits((float) x);
                yield Float.intBitsToFloat((bits + 0x7fff + ((bits >>> 16) & 1)) & 0xffff0000);
            }
            default -> throw new IllegalStateException("Expected floating-point samples, got " + format);
        };
    }

    private static AttributeProto attr(NodeProto node, String name) {
        return node.getAttributeList().stream().filter(a -> a.getName().equals(name)).findFirst().orElse(null);
    }

    private static long integer(NodeProto node, String name, long fallback) {
        var a = attr(node, name);
        return a == null ? fallback : a.getI();
    }

    private static double real(NodeProto node, String name, double fallback) {
        var a = attr(node, name);
        return a == null ? fallback : a.getF();
    }

    private static void require(boolean test, String message) {
        if (!test) throw new IllegalStateException(message);
    }
}
