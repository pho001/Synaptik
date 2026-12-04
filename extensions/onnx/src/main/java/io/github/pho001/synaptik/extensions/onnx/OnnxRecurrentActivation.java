package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.tensor.RecurrentActivation;
import io.github.pho001.synaptik.tensor.RecurrentActivation.Kind;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

final class OnnxRecurrentActivation {
    private OnnxRecurrentActivation() {}

    static List<RecurrentActivation> parse(Map<String, AttributeProto> attrs, List<String> defaults, int directions) {
        int perDirection = defaults.size();
        int count = perDirection * directions;
        boolean rnn = perDirection == 1;
        var names = attrs.get("activations");
        if (names != null) {
            require(names.getType() == AttributeType.STRINGS, "activations must be STRINGS");
            // RNN's schema materializes a two-element default even for a single direction.
            require(names.getStringsCount() == count || rnn && count == 1 && names.getStringsCount() == 2,
                    "Expected " + count + " recurrent activations");
        }
        var alphas = parameters(attrs.get("activation_alpha"));
        var betas = parameters(attrs.get("activation_beta"));
        var result = new ArrayList<RecurrentActivation>(count);
        // Compact parameters are consumed in direction-major order. RNN also has a
        // historical direction-indexed form, used by the ONNX reference evaluator.
        boolean indexedAlpha = rnn && alphas.size() == count;
        boolean indexedBeta = rnn && betas.size() == count;
        int ai = 0;
        int bi = 0;
        for (int i = 0; i < count; i++) {
            String name = names == null ? defaults.get(i % perDirection) : names.getStrings(i).toStringUtf8();
            var kind = kind(name);
            float alpha = kind.parameterCount() >= 1 ? parameter(alphas, indexedAlpha ? i : ai++, kind.defaultAlpha()) : 0;
            float beta = kind.parameterCount() == 2 ? parameter(betas, indexedBeta ? i : bi++, kind.defaultBeta()) : 0;
            result.add(new RecurrentActivation(kind, alpha, beta));
        }
        return result;
    }

    private static List<Float> parameters(AttributeProto attr) {
        if (attr == null) return List.of();
        require(attr.getType() == AttributeType.FLOATS, attr.getName() + " must be FLOATS");
        return attr.getFloatsList();
    }

    private static float parameter(List<Float> values, int index, float fallback) {
        return index < values.size() ? values.get(index) : fallback;
    }

    private static Kind kind(String name) {
        return switch (name.toUpperCase(Locale.ROOT)) {
            case "RELU" -> Kind.RELU;
            case "TANH" -> Kind.TANH;
            case "SIGMOID" -> Kind.SIGMOID;
            case "SOFTSIGN" -> Kind.SOFTSIGN;
            case "SOFTPLUS" -> Kind.SOFTPLUS;
            case "LEAKYRELU" -> Kind.LEAKY_RELU;
            case "THRESHOLDEDRELU" -> Kind.THRESHOLDED_RELU;
            case "ELU" -> Kind.ELU;
            case "AFFINE" -> Kind.AFFINE;
            case "SCALEDTANH" -> Kind.SCALED_TANH;
            case "HARDSIGMOID" -> Kind.HARD_SIGMOID;
            default -> throw new IllegalArgumentException("Unsupported ONNX recurrent activation: " + name);
        };
    }
}
