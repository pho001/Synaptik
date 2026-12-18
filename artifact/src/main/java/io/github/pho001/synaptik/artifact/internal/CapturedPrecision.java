package io.github.pho001.synaptik.artifact.internal;

import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import java.util.Optional;

/** Presentation policy for a captured computation, independent of graph dtypes and phase identity. */
public final class CapturedPrecision {
    // Internal description of one admitted program, not part of public ModelMetadata or graph identity.
    private static final WeakIdentityMap<ModelProgram, PrecisionPolicy> DECLARED = new WeakIdentityMap<>();

    private CapturedPrecision() {}

    public static Optional<PrecisionPolicy> read(ModelProgram program) {
        return Optional.ofNullable(DECLARED.get(program));
    }

    public static ModelProgram retain(ModelProgram program, Optional<PrecisionPolicy> precision) {
        if (precision.isPresent()) DECLARED.put(program, precision.orElseThrow());
        return program;
    }

    public static ModelProgram copy(ModelProgram original, ModelProgram projected) {
        return original == projected ? projected : retain(projected, read(original));
    }

    static Optional<PrecisionPolicy> parse(String value) {
        if (value != null) {
            for (var policy : PrecisionPolicy.values())
                if (policy.name().equals(value)) return Optional.of(policy);
        }
        return Optional.empty();
    }
}
