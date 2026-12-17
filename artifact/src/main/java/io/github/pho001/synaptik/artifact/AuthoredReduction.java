package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.internal.AxisReduction;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import java.util.LinkedHashMap;

/** Edits reductions by applying the same Tensor operation and policy as their fluent declaration. */
final class AuthoredReduction {
    private AuthoredReduction() {}

    static Model.Source revise(Model.Source source, AuthoredModelEdit.Use use, int[] axes, boolean keepDimensions) {
        var declaration = use.declaration();
        var options = declaration.attributes();
        var kind = AxisReduction.forKind(declaration.layer().kind());
        if (kind == null || !options.containsKey("reductionPrecision"))
            throw new IllegalArgumentException("Expected an authored axis reduction");
        var prior = kind.read(options);
        var next = kind.bind(axes, keepDimensions);
        if (prior.axes().equals(next.axes()) && prior.keepDimensions() == next.keepDimensions()) return source;
        var local = AuthoredModelEdit.region(source.graph(), use.region());
        var boundary = AuthoredUnaryBoundary.at(local, new AuthoredPorts(local), declaration);
        var precision = PrecisionPolicy.valueOf(options.get("reductionPrecision"));
        var attributes = new LinkedHashMap<>(options);
        attributes.putAll(next.attributes());
        return boundary.revise(source, use, attributes, boundary.template(prior.operation(), precision),
                boundary.template(next.operation(), precision));
    }

    static void requireCompatibleRetype(ModelStructure use, Graph local, AuthoredPorts ports) {
        var attributes = use.attributes();
        var policy = attributes.get("reductionPrecision");
        if (policy == null) return;
        var kind = AxisReduction.forKind(use.layer().kind());
        if (kind == null) return;
        try {
            var boundary = AuthoredUnaryBoundary.at(local, ports, use);
            boundary.match(boundary.template(kind.read(attributes).operation(), PrecisionPolicy.valueOf(policy)));
        } catch (IllegalArgumentException | IndexOutOfBoundsException error) {
            throw new IllegalArgumentException("Retyping " + use.layer().name() + " would change its declared reduction axes or precision", error);
        }
    }
}
