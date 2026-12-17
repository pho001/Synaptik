package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.internal.GlobalPooling;
import io.github.pho001.synaptik.nn.internal.WindowPooling;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.Tensor;
import java.util.LinkedHashMap;
import java.util.function.UnaryOperator;

/** Verifies native pooling recipes at their saved data and result boundaries. */
final class AuthoredPooling {
    private AuthoredPooling() {}

    static Model.Source stride(Model.Source source, AuthoredModelEdit.Use use, long[] strides) {
        var declaration = use.declaration();
        var attributes = declaration.attributes();
        var precision = precision(declaration);
        var next = WindowPooling.withStride(declaration.layer().kind(), attributes, strides);
        var current = WindowPooling.read(next.kind(), attributes);
        if (next.attributes().equals(current.attributes())) return source;
        var graph = AuthoredModelEdit.region(source.graph(), use.region());
        var boundary = AuthoredUnaryBoundary.at(graph, new AuthoredPorts(graph), declaration);
        var revised = new LinkedHashMap<>(attributes);
        revised.putAll(next.attributes());
        return boundary.revise(source, use, revised, boundary.template(current.operation(), precision),
                boundary.template(next.operation(), precision));
    }

    static void requireCompatibleRetype(ModelStructure use, Graph graph, AuthoredPorts ports) {
        if (!use.attributes().containsKey("poolingPrecision")) return;
        try {
            var boundary = AuthoredUnaryBoundary.at(graph, ports, use);
            var recipe = recipe(use);
            boundary.match(boundary.template(recipe, precision(use)));
        } catch (IllegalArgumentException | IndexOutOfBoundsException error) {
            throw new IllegalArgumentException("Retyping " + use.layer().name() + " would change its declared pooling", error);
        }
    }

    private static PrecisionPolicy precision(ModelStructure declaration) {
        var precision = declaration.attributes().get("poolingPrecision");
        if (precision == null) throw new IllegalArgumentException("Expected an authored window pooling use");
        return PrecisionPolicy.valueOf(precision);
    }

    private static UnaryOperator<Tensor> recipe(ModelStructure use) {
        var kind = use.layer().kind();
        if (WindowPooling.isWindow(kind)) return WindowPooling.read(kind, use.attributes()).operation();
        return GlobalPooling.forKind(kind).operation();
    }
}
