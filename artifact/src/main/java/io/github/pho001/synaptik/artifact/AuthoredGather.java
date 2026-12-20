package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.ops.IndexOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import java.util.BitSet;
import java.util.List;

/** A negative index is relative to the extent of the selected axis, including after an axis edit. */
final class AuthoredGather {
    private AuthoredGather() {}

    static Model.Source axis(Model.Source source, ModelStructure tree, AuthoredModelEdit.Use use,
                             IndexOperation.Gather previous, int axis) {
        var graph = AuthoredModelEdit.region(source.graph(), use.region());
        var data = use.node().inputs().getFirst();
        var ids = indices(source, use);
        var inputs = List.of(data, ids);
        var before = normalization(graph, inputs, previous.axis());
        var matched = AuthoredActivation.match(before, graph, new AuthoredPorts(graph), inputs, use.node().inputs().getLast());
        var shape = graph.value(data).descriptor().shape();
        int at = shape.isRanked() ? shape.normalizeAxis(axis) : axis;
        var after = normalization(graph, inputs, at);
        if (previous.axis() == at) return AuthoredModelEdit.withStructure(source, tree);
        var removed = new BitSet();
        for (var value : matched) if (value != null && !inputs.contains(value)) removed.set(value.value());
        return AuthoredModelEdit.replace(source, tree, use, (local, node, rewrite) -> {
            var appended = UnaryFragmentEdit.append(local, inputs, after);
            var revised = new GraphOperation.Primitive(new IndexOperation.Gather(at));
            return rewrite.replace(appended.graph(), node.id(), revised, List.of(data, appended.result()));
        }, removed);
    }

    private static ValueId indices(Model.Source source, AuthoredModelEdit.Use use) {
        for (var child : use.declaration().children()) {
            if (child.layer().kind().equals("ScopeInput") && "indices".equals(child.attributes().get("role")))
                return child.anchor().orElseThrow().result();
        }
        if (use.region().isEmpty()) {
            for (var role : use.declaration().stateUses()) {
                if (!role.role().equals("indices")) continue;
                int index = source.computation().schema().indexOf(role.slot());
                return source.graph().inputs().get(source.computation().bindings().get(index).inputIndex());
            }
        }
        throw new IllegalArgumentException("Expected an indices port or a stored indices tensor");
    }

    private static Graph normalization(Graph graph, List<ValueId> inputs, int axis) {
        var data = Tensor.input(graph.value(inputs.getFirst()).descriptor());
        var ids = Tensor.input(graph.value(inputs.getLast()).descriptor());
        var normalized = IndexOps.normalizeNegativeIndices(ids, RuntimeShapeOps.extent(data, axis));
        return GraphCapture.capture(CaptureRequest.forward(List.of(normalized)).withInputs(List.of(data, ids))).graph();
    }
}
