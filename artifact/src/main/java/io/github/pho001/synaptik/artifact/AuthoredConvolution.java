package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.operation.Conv2dAttrs;
import io.github.pho001.synaptik.tensor.operation.Conv3dAttrs;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.Conv2d;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.Conv3d;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.TransposedConvolution;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;

/** Edits convolution geometry on the recorded native producer, retaining its data and state inlets. */
final class AuthoredConvolution {
    private AuthoredConvolution() {}

    static Model.Source stride(Model.Source source, AuthoredModelEdit.Use use, long[] strides) {
        var declaration = use.declaration();
        var kind = declaration.layer().kind();
        var graph = AuthoredModelEdit.region(source.graph(), use.region());
        var ports = new AuthoredPorts(graph);
        var node = use.node();
        if (kind.equals("Conv1d")) {
            if (!(nativeOperation(node) instanceof Operation.Squeeze squeeze) || squeeze.axis() != 2) throw invalid();
            // Conv1d lifts the data and filters through a unit height and squeezes it again.
            node = ports.producer(node.inputs().getFirst());
        }
        if (declaration.stateUses().stream().noneMatch(role -> role.role().equals("weight"))) throw invalid();
        var operation = nativeOperation(node);
        var attributes = new LinkedHashMap<>(declaration.attributes());
        SpatialOperation revised = switch (operation) {
            case Conv2d conv when kind.equals("Conv1d") -> {
                requireRank(strides, 1);
                var old = conv.geometry();
                attributes.put("stride", Long.toString(strides[0]));
                yield new Conv2d(new Conv2dAttrs(old.strideHeight(), strides[0], old.paddingHeight(), old.paddingWidth(),
                        old.dilationHeight(), old.dilationWidth(), old.groups()), conv.bias());
            }
            case Conv2d conv when kind.equals("Conv2d") -> {
                requireRank(strides, 2);
                var old = conv.geometry();
                attributes.put("strideHeight", Long.toString(strides[0]));
                attributes.put("strideWidth", Long.toString(strides[1]));
                yield new Conv2d(new Conv2dAttrs(strides[0], strides[1], old.paddingHeight(), old.paddingWidth(),
                        old.dilationHeight(), old.dilationWidth(), old.groups()), conv.bias());
            }
            case Conv3d conv when kind.equals("Conv3d") -> {
                requireRank(strides, 3);
                var old = conv.geometry();
                attributes.put("strideDepth", Long.toString(strides[0]));
                attributes.put("strideHeight", Long.toString(strides[1]));
                attributes.put("strideWidth", Long.toString(strides[2]));
                yield new Conv3d(new Conv3dAttrs(strides[0], strides[1], strides[2], old.paddingDepth(), old.paddingHeight(),
                        old.paddingWidth(), old.dilationDepth(), old.dilationHeight(), old.dilationWidth(), old.groups()), conv.bias());
            }
            case TransposedConvolution conv when kind.equals("ConvTranspose") -> {
                requireRank(strides, conv.axes().size());
                var axes = new ArrayList<TransposedConvolution.Axis>(strides.length);
                for (int i = 0; i < strides.length; i++) {
                    var old = conv.axes().get(i);
                    axes.add(new TransposedConvolution.Axis(strides[i], old.dilation(), old.before(), old.after(),
                            old.outputPadding(), old.outputSize(), old.kernel()));
                    attributes.put("axis." + i + ".stride", Long.toString(strides[i]));
                }
                yield new TransposedConvolution(axes, conv.padding(), conv.groups(), conv.bias());
            }
            default -> throw invalid();
        };
        if (operation.equals(revised) && declaration.attributes().equals(attributes)) return source;
        var tree = AuthoredModelEdit.editUse(source.structure(), declaration.useId().orElseThrow(), current ->
                new ModelStructure(current.layer(), current.children(), attributes, current.useId(), current.stateUses(), current.anchor()));
        if (operation.equals(revised)) return AuthoredModelEdit.withStructure(source, tree);
        return AuthoredModelEdit.replace(source, tree, new AuthoredModelEdit.Use(declaration, node),
                new GraphOperation.Primitive(revised), node.inputs());
    }

    static void validateChangedInput(ModelStructure use, List<TensorDescriptor> inputs) {
        if (use.stateUses().isEmpty()) return;
        switch (use.layer().kind()) {
            case "Conv1d", "Conv2d", "Conv3d", "ConvTranspose" -> {
                var old = use.layer().inputs().getFirst();
                var revised = inputs.getFirst();
                if (!old.hasSameElementType(revised))
                    throw new IllegalArgumentException("Retyping " + use.layer().name() + " would change its convolution cast policy");
                if (!revised.shape().isRanked() || revised.shape().rank() != old.shape().rank()
                        || !old.shape().dimension(1).equals(revised.shape().dimension(1)))
                    throw new IllegalArgumentException("Retyping " + use.layer().name() + " would change its fixed input channels");
            }
            default -> { }
        }
    }

    private static Operation nativeOperation(GraphNode node) {
        if (node != null && node.operation() instanceof GraphOperation.Primitive nativeNode) return nativeNode.operation();
        throw invalid();
    }

    private static void requireRank(long[] strides, int rank) {
        if (strides.length != rank) throw new IllegalArgumentException("Expected " + rank + " spatial strides");
    }

    private static IllegalArgumentException invalid() {
        return new IllegalArgumentException("Expected an authored convolution with native state operands");
    }
}
