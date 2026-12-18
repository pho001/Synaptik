package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.extensions.onnx.OnnxDiagram;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Objects;

/** Projects an ONNX snapshot for the shared renderer and resolves its hits back to that snapshot. */
final class OnnxDrawing {
    private final IdentityHashMap<ModelStructure, OnnxDiagram> sources = new IdentityHashMap<>();
    private final ModelStructure root;

    OnnxDrawing(OnnxDiagram source) { root = project(source); }

    ModelStructure root() { return root; }

    OnnxDiagram source(ModelStructure hit) {
        return hit == null ? null : Objects.requireNonNull(sources.get(hit));
    }

    private ModelStructure project(OnnxDiagram source) {
        var layer = new LayerInfo(source.name(), source.kind(), source.inputs(), source.outputs(), List.of());
        var block = new ModelStructure(layer, source.children().stream().map(this::project).toList(), source.attributes());
        sources.put(block, source);
        return block;
    }
}
