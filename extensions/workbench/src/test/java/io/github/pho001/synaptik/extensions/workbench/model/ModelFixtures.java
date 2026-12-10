package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import org.eclipse.elk.core.options.Direction;

public final class ModelFixtures {
    private ModelFixtures() {}

    public static boolean hasDiagramNodes(ModelStructure model) {
        return !NetworkLayout.compute(model, Direction.RIGHT).nodes().isEmpty();
    }

    public static ModelArtifact resizeFeatures(Path path, int width) throws IOException {
        var model = load(path);
        var originalShape = model.definition().layer().inputs().getFirst().shape();
        var shape = Shape.ofDimensions(originalShape.dimension(0), new StaticDimension(width));
        return model.revision().withDefinition(ModelGraph.inputShapes(model.definition(), List.of(shape))).build(true).artifact();
    }

    static ModelEditor.Loaded load(Path path) throws IOException {
        return (ModelEditor.Loaded) ModelEditor.readSource(path, false);
    }
}
