package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.nn.model.ModelStructure;
import java.io.IOException;
import java.nio.file.Path;
import org.eclipse.elk.core.options.Direction;

public final class ModelFixtures {
    private ModelFixtures() {}

    public static boolean hasDiagramNodes(ModelStructure model) {
        return !NetworkLayout.compute(model, Direction.RIGHT).nodes().isEmpty();
    }

    static ModelEditor.Loaded load(Path path) throws IOException {
        return (ModelEditor.Loaded) ModelEditor.readSource(path, false);
    }
}
