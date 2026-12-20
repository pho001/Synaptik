package gusty;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

/** Resizes Gusty forecasts without replacing their trained state. */
public final class ConvertGusty {
    public static void main(String[] args) throws IOException {
        if (args.length < 2 || args.length > 3)
            throw new IllegalArgumentException("Usage: ConvertGusty.java INPUT.synmodel NEW.synmodel [batch-size]");
        var input = Path.of(args[0]);
        var output = Path.of(args[1]);
        if (Files.exists(output) && Files.isSameFile(input, output))
            throw new IOException("Choose a new output file, not the original Gusty model.");
        int batch = args.length == 3 ? Integer.parseInt(args[2]) : 4;
        var converted = resize(Artifacts.load(input), batch);
        Artifacts.replace(output, null, converted);
    }

    private static ModelArtifact resize(ModelArtifact source, int batchSize) {
        if (batchSize < 1) throw new IllegalArgumentException("Choose a positive batch size.");
        var program = source.program();
        if (program.training().isPresent() || program.statefulTraining().isPresent() || source.runSection().isPresent())
            throw new IllegalArgumentException("Expected a Gusty inference model.");
        var revision = ModelRevision.open(source);
        var root = revision.definition();
        if (!root.layer().kind().equals("Wired") || root.layer().inputs().size() != 3)
            throw new IllegalArgumentException("Expected an explicitly wired Gusty forecast with three inputs.");
        var head = forecast(root);
        revision = revision.withSingletonInsertion(head.useId().orElseThrow(), 1);
        var shapes = root.layer().inputs().stream().map(input -> {
            if (!input.shape().isRanked() || input.shape().rank() == 0)
                throw new IllegalArgumentException("Expected a batch axis on every Gusty input.");
            var axes = input.shape().dimensions().toArray(Dimension[]::new);
            axes[0] = new StaticDimension(batchSize);
            return Shape.ofDimensions(axes);
        }).toList();
        var built = revision.withInputShapes(shapes).build(true);
        if (!built.initialized().isEmpty() || built.retained().size() != source.state().schema().entries().size())
            throw new IllegalArgumentException("Conversion did not retain every original weight and buffer.");
        var resizedHead = forecast(built.artifact().program().source().orElseThrow().structure());
        if (resizedHead.layer().outputs().getFirst().shape().dimension(0).staticSize().orElse(-1) != batchSize)
            throw new IllegalArgumentException("The forecast does not retain the requested leading batch axis.");
        return built.artifact();
    }

    private static ModelStructure forecast(ModelStructure root) {
        var forecast = root.children().stream().filter(child -> child.layer().name().equals("head/forecast"))
                .findFirst().orElseThrow(() -> new IllegalArgumentException("Missing head/forecast in the Gusty definition."));
        var info = forecast.layer();
        if (info.inputs().size() != 1 || info.outputs().size() != 1)
            throw new IllegalArgumentException("Expected one input and one output at head/forecast.");
        var inputShape = info.inputs().getFirst().shape();
        var outputShape = info.outputs().getFirst().shape();
        if (!inputShape.isRanked() || !outputShape.isRanked() || inputShape.rank() != 2 || outputShape.rank() != 3
                || outputShape.dimension(1).staticSize().orElse(-1) != 1
                || !inputShape.dimension(0).equals(outputShape.dimension(0))
                || !inputShape.dimension(1).equals(outputShape.dimension(2)))
            throw new IllegalArgumentException("Expected a forecast reshape from [batch, Q] to [batch, 1, Q].");
        return forecast;
    }
}
