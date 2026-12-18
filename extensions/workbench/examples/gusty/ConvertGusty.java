package gusty;

import io.github.pho001.synaptik.artifact.ArtifactLimits;
import io.github.pho001.synaptik.artifact.ArtifactMigration;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.nio.channels.Channels;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;

/** Converts and resizes Gusty forecasts without replacing their trained state. */
public final class ConvertGusty {
    private static final List<String> BRANCHES = List.of("station", "nwpHistory", "nwpOutlook");

    public static void main(String[] args) throws IOException {
        boolean legacy = args.length > 0 && args[0].equals("--legacy");
        int first = legacy ? 1 : 0;
        int count = args.length - first;
        if (count < 2 || count > 3)
            throw new IllegalArgumentException("Usage: ConvertGusty.java [--legacy] INPUT.synmodel NEW.synmodel [batch-size]\n"
                    + "Use --legacy for V5–V22 Gusty models; omit it for V23 authored Gusty models.");
        var input = Path.of(args[first]);
        var output = Path.of(args[first + 1]);
        if (Files.exists(output) && Files.isSameFile(input, output))
            throw new IOException("Choose a new output file, not the original Gusty model.");
        int batch = count == 3 ? Integer.parseInt(args[first + 2]) : 4;
        var converted = legacy ? convertLegacy(readLegacy(input), batch) : convert(Artifacts.load(input), batch);
        Artifacts.replace(output, null, converted);
    }

    private static ArtifactMigration.Archive readLegacy(Path path) throws IOException {
        try (var channel = FileChannel.open(path, StandardOpenOption.READ);
             var input = new DataInputStream(new BufferedInputStream(Channels.newInputStream(channel)))) {
            input.mark(Long.BYTES + Integer.BYTES);
            input.skipNBytes(Long.BYTES);
            int version = input.readInt();
            if (version < 5 || version > 22)
                throw new IOException("Expected a V5–V22 Gusty model with --legacy, not V" + version + ".");
            input.reset();
            return ArtifactMigration.readFrom(input, channel.size(), ArtifactLimits.defaults());
        }
    }

    static ModelArtifact convertLegacy(ArtifactMigration.Archive archive, int batchSize) throws IOException {
        var source = archive.model();
        requireInference(source, batchSize);
        return resize(source.program().source().isPresent() ? source : promoteLegacy(archive), batchSize);
    }

    private static ModelArtifact convert(ModelArtifact source, int batchSize) {
        requireInference(source, batchSize);
        if (source.program().source().isEmpty())
            throw new IllegalArgumentException("Expected an authored Gusty forecast model.");
        return resize(source, batchSize);
    }

    private static void requireInference(ModelArtifact source, int batchSize) {
        if (batchSize < 1) throw new IllegalArgumentException("Choose a positive batch size.");
        var program = source.program();
        if (program.training().isPresent() || program.statefulTraining().isPresent() || source.runSection().isPresent())
            throw new IllegalArgumentException("Expected a Gusty inference model.");
    }

    private static ModelArtifact resize(ModelArtifact source, int batchSize) {
        var revision = ModelRevision.open(source);
        var root = revision.definition();
        if (!root.layer().kind().equals("Wired") || root.layer().inputs().size() != BRANCHES.size())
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

    private static ModelArtifact promoteLegacy(ArtifactMigration.Archive archive) throws IOException {
        var source = archive.model();
        var root = archive.hierarchy().orElseThrow(() -> new IllegalArgumentException("Expected a Gusty hierarchy."));
        if (root.layer().kind().equals("Sequential") && root.children().size() == 2
                && root.children().getFirst().layer().kind().equals("Gusty")
                && root.children().getLast().layer().kind().equals("Transform")) {
            root = expand(source, root);
        } else if (!root.layer().kind().equals("Wired")) {
            throw new IllegalArgumentException("Expected a Gusty hierarchy or an explicitly wired forecast model.");
        }
        // Verify the repaired declaration against the original frozen graph and state.
        return ArtifactMigration.promoteDefinition(new ArtifactMigration.Archive(source, Optional.of(unpackTransform(root))));
    }

    private static ModelStructure expand(ModelArtifact source, ModelStructure root) {
        var gusty = root.children().getFirst();
        if (gusty.layer().inputs().size() != BRANCHES.size() || gusty.layer().outputs().size() != 1)
            throw new IllegalArgumentException("Gusty needs station history, NWP history and NWP outlook");
        var wired = new ArrayList<ModelStructure>();
        var branches = new ArrayList<String>();
        for (String branch : BRANCHES) {
            String previous = "in:" + branches.size();
            for (var layer : gusty.children()) {
                if (!layer.layer().name().startsWith(branch + "/")) continue;
                wired.add(connect(layer, previous));
                previous = output(layer);
            }
            if (previous.startsWith("in:")) throw new IllegalArgumentException("Missing Gusty branch: " + branch);
            branches.add(previous);
        }
        var head = gusty.children().stream().filter(child -> child.layer().name().startsWith("head/")).toList();
        if (head.isEmpty() || wired.size() + head.size() != gusty.children().size())
            throw new IllegalArgumentException("Unrecognized Gusty layer topology");
        var join = new ModelStructure(new LayerInfo("head/concat", "Concat",
                wired.stream().filter(layer -> branches.contains(output(layer)))
                        .map(layer -> layer.layer().outputs().getFirst()).toList(),
                head.getFirst().layer().inputs(), List.of()), List.of(), Map.of("axis", "1"));
        wired.add(connect(join, branches.toArray(String[]::new)));
        String previous = output(join);
        for (var layer : head) {
            wired.add(connect(layer, previous));
            previous = output(layer);
        }
        var transform = inverseTransform(source, root.children().getLast());
        wired.add(connect(transform, previous));
        var layer = root.layer();
        var options = new LinkedHashMap<>(root.attributes());
        options.put("output/0", output(transform));
        return new ModelStructure(new LayerInfo(layer.name(), "Wired", layer.inputs(), layer.outputs(),
                layer.stateNames()), wired, options);
    }

    // Early editable exports stored these two tensor operations as one layer.
    private static ModelStructure unpackTransform(ModelStructure root) {
        var children = new ArrayList<ModelStructure>();
        for (var child : root.children()) {
            var info = child.layer();
            if (!info.kind().equals("InverseLogStandardization")) {
                children.add(child);
                continue;
            }
            float scale = Float.parseFloat(child.attributes().get("scale"));
            float offset = Float.parseFloat(child.attributes().get("offset"));
            if (!Float.isFinite(scale) || scale <= 0 || !Float.isFinite(offset))
                throw new IllegalArgumentException("Invalid scale or offset in the forecast transform.");
            var affine = new ModelStructure(new LayerInfo(info.name() + "/affine", "ScaleShift",
                    info.inputs(), info.outputs(), List.of()), List.of(), Map.of("scale", Float.toString(scale),
                    "offset", Float.toString(offset), "input/0", child.attributes().get("input/0")));
            children.add(affine);
            children.add(new ModelStructure(new LayerInfo(info.name(), "Expm1", info.inputs(), info.outputs(), List.of()),
                    List.of(), Map.of("input/0", output(affine))));
        }
        var attributes = new LinkedHashMap<>(root.attributes());
        attributes.remove("architecture", "Gusty");
        return new ModelStructure(root.layer(), children, attributes);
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

    private static ModelStructure inverseTransform(ModelArtifact source, ModelStructure transform) {
        var graph = source.program().inference().graph().graph();
        var nodes = graph.nodes();
        if (nodes.size() < 3) throw new IllegalArgumentException("Missing Gusty output transform");
        var tail = nodes.subList(nodes.size() - 3, nodes.size());
        if (!(tail.get(0).operation() instanceof GraphOperation.Primitive multiply
                && multiply.operation() instanceof ElementwiseOperation.ScalarMul scale
                && tail.get(1).operation() instanceof GraphOperation.Primitive add
                && add.operation() instanceof ElementwiseOperation.ScalarAdd offset
                && tail.get(2).operation() instanceof GraphOperation.Primitive exp
                && exp.operation() instanceof ElementwiseOperation.Expm1
                && tail.get(0).outputs().equals(tail.get(1).inputs())
                && tail.get(1).outputs().equals(tail.get(2).inputs())))
            throw new IllegalArgumentException("Unrecognized Gusty output transform");
        var layer = transform.layer();
        return new ModelStructure(new LayerInfo(layer.name(), "InverseLogStandardization", layer.inputs(),
                layer.outputs(), List.of()), List.of(), Map.of("scale", Float.toString(scale.value().float32Value()),
                "offset", Float.toString(offset.value().float32Value())));
    }

    private static String output(ModelStructure layer) {
        return "out:0:" + layer.layer().name();
    }

    private static ModelStructure connect(ModelStructure layer, String... inputs) {
        var options = new LinkedHashMap<>(layer.attributes());
        for (int i = 0; i < inputs.length; i++) options.put("input/" + i, inputs[i]);
        return new ModelStructure(layer.layer(), layer.children(), options);
    }
}
