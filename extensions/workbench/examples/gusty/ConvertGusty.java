package gusty;

import io.github.pho001.synaptik.artifact.ArtifactMigration;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;

/** Unpacks the legacy Gusty declaration whose branch connections were implicit. */
public final class ConvertGusty {
    private static final List<String> BRANCHES = List.of("station", "nwpHistory", "nwpOutlook");

    public static void main(String[] args) throws IOException {
        boolean legacy = args.length > 0 && args[0].equals("--legacy");
        int first = legacy ? 1 : 0;
        int count = args.length - first;
        if (count < 2 || count > 3)
            throw new IllegalArgumentException("Usage: ConvertGusty.java [--legacy] INPUT.synmodel NEW.synmodel [batch-size]");
        var input = Path.of(args[first]);
        var output = Path.of(args[first + 1]);
        if (Files.exists(output) && Files.isSameFile(input, output))
            throw new IOException("Choose a new output file, not the original Gusty model.");
        var source = legacy ? ArtifactMigration.load(input) : Artifacts.load(input);
        Artifacts.replace(output, null, convert(source, count == 3 ? Integer.parseInt(args[first + 2]) : 4));
    }

    static ModelArtifact convert(ModelArtifact source, int batchSize) {
        if (batchSize < 1) throw new IllegalArgumentException("Choose a positive batch size.");
        var program = source.program();
        if (program.training().isPresent() || program.statefulTraining().isPresent())
            throw new IllegalArgumentException("Expected a Gusty inference model.");
        var root = program.structure().orElseThrow();
        if (root.layer().kind().equals("Sequential") && root.children().size() == 2
                && root.children().getFirst().layer().kind().equals("Gusty")
                && root.children().getLast().layer().kind().equals("Transform")) {
            root = expand(source, root);
        } else if (!root.layer().kind().equals("Wired")) {
            throw new IllegalArgumentException("Expected a Gusty hierarchy or an explicitly wired forecast model.");
        }
        var declared = new ModelProgram(program.tensorInference(), program.training(), program.dimensions(),
                program.evaluation(), Optional.of(unpackTransform(root)), program.portNames(), program.metadata(),
                program.inputDefaults(), program.annotations(), program.structuredInference(), program.statefulTraining());
        var revision = ModelRevision.open(new ModelArtifact(declared, source.state(), source.storedValues()));
        if (!revision.importDiagnostic().isEmpty()) throw new IllegalArgumentException(revision.importDiagnostic());
        var built = revision.withDefinition(forBatch(revision.definition(), batchSize)).build(true);
        if (!built.initialized().isEmpty() || built.retained().size() != source.state().schema().entries().size())
            throw new IllegalArgumentException("Conversion did not retain every original weight and buffer.");
        return built.artifact();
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

    private static ModelStructure forBatch(ModelStructure root, int batchSize) {
        var forecast = root.children().stream().filter(child -> child.layer().name().equals("head/forecast"))
                .findFirst().orElseThrow();
        var info = forecast.layer();
        var inputShape = info.inputs().getFirst().shape();
        var outputShape = info.outputs().getFirst().shape();
        boolean singleton = info.kind().equals("expandDims") && "1".equals(forecast.attributes().get("axis"));
        if (!(info.kind().equals("reshape") || singleton) || inputShape.rank() != 2 || outputShape.rank() != 3
                || outputShape.dimension(1).staticSize().orElse(-1) != 1
                || !inputShape.dimension(0).equals(outputShape.dimension(0))
                || !inputShape.dimension(1).equals(outputShape.dimension(2)))
            throw new IllegalArgumentException("Expected a forecast reshape from [batch, Q] to [batch, 1, Q].");
        var layer = root.layer();
        var inputs = layer.inputs().stream().map(input -> {
            var axes = input.shape().dimensions().toArray(Dimension[]::new);
            axes[0] = new StaticDimension(batchSize);
            return input.withShape(Shape.ofDimensions(axes));
        }).toList();
        // The saved reshape embeds the old batch. Inserting a singleton axis works for any batch.
        var children = new ArrayList<>(root.children());
        children.set(children.indexOf(forecast), new ModelStructure(
                new LayerInfo(info.name(), "expandDims", info.inputs(), info.outputs(), List.of()), List.of(),
                Map.of("input/0", forecast.attributes().get("input/0"), "axis", "1")));
        return new ModelStructure(new LayerInfo(layer.name(), layer.kind(), inputs, layer.outputs(), layer.stateNames()),
                children, root.attributes());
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
