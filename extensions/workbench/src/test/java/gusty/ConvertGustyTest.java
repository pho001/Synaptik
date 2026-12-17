package gusty;

import io.github.pho001.synaptik.artifact.*;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.nn.model.*;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.LossReduction;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.AdamW;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

class ConvertGustyTest {
    @Test void convertedFilesReopenWithTheirWiringAndWeightsAndPrepareForTraining(@TempDir Path temp) throws IOException {
        var source = temp.resolve("original.synmodel");
        var saved = legacyGusty();
        Artifacts.save(source, saved);
        for (int batch : List.of(1, 4)) {
            var target = temp.resolve("batch-" + batch + ".synmodel");
            ConvertGusty.main(new String[]{source.toString(), target.toString(), Integer.toString(batch)});
            var converted = Artifacts.load(target);
            var revision = ModelRevision.open(converted);
            assertEquals("", revision.importDiagnostic());
            assertEquals("Wired", revision.definition().layer().kind());
            assertEquals("Expm1", revision.definition().children().getLast().layer().kind());
            var join = revision.definition().children().stream().filter(c -> c.layer().kind().equals("Concat")).findFirst().orElseThrow();
            assertEquals("out:0:nwpOutlook/input", join.attributes().get("input/2"));
            assertEquals(saved.state().schema(), converted.state().schema());
            for (var entry : saved.state().schema().entries())
                assertEquals(-1, saved.state().data(entry.name()).mismatch(converted.state().data(entry.name())));
            var built = revision.build(true);
            var model = built.model().orElseThrow();
            assertEquals(Shape.of(batch, 1, 3), model.outputDescriptor().shape());
            assertTrue(built.prepareTraining(0, model.outputDescriptor(),
                    (prediction, truth) -> prediction.meanSquaredError(truth, LossReduction.NONE),
                    new AdamW(.001, .9, .999, 1e-8, .01), true).program().training().isPresent());
        }
        assertThrows(IOException.class, () -> ConvertGusty.main(new String[]{source.toString(), source.toString()}));
        assertEquals(saved.program(), Artifacts.load(source).program());
        var existing = temp.resolve("batch-1.synmodel");
        var version = Artifacts.versionToken(existing);
        assertThrows(IOException.class, () -> ConvertGusty.main(new String[]{source.toString(), existing.toString(), "4"}));
        assertEquals(version, Artifacts.versionToken(existing));
    }

    @Test void upgradesAnEarlyWiredExportAndResizesItsBatch() {
        var nativeModel = ConvertGusty.convert(legacyGusty(), 1);
        var root = nativeModel.program().structure().orElseThrow();
        var children = new ArrayList<>(root.children());
        var exponential = children.removeLast().layer();
        var affine = children.removeLast();
        var inverse = new LayerInfo(exponential.name(), "InverseLogStandardization", affine.layer().inputs(),
                exponential.outputs(), List.of());
        children.add(new ModelStructure(inverse, List.of(), affine.attributes()));
        var old = new ModelStructure(root.layer(), children, root.attributes());
        var program = new ModelProgram(nativeModel.program().inference(), Optional.empty(), Map.of(), Optional.empty(), Optional.of(old));
        var converted = ConvertGusty.convert(new ModelArtifact(program, nativeModel.state()), 2);
        assertEquals(Shape.of(2, 1, 3), ModelRevision.open(converted).build(true).model().orElseThrow().outputDescriptor().shape());
    }

    @Test void aMissingBranchFailsConversionAndTheGenericReaderKeepsTheOriginalInference() {
        var saved = legacyGusty();
        var root = saved.program().structure().orElseThrow();
        var gusty = root.children().getFirst();
        var missingStation = new ModelStructure(gusty.layer(), gusty.children().subList(1, gusty.children().size()),
                gusty.attributes());
        var incomplete = new ModelStructure(root.layer(), List.of(missingStation, root.children().getLast()), root.attributes());
        var program = new ModelProgram(saved.program().inference(), Optional.empty(), Map.of(), Optional.empty(), Optional.of(incomplete));
        var input = new ModelArtifact(program, saved.state());
        assertEquals("Captured", ModelRevision.open(input).definition().layer().kind());
        assertTrue(assertThrows(IllegalArgumentException.class, () -> ConvertGusty.convert(input, 4))
                .getMessage().contains("Missing Gusty branch: station"));
    }

    // Small saved-format fixture: the three branch wires and the output transform are implicit.
    private static ModelArtifact legacyGusty() {
        var feature = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 1));
        var inputs = List.of(feature, feature, feature);
        var head = Model.builder().input(DataType.FLOAT32, 1, 3).named("head/projection").linear(3)
                .named("head/forecast").reshape(1, 1, 3).build();
        var children = new ArrayList<ModelStructure>();
        for (String branch : List.of("station", "nwpHistory", "nwpOutlook"))
            children.add(Model.builder().input(feature).named(branch + "/input").identity().build().structure().children().getFirst());
        children.addAll(head.structure().children());
        var model = Model.define(head.precision(), inputs, head.schema(), head.stateInputs(), head.initializations(),
                (values, state, mode) -> {
                    var joined = Tensor.concat(1, values.toArray(Tensor[]::new));
                    var forecast = head.forward(List.of(joined), state, mode).outputs().getFirst();
                    return ForwardResult.of(forecast.mul(ScalarValue.float32(0.5f)).add(ScalarValue.float32(1)).expm1());
                });
        var outputs = model.outputDescriptors();
        var legacy = new ModelStructure(new LayerInfo("forecast", "Gusty", inputs, outputs, head.parameters()), children, Map.of());
        var transform = new ModelStructure(new LayerInfo("inverse", "Transform", outputs, outputs, List.of()), List.of(), Map.of());
        var root = new ModelStructure(new LayerInfo("model", "Sequential", inputs, outputs, head.parameters()), List.of(legacy, transform), Map.of());
        return artifact(model.withInspection(List.of(), root));
    }

    private static ModelArtifact artifact(Model model) {
        var data = model.inputDescriptors().stream().map(Tensor::input).toList();
        var inputs = new ArrayList<>(data);
        model.schema().entries().forEach(entry -> inputs.add(model.stateInputs().get(entry.name())));
        var graph = StateCapture.capture(CaptureRequest.forward(model.forward(data)).withInputs(inputs),
                model.schema(), model.stateInputs(), Map.of());
        return new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of(), Optional.empty(), Optional.of(model.structure())),
                model.initialState());
    }
}
