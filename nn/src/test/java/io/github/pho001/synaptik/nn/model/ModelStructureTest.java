package io.github.pho001.synaptik.nn.model;

import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Function;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class ModelStructureTest {
    private static final TensorDescriptor VECTOR = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));

    @Test
    void customDefinitionsStayOpaqueAndFlatBuildersGetSequentialRoots() {
        Fixture fixture = fixture();
        Model custom = fixture.model();
        fixture.forbidForward().set(true);
        assertEquals("Custom", custom.structure().layer().kind());
        assertTrue(custom.structure().children().isEmpty());
        assertEquals(custom.layers().getFirst(), custom.structure().layer());
        assertEquals(List.of("weight"), custom.structure().layer().stateNames());
        assertSame(custom.structure(), custom.summary().structure());
        assertEquals(1, fixture.calls().get());

        Model sequential = Model.builder().input(DataType.FLOAT32, 2).relu().build();
        assertEquals("Sequential", sequential.structure().layer().kind());
        assertEquals(sequential.inputDescriptors(), sequential.structure().layer().inputs());
        assertEquals(sequential.outputDescriptors(), sequential.structure().layer().outputs());
        assertEquals(sequential.layers(), sequential.structure().children().stream()
                .map(ModelStructure::layer).toList());
    }

    @Test
    void constructionAndInspectionNeverRepeatInferenceOrInitializeState() {
        var declarations = new AtomicInteger();
        Fixture fixture = fixture(boundary -> {
            declarations.incrementAndGet();
            assertEquals(layer("model", "Custom", List.of("weight")), boundary);
            var labeled = new LayerInfo("fused", "CustomBlock", boundary.inputs(), boundary.outputs(), boundary.stateNames());
            return new ModelStructure(labeled, List.of(new ModelStructure(boundary, List.of(), Map.of())),
                    Map.of("description", "identity computation"));
        });
        Model original = fixture.model();
        ModelStructure tree = original.structure();
        fixture.forbidForward().set(true);
        Model configured = original.withInitialization("weight", (entry, seed) -> {
            throw new AssertionError("Inspection must not initialize state");
        }, 23).withTrainableParameters(List.of());
        assertEquals(1, fixture.calls().get());
        assertEquals(1, declarations.get());
        assertEquals("fused", original.layers().getFirst().name());
        assertTrue(original.source().isEmpty());
        assertSame(tree, configured.structure());
        assertSame(original.schema(), configured.schema());
        assertSame(original.stateInputs(), configured.stateInputs());
        assertSame(original.stateInputs().get("weight"), configured.stateInputs().get("weight"));
        assertSame(original.precision(), configured.precision());
        assertEquals(17, original.initializations().get("weight").seed());
        assertEquals(23, configured.initializations().get("weight").seed());
        assertTrue(configured.trainableParameters().isEmpty());
        assertEquals(List.of("weight"), original.trainableParameters());
        assertSame(tree, configured.summary().structure());
        assertEquals(2, configured.summary().parameterCount());
        assertEquals(1, fixture.calls().get());

        fixture.forbidForward().set(false);
        Tensor input = Tensor.input(VECTOR);
        assertSame(input, configured.forward(input));
        assertEquals(2, fixture.calls().get());
    }

    @Test
    void customDeclarationSnapshotsCallerCollections() {
        LayerInfo boundary = layer("scope", "CustomBlock", List.of("weight"));
        var child = new ModelStructure(layer("detail", "Custom", List.of("weight")), List.of(), Map.of());
        var children = new ArrayList<>(List.of(child));
        var attributes = new LinkedHashMap<>(Map.of("description", "original"));
        var model = fixture(ignored -> new ModelStructure(boundary, children, attributes)).model();
        children.clear();
        attributes.put("description", "replacement");
        var tree = model.structure();
        assertEquals(List.of(child), tree.children());
        assertEquals(Map.of("description", "original"), tree.attributes());
        assertEquals(List.of(boundary), model.layers());
        assertThrows(UnsupportedOperationException.class, () -> tree.children().clear());
        assertThrows(UnsupportedOperationException.class, () -> tree.attributes().clear());
        assertThrows(UnsupportedOperationException.class, () -> model.layers().clear());
        assertThrows(NullPointerException.class, () -> new ModelStructure(null, List.of(), Map.of()));
    }

    @Test
    void rebasingRecursesAndCustomSummaryCountsCanonicalStateOnce() {
        ModelStructure first = new ModelStructure(layer("first", "Custom", List.of("firstWeight")),
                List.of(new ModelStructure(layer("first/detail", "Custom", List.of("firstWeight")),
                        List.of(), Map.of("source", "firstWeight"))), Map.of());
        ModelStructure second = new ModelStructure(layer("second", "Custom", List.of("secondWeight")),
                List.of(), Map.of());
        ModelStructure original = new ModelStructure(layer("block", "Repeat", List.of("firstWeight", "secondWeight")),
                List.of(first, second), Map.of("sharing", "shared"));
        ModelStructure rebound = original.rebase("scope/", Map.of("firstWeight", "weight", "secondWeight", "weight"));
        assertEquals("scope/block", rebound.layer().name());
        assertEquals(List.of("weight", "weight"), rebound.layer().stateNames());
        assertEquals(List.of("scope/first", "scope/second"), rebound.children().stream()
                .map(child -> child.layer().name()).toList());
        ModelStructure detail = rebound.children().getFirst().children().getFirst();
        assertEquals("scope/first/detail", detail.layer().name());
        assertEquals(List.of("weight"), detail.layer().stateNames());
        assertEquals(Map.of("source", "firstWeight"), detail.attributes());
        assertEquals(Map.of("sharing", "shared"), rebound.attributes());
        assertEquals(List.of("firstWeight"), original.children().getFirst().layer().stateNames());
        ModelSummary summary = fixture(ignored -> rebound).model().summary();
        assertEquals(2, summary.parameterCount());
        assertEquals(8, summary.stateBytes());
        assertEquals(List.of(2L), summary.rows().stream().map(ModelSummary.Row::parameterCount).toList());
        assertThrows(IllegalArgumentException.class, () -> original.rebase("scope/", Map.of("firstWeight", "weight")));
        ModelStructure missingInChild = new ModelStructure(layer("outer", "Custom", List.of()),
                List.of(first), Map.of());
        assertThrows(IllegalArgumentException.class, () -> missingInChild.rebase("scope/", Map.of()));
    }

    @Test
    void declarationsRejectUnknownStateMismatchedRootBoundariesAndAuthoredAnchors() {
        LayerInfo valid = layer("scope", "Custom", List.of("weight"));
        var unknown = new ModelStructure(layer("unknown", "Custom", List.of("missing")), List.of(), Map.of());
        assertThrows(IllegalArgumentException.class, () -> fixture(ignored -> unknown));
        assertThrows(IllegalArgumentException.class, () -> fixture(ignored ->
                new ModelStructure(valid, List.of(unknown), Map.of())));
        var anchored = new ModelStructure(valid, List.of(), Map.of(), Optional.of(UUID.randomUUID()), List.of(),
                Optional.of(new ModelStructure.Anchor(List.of(), new ValueId(0))));
        assertThrows(IllegalArgumentException.class, () -> fixture(ignored ->
                new ModelStructure(valid, List.of(anchored), Map.of())));
        TensorDescriptor other = new TensorDescriptor(DataType.FLOAT64, Shape.of(2));
        for (LayerInfo invalid : List.of(
                new LayerInfo("badInput", "Custom", List.of(other), List.of(VECTOR), List.of()),
                new LayerInfo("badOutput", "Custom", List.of(VECTOR), List.of(other), List.of()),
                new LayerInfo("badArity", "Custom", List.of(VECTOR, VECTOR), List.of(VECTOR), List.of()))) {
            assertThrows(IllegalArgumentException.class, () -> fixture(ignored ->
                    new ModelStructure(invalid, List.of(), Map.of())));
        }
    }

    @Test
    void transformsPreserveNestedScopesConfigurationAndCompatibleFlatRows() {
        LayerInfo boundary = layer("fused", "Sequential", List.of("weight"));
        Fixture fixture = fixture(inferred -> new ModelStructure(boundary,
                List.of(new ModelStructure(inferred, List.of(), Map.of())), Map.of("description", "identity")));
        Model original = fixture.model().withTrainableParameters(List.of());
        ModelStructure tree = original.structure();
        Model transformed = original.then(value -> value.reshape(1, 2));
        assertEquals("Sequential", transformed.structure().layer().kind());
        assertSame(tree, transformed.structure().children().getFirst());
        assertEquals(Map.of("description", "identity"), transformed.structure().children().getFirst().attributes());
        ModelStructure transform = transformed.structure().children().getLast();
        assertEquals("Transform", transform.layer().kind());
        assertEquals(original.outputDescriptors(), transform.layer().inputs());
        assertEquals(transformed.outputDescriptors(), transform.layer().outputs());
        assertEquals(transformed.outputDescriptors(), transformed.structure().layer().outputs());
        assertEquals(List.of(boundary, transform.layer()), transformed.layers());
        assertSame(original.schema(), transformed.schema());
        assertSame(original.stateInputs().get("weight"), transformed.stateInputs().get("weight"));
        assertEquals(original.initializations(), transformed.initializations());
        assertTrue(transformed.trainableParameters().isEmpty());
        assertEquals(original.precision(), transformed.precision());
        Model twice = transformed.then(Tensor::relu);
        assertSame(tree, twice.structure().children().getFirst());
        assertEquals(List.of("Sequential", "Transform", "Transform"), twice.structure().children().stream()
                .map(child -> child.layer().kind()).toList());
        assertEquals(2, twice.summary().parameterCount());
        assertEquals(List.of(2L, 0L, 0L), twice.summary().rows().stream()
                .map(ModelSummary.Row::parameterCount).toList());
    }

    @Test
    void suppliedTiedWeightsRemainInspectableFromEveryUseWithoutDoubleCounting() {
        Tensor weight = Tensor.input(DataType.FLOAT64, Shape.of(2, 2));
        Model model = Model.builder().input(DataType.FLOAT64, 2, 2)
                .named("first").linear(weight).named("second").linear(weight).build();
        var nodes = model.structure().children();
        assertEquals(List.of("first/weight"), nodes.getFirst().layer().stateNames());
        assertEquals(nodes.getFirst().layer().stateNames(), nodes.getLast().layer().stateNames());
        for (var node : nodes) {
            var entry = model.schema().entry(node.layer().stateNames().getFirst());
            assertEquals(StateRole.PARAMETER, entry.role());
            assertEquals(weight.descriptor(), entry.descriptor());
        }
        assertEquals(4, model.summary().parameterCount());
        assertEquals(32, model.summary().stateBytes());
        assertEquals(List.of(4L, 0L), model.summary().rows().stream().map(ModelSummary.Row::parameterCount).toList());
    }

    private static LayerInfo layer(String name, String kind, List<String> stateNames) {
        return new LayerInfo(name, kind, List.of(VECTOR), List.of(VECTOR), stateNames);
    }

    private static Fixture fixture() {
        return fixture(null);
    }

    private static Fixture fixture(Function<LayerInfo, ModelStructure> declaration) {
        var calls = new AtomicInteger();
        var forbidForward = new AtomicBoolean();
        Tensor weight = Tensor.input(VECTOR);
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, VECTOR)));
        var bindings = Map.of("weight", weight);
        var initializations = Map.of("weight", new Model.Initialization((entry, seed) -> {
            throw new AssertionError("Inspection must not initialize state");
        }, 17));
        Model.Definition definition = (inputs, state, mode) -> {
            if (forbidForward.get()) throw new AssertionError("Inspection must not invoke definition");
            calls.incrementAndGet();
            return ForwardResult.of(inputs);
        };
        Model model = declaration == null
                ? Model.define(PrecisionPolicy.FLOAT32, List.of(VECTOR), schema, bindings, initializations, definition)
                : Model.define(PrecisionPolicy.FLOAT32, List.of(VECTOR), schema, bindings, initializations, definition, declaration);
        return new Fixture(model, calls, forbidForward);
    }

    private record Fixture(Model model, AtomicInteger calls, AtomicBoolean forbidForward) {}
}
