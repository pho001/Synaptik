package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.FunctionProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.SparseTensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorShapeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TypeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import java.util.List;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxLocalFunctionsTest {
    @Test void resolvesOverloadsAndScopesVersionsNamesAndSymbolsPerCall() {
        var inner = function("Apply").setOverload("old").addOpsetImport(opset("ai.onnx", 9))
                .addInput("A").addOutput("B").addNode(node("ai.onnx", "Identity", List.of("A"), "B"));
        var unused = function("Apply").addInput("A").addOutput("A");
        var outer = function("Composite").addOpsetImport(opset("", 17)).addOpsetImport(opset("local", 2))
                .addInput("X").addOutput("Y").addNode(node("", "Identity", List.of("X"), "hidden"))
                .addNode(local("Apply", List.of("hidden"), "Y").setOverload("old"))
                .addValueInfo(symbolic("hidden", "D")).addValueInfo(symbolic("Y", "D"));
        var graph = graph().addInput(symbolic("__onnx_local_1", "__onnx_local_2"))
                .addNode(local("Composite", List.of("__onnx_local_1"), "one"))
                .addNode(local("Composite", List.of("__onnx_local_1"), "two"))
                .addNode(node("ai.onnx", "Concat", List.of("one", "two"), "public"))
                .addOutput(value("public"));
        var expanded = expand(graph, inner.build(), unused.build(), outer.build());
        var nodes = expanded.graph().getNodeList();
        assertEquals(List.of(17L, 9L, 17L, 9L, 22L), nodes.stream().map(node -> expanded.nodes().get(node).opset()).toList());
        assertTrue(nodes.stream().allMatch(node -> node.getDomain().isEmpty() && !expanded.nodes().get(node).alias()));
        assertEquals("__onnx_local_1", nodes.get(0).getInput(0));
        assertEquals("__onnx_local_2", symbol(expanded.graph().getInput(0)));
        assertEquals("public", expanded.graph().getOutput(0).getName());
        var first = nodes.get(0).getOutput(0);
        var second = nodes.get(2).getOutput(0);
        assertNotEquals(first, second);
        assertNotEquals("__onnx_local_2", first);
        assertEquals(first, nodes.get(1).getInput(0));
        assertEquals(second, nodes.get(3).getInput(0));
        assertEquals(List.of("one", "two"), nodes.get(4).getInputList());
        var annotations = expanded.graph().getValueInfoList();
        assertEquals(List.of(first, "one", second, "two"), annotations.stream().map(ValueInfoProto::getName).toList());
        assertEquals(symbol(annotations.get(0)), symbol(annotations.get(1)));
        assertEquals(symbol(annotations.get(2)), symbol(annotations.get(3)));
        assertNotEquals(symbol(annotations.get(0)), symbol(annotations.get(2)));
        assertTrue(expanded.nodes().get(nodes.get(1)).path().contains("local::Apply[old]"));
    }

    @Test void renamesShadowingDefinitionsAndKeepsLexicalCapturesInGraphAndGraphs() {
        var beforeShadow = node("", "Identity", List.of("X"), "before");
        var shadow = node("", "Identity", List.of("scratch"), "X");
        var afterShadow = node("", "Pair", List.of("X", "before"), "after");
        var region = graph().addNode(beforeShadow).addNode(shadow).addNode(afterShadow).addOutput(value("after"));
        var formal = graph().addInput(value("X"))
                .addInitializer(TensorProto.newBuilder().setName("scratch"))
                .addSparseInitializer(SparseTensorProto.newBuilder()
                        .setValues(TensorProto.newBuilder().setName("sparse")))
                .addNode(node("local", "Forward", List.of("sparse"), "pass"))
                .addNode(node("", "Triple", List.of("X", "scratch", "pass"), "after"))
                .addOutput(value("after"));
        var forward = function("Forward").addInput("X").addOutput("X");
        var fn = function("Regions").addOpsetImport(opset("", 13)).addOpsetImport(opset("local", 3))
                .addInput("X").addOutput("Y").addNode(node("", "Identity", List.of("X"), "scratch"))
                .addNode(node("", "Regions", List.of("X"), "Y").addAttribute(graphAttr("body", region))
                        .addAttribute(AttributeProto.newBuilder().setName("bodies").setType(AttributeType.GRAPHS)
                                .addGraphs(formal).addGraphs(graph().addOutput(value("X")))));
        var expanded = expand(graph().addInput(value("caller")).addNode(local("Regions", List.of("caller"), "y"))
                .addOutput(value("y")), fn.build(), forward.build());
        var first = expanded.graph().getNode(0);
        var operation = expanded.graph().getNode(1);
        var body = operation.getAttribute(0).getG();
        assertEquals("caller", body.getNode(0).getInput(0));
        assertEquals(first.getOutput(0), body.getNode(1).getInput(0));
        assertNotEquals("caller", body.getNode(1).getOutput(0));
        assertEquals(List.of(body.getNode(1).getOutput(0), body.getNode(0).getOutput(0)), body.getNode(2).getInputList());
        assertEquals(13, expanded.nodes().get(body.getNode(2)).opset());
        var bodies = operation.getAttribute(1).getGraphsList();
        var local = bodies.getFirst();
        var alias = local.getNode(0);
        assertNotEquals("sparse", alias.getInput(0));
        assertEquals(local.getSparseInitializer(0).getValues().getName(), alias.getInput(0));
        assertTrue(expanded.nodes().get(alias).alias());
        var inputs = local.getNode(1).getInputList();
        assertEquals(List.of(local.getInput(0).getName(), local.getInitializer(0).getName(), alias.getOutput(0)), inputs);
        assertNotEquals("caller", inputs.getFirst());
        assertNotEquals(first.getOutput(0), inputs.get(1));
        assertEquals("caller", bodies.get(1).getOutput(0).getName());
    }

    @Test void passesGraphClosuresAcrossCallsWithoutRebindingTheirVersionsOrReferences() {
        var sink = function("Sink").addOpsetImport(opset("", 8)).addInput("X").addOutput("Y").addAttribute("region")
                .addNode(node("", "Region", List.of("X"), "Y").addAttribute(ref("first", "region", AttributeType.GRAPH))
                        .addAttribute(ref("second", "region", AttributeType.GRAPH)));
        var forward = function("Forward").addOpsetImport(opset("local", 1)).addInput("X").addOutput("Y").addAttribute("region")
                .addNode(local("Sink", List.of("X"), "Y").addAttribute(ref("region", "region", AttributeType.GRAPH)));
        var owned = graph().addNode(node("", "Axis", List.of("scratch"), "out")
                .addAttribute(ref("selected", "axis", AttributeType.INT))).addOutput(value("out"));
        var outer = function("Outer").addOpsetImport(opset("", 16)).addOpsetImport(opset("local", 1))
                .addInput("X").addOutput("Y").addAttributeProto(integer("axis", 7))
                .addNode(node("", "Identity", List.of("X"), "scratch"))
                .addNode(local("Forward", List.of("X"), "Y").addAttribute(graphAttr("region", owned)));
        var fromModel = graph().addNode(node("", "Identity", List.of("other"), "out")).addOutput(value("out"));
        var expanded = expand(graph().addInput(value("x")).addInput(value("other"))
                        .addNode(local("Forward", List.of("x"), "a").addAttribute(graphAttr("region", fromModel)))
                        .addNode(local("Outer", List.of("x"), "b")).addOutput(value("a")).addOutput(value("b")),
                sink.build(), forward.build(), outer.build());
        var nodes = expanded.graph().getNodeList();
        var callerFirst = nodes.get(0).getAttribute(0).getG().getNode(0);
        var callerSecond = nodes.get(0).getAttribute(1).getG().getNode(0);
        var ownedFirst = nodes.get(2).getAttribute(0).getG().getNode(0);
        var ownedSecond = nodes.get(2).getAttribute(1).getG().getNode(0);
        assertEquals(8, expanded.nodes().get(nodes.get(0)).opset());
        assertEquals(22, expanded.nodes().get(callerFirst).opset());
        assertEquals(16, expanded.nodes().get(ownedFirst).opset());
        assertEquals("other", callerFirst.getInput(0));
        assertEquals(nodes.get(1).getOutput(0), ownedFirst.getInput(0));
        assertNotEquals(callerFirst.getOutput(0), callerSecond.getOutput(0));
        assertNotEquals(ownedFirst.getOutput(0), ownedSecond.getOutput(0));
        assertEquals("selected", ownedFirst.getAttribute(0).getName());
        assertFalse(ownedFirst.getAttribute(0).hasRefAttrName());
        assertEquals(7, ownedFirst.getAttribute(0).getI());
    }

    @Test void graphDefaultsCaptureTheFunctionFormalsAndItsOtherBoundAttributes() {
        var region = graph().addNode(node("", "Axis", List.of("X"), "out")
                .addAttribute(ref("selected", "axis", AttributeType.INT))).addOutput(value("out"));
        var fn = function("Defaults").addOpsetImport(opset("", 4)).addInput("X").addOutput("Y")
                .addAttributeProto(integer("axis", 2)).addAttributeProto(graphAttr("region", region))
                .addNode(node("", "Region", List.of("X"), "Y").addAttribute(ref("body", "region", AttributeType.GRAPH)));
        var expanded = expand(graph().addInput(value("x"))
                .addNode(local("Defaults", List.of("x"), "y").addAttribute(integer("axis", 11)))
                .addOutput(value("y")), fn.build());
        var inner = expanded.graph().getNode(0).getAttribute(0).getG().getNode(0);
        assertEquals(4, expanded.nodes().get(inner).opset());
        assertEquals("x", inner.getInput(0));
        assertEquals(11, inner.getAttribute(0).getI());
    }

    @Test void metadataDistinguishesStructurallyEqualOperatorsInDifferentRegions() {
        var region = graph().addNode(node("", "Identity", List.of("x"), "y")).addOutput(value("y")).build();
        var expanded = expand(graph().addInput(value("x"))
                .addNode(node("", "Region", List.of("x"), "z").addAttribute(graphAttr("left", region.toBuilder()))
                        .addAttribute(graphAttr("right", region.toBuilder()))).addOutput(value("z")));
        var node = expanded.graph().getNode(0);
        var left = node.getAttribute(0).getG().getNode(0);
        var right = node.getAttribute(1).getG().getNode(0);
        assertEquals(left, right);
        assertNotSame(left, right);
        assertEquals(3, expanded.nodes().size());
        assertTrue(expanded.nodes().get(left).path().contains("attribute left"));
        assertTrue(expanded.nodes().get(right).path().contains("attribute right"));
    }

    @Test void forwardsInputsAndHandlesDiscardedResultsWithoutDefiningBlankValues() {
        var forward = function("Forward").addInput("X").addInput("Optional").addOutput("X").addOutput("Optional").build();
        var expanded = expand(graph().addInput(value("x")).addNode(local("Forward", List.of("x", ""), "y", ""))
                .addOutput(value("y")), forward);
        var alias = expanded.graph().getNode(0);
        assertEquals("Identity", alias.getOpType());
        assertEquals(List.of("x"), alias.getInputList());
        assertEquals(List.of("y"), alias.getOutputList());
        assertTrue(expanded.nodes().get(alias).alias());
        assertEquals(1, expanded.graph().getNodeCount());
        fails(graph().addInput(value("x")).addNode(local("Forward", List.of("x", ""), "y", "z")),
                "forwards an omitted input", forward);
        fails(graph().addInput(value("x")).addNode(local("Forward", List.of("x"), "y", "")), "arity", forward);
        fails(graph().addInput(value("x")).addNode(local("Forward", List.of("x", ""), "y")), "arity", forward);

        var computed = function("Computed").addOpsetImport(opset("", 12)).addInput("X").addInput("Optional")
                .addOutput("Discarded").addOutput("Y")
                .addNode(node("", "OptionalFake", List.of("X", "Optional"), "Discarded", ""))
                .addNode(node("", "Identity", List.of("Discarded"), "Y")).build();
        var nodes = expand(graph().addInput(value("x")).addNode(local("Computed", List.of("x", ""), "", "y"))
                .addOutput(value("y")), computed).graph().getNodeList();
        assertEquals(List.of("x", ""), nodes.getFirst().getInputList());
        assertEquals("", nodes.getFirst().getOutput(1));
        assertFalse(nodes.getFirst().getOutput(0).isEmpty());
        assertEquals(nodes.getFirst().getOutput(0), nodes.get(1).getInput(0));
    }

    @Test void reportsUnboundValuesAndMalformedAttributeReferencesWithProvenance() {
        var authored = function("Ref").addOpsetImport(opset("", 12)).addInput("X").addOutput("Y").addAttribute("p");
        var call = graph().addInput(value("x")).addNode(local("Ref", List.of("x"), "y").addAttribute(integer("p", 1)));
        var body = node("", "Attr", List.of("X"), "Y");
        var unbound = fails(call, "Unbound function attribute reference: missing",
                authored.clone().addNode(body.clone().addAttribute(ref("attribute", "missing", AttributeType.INT))).build());
        assertTrue(unbound.contains("function local::Ref/node #0 ai.onnx::Attr/attribute attribute"));
        fails(call, "Invalid function attribute payload", authored.clone()
                .addNode(body.clone().addAttribute(ref("attribute", "p", AttributeType.INT).setI(0))).build());
        var mismatch = fails(call, "expects FLOAT, got INT", authored.clone()
                .addNode(body.clone().addAttribute(ref("attribute", "p", AttributeType.FLOAT))).build());
        assertTrue(mismatch.contains("graph main/node #0 local::Ref/node #0 ai.onnx::Attr/attribute attribute"));
        fails(call, "Missing function attribute payload", function("Ref").addAttributeProto(
                AttributeProto.newBuilder().setName("p").setType(AttributeType.INT)).build());
        fails(call, "default must be a literal", function("Ref").addAttributeProto(ref("p", "other", AttributeType.INT)).build());
        fails(call, "expects FLOAT, got INT", function("Ref").addInput("X").addOutput("X")
                .addAttributeProto(AttributeProto.newBuilder().setName("p").setType(AttributeType.FLOAT).setF(1)).build());
        fails(call, "Unknown input or graph output: extra", authored.clone()
                .addNode(node("", "Identity", List.of("extra"), "Y")).build());
        fails(graph().addInput(value("x")).addNode(node("", "Attr", List.of("x"), "y")
                .addAttribute(ref("attribute", "p", AttributeType.INT))), "Unbound function attribute reference: p");
    }

    @Test void rejectsCyclesInUncalledGraphDefaultsAndListsButNotFiniteCallerLiterals() {
        var a = function("A").addOpsetImport(opset("local", 1)).addAttributeProto(graphAttr("default_graph",
                graph().addNode(local("B", List.of())))).build();
        var b = function("B").addOpsetImport(opset("", 13)).addOpsetImport(opset("local", 1))
                .addNode(node("", "Region", List.of()).addAttribute(AttributeProto.newBuilder().setName("bodies")
                        .setType(AttributeType.GRAPHS).addGraphs(graph().addNode(local("A", List.of()))))).build();
        var cycle = fails(graph(), "Recursive model-local function reference to local::A", a, b);
        assertTrue(cycle.contains("function local::B/node #0 ai.onnx::Region/attribute bodies[0]/node #0 local::A"));

        var wrap = function("Wrap").addOpsetImport(opset("", 17)).addAttribute("body").addInput("X").addOutput("Y")
                .addNode(node("", "Region", List.of("X"), "Y").addAttribute(ref("body", "body", AttributeType.GRAPH)));
        var smallest = graph().addOutput(value("x"));
        var larger = graph().addNode(local("Wrap", List.of("x"), "inner").addAttribute(graphAttr("body", smallest)))
                .addOutput(value("inner"));
        var expanded = expand(graph().addInput(value("x"))
                .addNode(local("Wrap", List.of("x"), "out").addAttribute(graphAttr("body", larger)))
                .addOutput(value("out")), wrap.build());
        assertEquals(2, expanded.nodes().size());
        var late = graph().addOutput(value("later"));
        fails(graph().addInput(value("x"))
                .addNode(local("Wrap", List.of("x"), "out").addAttribute(graphAttr("body", late)))
                .addNode(node("", "Identity", List.of("x"), "later")), "Unknown input or graph output: later", wrap.build());
    }

    @Test void checksDuplicateDefinitionsAndPerScopeImports() {
        var defaults = function("Shared").setDomain("ai.onnx").build();
        fails(graph(), "Duplicate model-local function definition", defaults, defaults.toBuilder().setDomain("").build());
        fails(graph(), "Missing operator-set import for ai.onnx",
                function("NoImport").addNode(node("", "Constant", List.of(), "out")).build());
        fails(graph().addNode(node("missing", "Op", List.of())), "Missing operator-set import for missing");
        fails(graph().addNode(local("Shared", List.of()).setOverload("unknown")), "Unknown model-local function overload");
        fails(graph(), "Duplicate operator-set import for ai.onnx",
                function("Duplicate").addOpsetImport(opset("", 10)).addOpsetImport(opset("ai.onnx", 11)).build());
    }

    @Test void boundsBothExpandedRegionsAndCallDepth() {
        var region = graph();
        var operator = node("", "Region", List.of());
        for (int i = 0; i < 500; i++) {
            region.addNode(node("", "Op", List.of()));
        }
        for (int i = 0; i < 21; i++) {
            operator.addAttribute(ref("body" + i, "region", AttributeType.GRAPH));
        }
        var repeat = function("Repeat").addOpsetImport(opset("", 1)).addAttributeProto(graphAttr("region", region)).addNode(operator);
        fails(graph().addNode(local("Repeat", List.of())), "10,000-entry limit", repeat.build());

        var chain = new FunctionProto[33];
        chain[32] = function("Link32").build();
        for (int i = 31; i >= 0; i--) {
            chain[i] = function("Link" + i).addOpsetImport(opset("local", 1)).addNode(local("Link" + (i + 1), List.of())).build();
        }
        fails(graph().addNode(local("Link0", List.of())), "32-level limit", chain);
    }

    private static String fails(GraphProto.Builder graph, String fragment, FunctionProto... functions) {
        var failure = assertThrows(IllegalArgumentException.class, () -> expand(graph, functions));
        assertTrue(failure.getMessage().contains(fragment), failure::getMessage);
        return failure.getMessage();
    }

    private static OnnxLocalFunctions.Expanded expand(GraphProto.Builder graph, FunctionProto... functions) {
        return OnnxLocalFunctions.expand(ModelProto.newBuilder().setIrVersion(10).setGraph(graph).addOpsetImport(opset("ai.onnx", 22))
                .addOpsetImport(opset("local", 5)).addAllFunctions(List.of(functions)).build());
    }

    private static GraphProto.Builder graph() { return GraphProto.newBuilder().setName("main"); }
    private static FunctionProto.Builder function(String name) { return FunctionProto.newBuilder().setDomain("local").setName(name); }
    private static ValueInfoProto value(String name) { return ValueInfoProto.newBuilder().setName(name).build(); }

    private static ValueInfoProto symbolic(String name, String dim) {
        return value(name).toBuilder().setType(TypeProto.newBuilder().setTensorType(TypeProto.Tensor.newBuilder().setElemType(1)
                .setShape(TensorShapeProto.newBuilder().addDim(TensorShapeProto.Dimension.newBuilder().setDimParam(dim))))).build();
    }

    private static String symbol(ValueInfoProto info) { return info.getType().getTensorType().getShape().getDim(0).getDimParam(); }

    private static OperatorSetIdProto.Builder opset(String domain, long version) {
        return OperatorSetIdProto.newBuilder().setDomain(domain).setVersion(version);
    }

    private static NodeProto.Builder local(String type, List<String> inputs, String... outputs) {
        return node("local", type, inputs, outputs);
    }

    private static NodeProto.Builder node(String domain, String type, List<String> inputs, String... outputs) {
        return NodeProto.newBuilder().setDomain(domain).setOpType(type).addAllInput(inputs).addAllOutput(List.of(outputs));
    }

    private static AttributeProto.Builder graphAttr(String name, GraphProto.Builder graph) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.GRAPH).setG(graph);
    }

    private static AttributeProto.Builder integer(String name, long value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.INT).setI(value);
    }

    private static AttributeProto.Builder ref(String name, String target, AttributeType type) {
        return AttributeProto.newBuilder().setName(name).setRefAttrName(target).setType(type);
    }
}
