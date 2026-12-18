package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.tensor.Tensor;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/** An ordered fan-in declaration shared by Java forwarding and authored capture. */
public record WiredPlan(String name, List<WiredPlan.Block> blocks, List<WiredPlan.Port> outputs, LayerState state)
        implements DeclaredPlan {
    /** A root input (-1) or an output of a preceding zero-based block. */
    public record Port(int blockIndex, int outputIndex) {
        public Port {
            if (blockIndex < -1 || outputIndex < 0)
                throw new IllegalArgumentException("Invalid wired port: block " + blockIndex + ", port " + outputIndex);
        }
    }

    public record Block(String name, Model model, List<Port> operands) {
        public Block {
            StateEntry.validateName(name);
            Objects.requireNonNull(model, "model");
            operands = List.copyOf(operands);
            if (operands.size() != model.inputDescriptors().size())
                throw new IllegalArgumentException("Wrong operand count at wired block " + name + ": expected "
                        + model.inputDescriptors().size() + ", got " + operands.size());
        }

        /** Keep already-scoped names when mounting this model under its declared boundary. */
        public ModelStructure scope(ModelStructure structure) {
            if (structure.layer().kind().equals("Sequential") && structure.children().size() == 1
                    && structure.anchor().isEmpty() && structure.stateUses().isEmpty()
                    && structure.attributes().isEmpty()) {
                var child = structure.children().getFirst();
                var layer = child.layer();
                var anchor = child.anchor().orElse(null);
                if (layer.name().equals(name) && layer.inputs().equals(structure.layer().inputs())
                        && layer.outputs().equals(structure.layer().outputs())
                        && sameStateNames(layer, structure.layer())
                        && anchor != null && anchor.region().isEmpty()
                        && model.source().filter(source -> source.computation().forwardOutputCount() == 1
                                && source.computation().graph().forwardOutputs().getFirst().equals(anchor.result())).isPresent())
                    return scope(child, name + "/", true);
            }
            return scope(structure, name + "/", true);
        }

        private static boolean sameStateNames(LayerInfo child, LayerInfo group) {
            var names = new HashSet<>(child.stateNames());
            return names.size() == group.stateNames().size() && names.containsAll(group.stateNames());
        }

        private ModelStructure scope(ModelStructure structure, String prefix, boolean root) {
            var layer = structure.layer();
            String scoped = root ? name : layer.name().startsWith(prefix) ? layer.name() : prefix + layer.name();
            var boundary = new LayerInfo(scoped, layer.kind(), layer.inputs(), layer.outputs(), layer.stateNames());
            return new ModelStructure(boundary,
                    structure.children().stream().map(child -> scope(child, prefix, false)).toList(),
                    structure.attributes(), structure.useId(), structure.stateUses(), structure.anchor());
        }
    }

    public WiredPlan {
        StateEntry.validateName(name);
        blocks = List.copyOf(blocks);
        outputs = List.copyOf(outputs);
        Objects.requireNonNull(state, "state");
        if (outputs.isEmpty()) throw new IllegalArgumentException("Wired model requires at least one output: " + name);
        var names = new HashSet<String>();
        for (int i = 0; i < blocks.size(); i++) {
            var block = blocks.get(i);
            if (!names.add(block.name())) throw new IllegalArgumentException("Duplicate wired block: " + block.name());
            state.names(block.model());
            validatePorts(block.operands(), blocks, i, block.name(), "operand");
        }
        validatePorts(outputs, blocks, blocks.size(), name, "output");
    }

    private static void validatePorts(List<Port> ports, List<Block> blocks, int limit, String name, String role) {
        for (int i = 0; i < ports.size(); i++) {
            var port = ports.get(i);
            if (port.blockIndex() >= limit)
                throw new IllegalArgumentException("Wired " + role + " " + i + " at " + name
                        + " must refer to a root input or an earlier block, got block " + port.blockIndex());
            if (port.blockIndex() < 0) continue;
            var producer = blocks.get(port.blockIndex());
            if (port.outputIndex() >= producer.model().outputDescriptors().size())
                throw new IllegalArgumentException("Wired " + role + " " + i + " at " + name
                        + " refers to missing output " + port.outputIndex() + " of block " + producer.name());
        }
    }

    public List<Tensor> operands(Block block, List<Tensor> inputs, List<List<Tensor>> values) {
        return resolve(block.operands(), inputs, values, block.name(), "operand");
    }

    public List<Tensor> publications(List<Tensor> inputs, List<List<Tensor>> values) {
        return resolve(outputs, inputs, values, name, "output");
    }

    private static List<Tensor> resolve(List<Port> ports, List<Tensor> inputs, List<List<Tensor>> values,
                                        String name, String role) {
        var result = new ArrayList<Tensor>(ports.size());
        for (int i = 0; i < ports.size(); i++) {
            var port = ports.get(i);
            if (port.blockIndex() == -1) {
                if (port.outputIndex() >= inputs.size())
                    throw new IllegalArgumentException("Wired " + role + " " + i + " at " + name
                            + " refers to missing root input " + port.outputIndex());
                result.add(inputs.get(port.outputIndex()));
            } else {
                result.add(values.get(port.blockIndex()).get(port.outputIndex()));
            }
        }
        return result;
    }

    @Override public ForwardResult apply(List<Tensor> inputs, Map<String, Tensor> bindings, ForwardMode mode) {
        Map<String, Tensor> updates = mode == ForwardMode.TRAINING ? new LinkedHashMap<>() : Map.of();
        var values = new ArrayList<List<Tensor>>(blocks.size());
        for (var block : blocks)
            values.add(state.forward(block.model(), operands(block, inputs, values), bindings, mode, updates).outputs());
        return new ForwardResult(publications(inputs, values), updates);
    }

    @Override public ModelStructure declaration(LayerInfo boundary) {
        var children = blocks.stream()
                .map(block -> block.scope(block.model().structure().rebase("", state.names(block.model()))))
                .toList();
        var root = new LayerInfo(name, "Wired", boundary.inputs(), boundary.outputs(), boundary.stateNames());
        return new ModelStructure(root, children, Map.of());
    }

    @Override public ModelStructure fallbackDeclaration(ModelStructure boundary, Presentation presentation) {
        var children = new ArrayList<ModelStructure>(blocks.size());
        for (int i = 0; i < blocks.size(); i++) {
            // Resolve the scoped root using its real anchors before projecting a Java-only view.
            children.add(presentation.describe(blocks.get(i).model(), boundary.children().get(i)));
        }
        return new ModelStructure(boundary.layer(), children, boundary.attributes());
    }
}
