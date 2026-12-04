package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.StructuredGraph.Annotated;
import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Builtin;
import io.github.pho001.synaptik.artifact.StructuredGraph.If;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kernel;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kind;
import io.github.pho001.synaptik.artifact.StructuredGraph.Loop;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.Scan;
import io.github.pho001.synaptik.artifact.StructuredGraph.SequenceMap;
import io.github.pho001.synaptik.artifact.StructuredGraph.Step;
import io.github.pho001.synaptik.artifact.StructuredGraph.StoredInput;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueConstant;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.graph.capture.StateBinding;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.StructuredInference;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.function.Function;
import java.util.function.Supplier;

/** Transformations that make a private structured random stream an ordinary data dependency. */
public final class StructuredRandom {
    private StructuredRandom() {}

    /**
     * Adds a cursor after the existing formal inputs and returns the next cursor after the existing
     * results. Only the selected branch and performed iterations advance it. The original block is
     * unchanged, and the transformed block no longer reads or writes the selected private stream.
     * Names from {@code fresh} must not collide with the existing names or the entry name.
     * SequenceMap with a private stream becomes a serial loop with typed sequence carries.
     * Batched Scan serializes rows when they share this cursor. Another private stream is rejected.
     */
    public static Block thread(Block region, StateEntry stream, String entry, Supplier<String> fresh) {
        var pass = threading(stream, fresh);
        pass.inspect(region);
        return pass.block(region, pass.port(entry), region.inputs().size(), region.outputs().size(), Map.of());
    }

    /**
     * Clones one lexical effect at compatible replacement captures and an explicit entry cursor.
     * The fragment has no formal inputs; its results are the renamed instruction results followed
     * by the successor cursor. Its steps can be inserted after the captures in the caller.
     * Captures are keyed by the original name and supply the replacement port's name and type.
     * This only substitutes names; it does not re-infer descriptors. To specialize an effect,
     * thread it at its original capture descriptors before rebinding the resulting steps.
     */
    public static Block threadEffect(Step effect, StateEntry stream, String entry, Map<String, Port> captures,
                                     Supplier<String> fresh) {
        var fragment = new Block(List.of(), List.of(effect), effect.outputs());
        var names = new HashMap<String, String>();
        var scope = new HashMap<String, Port>();
        captures.forEach((original, port) -> {
            if (!original.equals(port.name())) names.put(original, port.name());
            scope.put(port.name(), port);
        });
        var rebound = new Renaming(fresh).block(fragment, names);
        var pass = threading(stream, fresh);
        pass.inspect(rebound);
        return pass.block(rebound, pass.port(entry), -1, rebound.outputs().size(), scope);
    }

    private static Threading threading(StateEntry stream, Supplier<String> fresh) {
        if (stream.role() != StateRole.RNG || !stream.descriptor().equals(StructuredInference.state()))
            throw new IllegalArgumentException("Explicit random replay requires a private INT64[2] RNG slot");
        return new Threading(stream, fresh);
    }

    record Renaming(Supplier<String> fresh, Function<String, String> capture) {
        Renaming(Supplier<String> fresh) { this(fresh, Function.identity()); }

        Block block(Block block, Map<String, String> captures) {
            var scope = new HashMap<>(captures);
            var formals = define(block.inputs(), scope);
            var steps = new ArrayList<Step>(block.steps().size());
            for (var declared : block.steps()) {
                var outputs = declared.outputs().stream().map(p -> new Port(fresh.get(), p.type())).toList();
                steps.add(step(declared, scope, outputs));
                for (int i = 0; i < outputs.size(); i++) scope.put(declared.outputs().get(i).name(), outputs.get(i).name());
            }
            var outputs = block.outputs().stream().map(p -> new Port(name(p.name(), scope), p.type())).toList();
            var quantization = block.quantization().stream().map(binding -> binding.rename(n -> name(n, scope))).toList();
            return new Block(formals, steps, outputs, block.description(), quantization);
        }

        Step step(Step declared, Map<String, String> scope, List<Port> outputs) {
            var original = declared instanceof Annotated a ? a.operation() : declared;
            var renamed = switch (original) {
                case Kernel kernel -> new Kernel(names(kernel.inputs(), scope), outputs, kernel.graph(), kernel.dimensions(), kernel.stateNames());
                case Builtin builtin -> new Builtin(builtin.kind(), names(builtin.inputs(), scope), outputs, builtin.axis(), builtin.flag());
                case ValueConstant constant -> new ValueConstant(outputs.getFirst(), constant.text(), constant.stateNames());
                case StoredInput input -> new StoredInput(outputs.getFirst(), input.stateName(), input.storageType(), input.position());
                case ValueOperation value -> new ValueOperation(value.kind(), names(value.inputs(), scope), outputs, value.integers(), value.text());
                case If branch -> new If(name(branch.condition(), scope), block(branch.whenTrue(), scope), block(branch.whenFalse(), scope), outputs);
                case Loop loop -> new Loop(loop.tripCount().map(n -> name(n, scope)), loop.condition().map(n -> name(n, scope)),
                        names(loop.initial(), scope), block(loop.body(), scope), outputs);
                case Scan scan -> new Scan(scan.lengths().map(n -> name(n, scope)), scan.batched(), names(scan.inputs(), scope),
                        scan.inputAxes(), scan.reverseInputs(), scan.outputAxes(), scan.reverseOutputs(), block(scan.body(), scope), outputs);
                case SequenceMap map -> new SequenceMap(names(map.inputs(), scope), block(map.body(), scope), outputs);
                case Annotated ignored -> throw new AssertionError("Nested instruction annotations");
            };
            if (!(declared instanceof Annotated annotation)) return renamed;
            var described = new HashMap<>(scope);
            for (int i = 0; i < outputs.size(); i++) described.put(declared.outputs().get(i).name(), outputs.get(i).name());
            return new Annotated(renamed, annotation.descriptions(), names(annotation.ports(), described));
        }

        private List<Port> define(List<Port> ports, Map<String, String> scope) {
            return ports.stream().map(port -> {
                String replacement = fresh.get();
                scope.put(port.name(), replacement);
                return new Port(replacement, port.type());
            }).toList();
        }

        private List<String> names(List<String> names, Map<String, String> scope) {
            return names.stream().map(n -> name(n, scope)).toList();
        }

        private String name(String original, Map<String, String> scope) {
            var local = scope.get(original);
            return local == null ? capture.apply(original) : local;
        }
    }

    private record Change(Step step, List<Step> before, Port next) {
        Change(Step step, Port next) { this(step, List.of(), next); }
    }

    private static final class Threading {
        private static final ValueType.Tensor INDEX = new ValueType.Tensor(new TensorDescriptor(DataType.INT64, Shape.scalar()));
        private static final ValueType.Tensor BOOLEAN = new ValueType.Tensor(new TensorDescriptor(DataType.BOOL, Shape.scalar()));
        private final StateEntry stream;
        private final Supplier<String> fresh;
        private final IdentityHashMap<Step, Boolean> effects = new IdentityHashMap<>();
        private final IdentityHashMap<Block, Boolean> blocks = new IdentityHashMap<>();

        Threading(StateEntry stream, Supplier<String> fresh) {
            this.stream = stream;
            this.fresh = fresh;
        }

        Port port(String name) { return new Port(name, new ValueType.Tensor(stream.descriptor())); }

        boolean inspect(Block block) {
            var prior = blocks.get(block);
            if (prior != null) return prior;
            boolean has = false;
            for (var declared : block.steps()) {
                var step = declared instanceof Annotated wrapper ? wrapper.operation() : declared;
                boolean draws = switch (step) {
                    case Kernel kernel -> inspect(kernel);
                    case If branch -> inspect(branch.whenTrue()) | inspect(branch.whenFalse());
                    case Loop loop -> inspect(loop.body());
                    case Scan scan -> inspect(scan.body());
                    case SequenceMap map -> inspect(map.body());
                    default -> false;
                };
                if (draws) effects.put(step, true);
                has |= draws;
            }
            blocks.put(block, has);
            return has;
        }

        private boolean inspect(Kernel kernel) {
            boolean uses = false;
            for (var entry : kernel.graph().schema().entries()) if (entry.role() == StateRole.RNG) {
                if (!stream.name().equals(kernel.stateNames().get(entry.name())) || !entry.descriptor().equals(stream.descriptor()))
                    throw new IllegalArgumentException("Explicit random replay encountered another private stream: " + entry.name());
                uses = true;
            }
            return uses;
        }

        Block block(Block old, Port start, int inputIndex, int outputIndex, Map<String, Port> captures) {
            var next = start;
            List<Step> statements = old.steps();
            if (blocks.get(old)) {
                statements = new ArrayList<>(old.steps().size());
                var scope = new HashMap<>(captures);
                for (var input : old.inputs()) scope.put(input.name(), input);
                for (var declared : old.steps()) {
                    var step = declared instanceof Annotated wrapper ? wrapper.operation() : declared;
                    if (effects.containsKey(step)) {
                        var rewritten = step(step, next, scope);
                        next = rewritten.next();
                        statements.addAll(rewritten.before());
                        statements.add(declared instanceof Annotated wrapper
                                ? new Annotated(rewritten.step(), wrapper.descriptions(), wrapper.ports()) : rewritten.step());
                    } else statements.add(declared);
                    for (var output : step.outputs()) scope.put(output.name(), output);
                }
            }
            return new Block(inputIndex < 0 ? old.inputs() : insert(old.inputs(), inputIndex, start), statements,
                    insert(old.outputs(), outputIndex, next), old.description(), old.quantization());
        }

        private Change step(Step step, Port start, Map<String, Port> scope) {
            return switch (step) {
                case Kernel kernel -> kernel(kernel, start);
                case If branch -> {
                    var next = port(fresh.get());
                    var yes = branch.whenTrue();
                    var no = branch.whenFalse();
                    yield new Change(new If(branch.condition(), block(yes, start, -1, yes.outputs().size(), scope),
                            block(no, start, -1, no.outputs().size(), scope), insert(branch.outputs(), branch.outputs().size(), next)), next);
                }
                case Loop loop -> {
                    int carry = loop.initial().size();
                    var next = port(fresh.get());
                    var body = block(loop.body(), port(fresh.get()), carry + 2, carry + 1, scope);
                    yield new Change(new Loop(loop.tripCount(), loop.condition(), insert(loop.initial(), carry, start.name()),
                            body, insert(loop.outputs(), carry, next)), next);
                }
                case Scan scan -> {
                    int carry = scan.carried();
                    var next = port(fresh.get());
                    var body = block(scan.body(), port(fresh.get()), carry, carry, scope);
                    if (scan.batched()) {
                        var lowered = StructuredBatchScan.lower(scan, body, new StructuredBatchScan.Cursor(start, next), scope, fresh);
                        yield new Change(lowered.scan(), lowered.before(), next);
                    }
                    yield new Change(new Scan(scan.lengths(), false, insert(scan.inputs(), carry, start.name()),
                            scan.inputAxes(), scan.reverseInputs(), scan.outputAxes(), scan.reverseOutputs(),
                            body, insert(scan.outputs(), carry, next)), next);
                }
                case SequenceMap map -> sequenceMap(map, start, scope);
                default -> throw new AssertionError(step);
            };
        }

        private Change sequenceMap(SequenceMap map, Port start, Map<String, Port> scope) {
            var before = new ArrayList<Step>();
            var operands = new ArrayList<Port>(map.inputs().size());
            var lengths = new ArrayList<Port>();
            var counted = new HashSet<String>();
            for (var name : map.inputs()) {
                var operand = scope.get(name);
                if (operand == null) throw new IllegalArgumentException("Explicit cursor replay requires a typed SequenceMap operand: " + name);
                operands.add(operand);
                if (operand.type() instanceof ValueType.Sequence && counted.add(name))
                    lengths.add(append(before, StructuredOps.sequenceLength(fresh.get(), operand)));
            }
            // The guard feeds the trip count, so unequal lengths fail even if the first sequence is empty.
            var limit = lengths.size() == 1 ? lengths.getFirst()
                    : append(before, StructuredOps.kernel(lengths, List.of(fresh.get()),
                            args -> List.of(args.getFirst().add(StructuredOps.equalExtentWitness(args)))));

            var old = map.body();
            var threaded = block(old, port(fresh.get()), old.inputs().size(), old.outputs().size(), scope);
            // Moving the formal bindings into the step list must not shadow captures of other map arguments.
            var row = new Renaming(fresh).block(threaded, Map.of());
            var index = new Port(fresh.get(), INDEX);
            var condition = new Port(fresh.get(), BOOLEAN);
            var formals = new ArrayList<Port>(map.outputs().size() + 3);
            formals.add(index);
            formals.add(condition);
            var initial = new ArrayList<String>(map.outputs().size() + 1);
            for (var output : map.outputs()) {
                var element = ((ValueType.Sequence) output.type()).element();
                initial.add(append(before, StructuredOps.sequenceEmpty(fresh.get(), element)).name());
                formals.add(new Port(fresh.get(), output.type()));
            }
            initial.add(start.name());
            formals.add(row.inputs().getLast());
            var steps = new ArrayList<Step>(row.steps().size() + operands.size() + map.outputs().size());
            for (int i = 0; i < operands.size(); i++) {
                var source = operands.get(i);
                if (source.type() instanceof ValueType.Sequence)
                    source = append(steps, StructuredOps.sequenceAt(fresh.get(), source, index));
                bind(steps, source, row.inputs().get(i));
            }
            steps.addAll(row.steps());
            var results = new ArrayList<Port>(formals.size() - 1);
            results.add(condition);
            for (int i = 0; i < map.outputs().size(); i++) {
                var carry = formals.get(i + 2);
                var element = ((ValueType.Sequence) carry.type()).element();
                var member = row.outputs().get(i);
                if (!element.accepts(member.type())) {
                    var aligned = new Port(fresh.get(), element);
                    bind(steps, member, aligned);
                    member = aligned;
                }
                results.add(append(steps, new Builtin(Kind.SEQUENCE_INSERT, List.of(carry.name(), member.name()),
                        List.of(new Port(fresh.get(), carry.type())), 0, false)));
            }
            results.add(row.outputs().getLast());
            var body = new Block(formals, steps, results, row.description(), row.quantization());
            var next = port(fresh.get());
            return new Change(new Loop(Optional.of(limit.name()), Optional.empty(), initial, body,
                    insert(map.outputs(), map.outputs().size(), next)), before, next);
        }

        private static void bind(List<Step> steps, Port source, Port target) {
            var kind = target.type() instanceof ValueType.OptionalValue && !(source.type() instanceof ValueType.OptionalValue)
                    ? Kind.OPTIONAL : Kind.IDENTITY;
            steps.add(new Builtin(kind, List.of(source.name()), List.of(target), 0, false));
        }

        private static Port append(List<Step> steps, Step step) {
            steps.add(step);
            return step.outputs().getFirst();
        }

        private Change kernel(Kernel old, Port start) {
            var graph = old.graph();
            var schema = graph.schema().entries();
            var entryAt = new byte[graph.graph().graph().inputs().size()];
            var entries = new ArrayList<StateEntry>(schema.size());
            var bindings = new ArrayList<StateBinding>(schema.size());
            var links = new HashMap<String, String>();
            boolean writes = false;
            for (int i = 0; i < schema.size(); i++) {
                var entry = schema.get(i);
                var binding = graph.bindings().get(i);
                if (entry.role() == StateRole.RNG) {
                    entryAt[binding.inputIndex()] = 1;
                    writes |= binding.updateIndex().isPresent();
                } else {
                    entryAt[binding.inputIndex()] = 2;
                    entries.add(entry);
                    bindings.add(binding);
                    links.put(entry.name(), old.stateNames().get(entry.name()));
                }
            }
            var inputs = new ArrayList<String>(entryAt.length - entries.size());
            for (int i = 0, external = 0; i < entryAt.length; i++) {
                if (entryAt[i] == 0) inputs.add(old.inputs().get(external++));
                else if (entryAt[i] == 1) inputs.add(start.name());
            }
            var next = writes ? port(fresh.get()) : start;
            var outputs = writes ? insert(old.outputs(), old.outputs().size(), next) : old.outputs();
            var explicit = new StatefulGraph(graph.graph(), new StateSchema(entries), bindings, outputs.size());
            return new Change(new Kernel(inputs, outputs, explicit, old.dimensions(), links), next);
        }
    }

    private static <T> List<T> insert(List<T> values, int index, T value) {
        var result = new ArrayList<T>(values.size() + 1);
        result.addAll(values.subList(0, index));
        result.add(value);
        result.addAll(values.subList(index, values.size()));
        return result;
    }
}
