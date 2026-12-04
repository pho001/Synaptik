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
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueConstant;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueKind;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.function.Consumer;
import java.util.function.Function;
import java.util.function.Supplier;

/** Keeps the discrete, checked membership replay separate from the selected tensor computation. */
final class EditedSequenceObjective {
    private static final ValueType.Tensor INDEX = new ValueType.Tensor(new TensorDescriptor(DataType.INT64, Shape.scalar()));

    record Prepared(Block block, List<Port> point, List<Step> prelude) {}
    private record Selection(String base, List<Builtin> edits) {}
    private record Member(long tag, Port value) {}
    private record Visit(String name, Step ready) {}

    private final Map<String, Port> types = new HashMap<>();
    private final Map<String, Step> definitions = new HashMap<>();
    private final Map<String, Port> actual = new HashMap<>();
    private final List<Step> prelude = new ArrayList<>();
    private final Supplier<String> fresh;
    private final EditedSequenceObjective root;
    private long nextTag;

    private EditedSequenceObjective(List<Port> formals, List<Port> point, Supplier<String> fresh) {
        this.fresh = fresh;
        root = this;
        for (int i = 0; i < formals.size(); i++) {
            var formal = formals.get(i);
            types.put(formal.name(), formal);
            actual.put(formal.name(), point.get(i));
        }
    }

    private EditedSequenceObjective(EditedSequenceObjective outer) {
        fresh = outer.fresh;
        root = outer.root;
        types.putAll(outer.types);
        definitions.putAll(outer.definitions);
        actual.putAll(outer.actual);
    }

    static Optional<Prepared> prepare(Block block, List<Port> point, Supplier<String> fresh) {
        var plan = new EditedSequenceObjective(block.inputs(), point, fresh);
        var formals = new ArrayList<>(block.inputs());
        var operands = new ArrayList<>(point);
        var expressions = new ArrayList<Step>(block.steps().size());
        for (var step : block.steps()) {
            var selection = step instanceof Builtin select && select.kind() == Kind.SEQUENCE_AT
                    ? plan.selection(select.inputs().getFirst()) : null;
            if (selection == null || selection.edits().isEmpty() && !plan.construction(selection.base())) {
                expressions.add(step);
            } else {
                var select = (Builtin) step;
                var at = plan.fixed(select.inputs().getLast());
                if (at == null) return Optional.empty();
                var projection = plan.project(selection, expressions, false);
                if (projection == null) return Optional.empty();
                var origin = append(plan.prelude, StructuredOps.sequenceAt(fresh.get(), projection.shadow(), at));
                formals.add(origin);
                operands.add(origin);
                var expression = projection.member().apply(origin);
                expressions.addAll(expression.steps());
                expressions.add(new Builtin(Kind.IDENTITY, List.of(expression.outputs().getFirst().name()), select.outputs(), 0, false));
            }
            plan.define(step);
        }
        return Optional.of(new Prepared(new Block(formals, expressions, block.outputs()), operands, plan.prelude));
    }

    private void define(Step step) {
        for (var port : step.outputs()) {
            types.put(port.name(), port);
            definitions.put(port.name(), step);
        }
    }

    private boolean construction(String name) {
        return definitions.get(name) instanceof Builtin builtin && builtin.kind() == Kind.SEQUENCE_CONSTRUCT;
    }

    private Selection selection(String value) {
        var edits = new ArrayList<Builtin>();
        for (;;) {
            var producer = definitions.get(value);
            if (!(producer instanceof Builtin builtin)) break;
            switch (builtin.kind()) {
                case IDENTITY -> value = builtin.inputs().getFirst();
                case OPTIONAL_GET_ELEMENT -> {
                    var wrap = definitions.get(builtin.inputs().getFirst());
                    if (!(wrap instanceof Builtin present) || present.kind() != Kind.OPTIONAL || present.inputs().isEmpty())
                        return new Selection(value, edits);
                    value = present.inputs().getFirst();
                }
                case SEQUENCE_INSERT, SEQUENCE_ERASE -> {
                    edits.add(builtin);
                    value = builtin.inputs().getFirst();
                }
                default -> { return new Selection(value, edits); }
            }
        }
        return new Selection(value, edits);
    }

    private record Projection(Port shadow, Function<Port, Block> member) {}
    private record Arm(Block shadow, Function<Port, Block> member) {}

    private Projection project(Selection selection, List<Step> expressions, boolean structuralOnly) {
        var members = new ArrayList<Member>();
        Function<Port, Block> original = null;
        Port shadow;
        var source = definitions.get(selection.base());
        if (source instanceof Builtin builtin && builtin.kind() == Kind.SEQUENCE_CONSTRUCT) {
            var ids = new ArrayList<Port>(builtin.inputs().size());
            for (var member : builtin.inputs()) ids.add(tag(members, member));
            shadow = append(prelude, StructuredOps.sequence(fresh.get(), ids));
        } else if (source instanceof Builtin empty && empty.kind() == Kind.SEQUENCE_EMPTY) {
            shadow = append(prelude, StructuredOps.sequenceEmpty(fresh.get(), INDEX));
            var base = empty.outputs().getFirst();
            // This arm cannot supply an origin, but the typed dispatch still needs a result.
            if (structuralOnly) original = index -> originalMember(base, index);
        } else if (source instanceof Builtin split && split.kind() == Kind.SPLIT_TO_SEQUENCE) {
            var length = splitLength(split);
            if (length == null) return null;
            var base = split.outputs().getFirst();
            original = index -> originalMember(base, index);
            shadow = ordinalSequence(length);
        } else if (source instanceof If branch) {
            var condition = fixed(branch.condition());
            if (condition == null) return null;
            int column = branch.outputs().indexOf(types.get(selection.base()));
            var yes = arm(branch.whenTrue(), column, expressions);
            var no = arm(branch.whenFalse(), column, expressions);
            if (yes == null || no == null) return null;
            shadow = append(prelude, StructuredOps.conditional(condition, yes.shadow(), no.shadow(), List.of(fresh.get())));
            original = index -> conditional(types.get(branch.condition()), yes.member().apply(index), no.member().apply(index));
        } else if (source instanceof SequenceMap mapped) {
            Port length;
            if (structuralOnly) {
                length = mapLength(mapped);
            } else {
                // Do not publish a partial length plan if one of the columns requires value replay.
                var attempt = new EditedSequenceObjective(this);
                length = attempt.mapLength(mapped);
                if (length != null) {
                    prelude.addAll(attempt.prelude);
                    actual.putAll(attempt.actual);
                } else {
                    var value = fixed(selection.base());
                    if (value != null) length = sequenceLength(value);
                }
            }
            if (length == null) return null;
            var base = types.get(selection.base());
            original = index -> mappedMember(base, mapped, index);
            shadow = ordinalSequence(length);
        } else {
            var point = actual.get(selection.base());
            if (point == null || !(point.type() instanceof ValueType.Sequence)) return null;
            var base = types.get(selection.base());
            original = index -> originalMember(base, index);
            shadow = ordinalSequence(sequenceLength(point));
        }
        for (var edit : selection.edits().reversed()) {
            boolean insert = edit.kind() == Kind.SEQUENCE_INSERT;
            int position = insert ? 2 : 1;
            var index = edit.inputs().size() == position ? null : fixed(edit.inputs().get(position));
            if (edit.inputs().size() > position && index == null) return null;
            shadow = append(prelude, insert
                    ? StructuredOps.sequenceInsert(fresh.get(), shadow, tag(members, edit.inputs().get(1)), Optional.ofNullable(index))
                    : StructuredOps.sequenceErase(fresh.get(), shadow, Optional.ofNullable(index)));
        }
        if (original == null && members.isEmpty()) return null;
        var baseMember = original;
        return new Projection(shadow, index -> {
            if (baseMember == null) return choose(index, members, 0, members.size(), expressions);
            var selected = baseMember.apply(index);
            // A conditional base can itself return a negative tag. All of its tags
            // were reserved before this projection's inserts.
            return members.isEmpty() ? selected : branch(index, members.getFirst().tag() + 1, selected,
                    choose(index, members, 0, members.size(), expressions));
        });
    }

    private Arm arm(Block branch, int column, List<Step> expressions) {
        var scoped = rename(branch);
        var local = scope(scoped);
        var lexical = new ArrayList<>(expressions);
        lexical.addAll(scoped.steps());
        var projection = local.project(local.selection(scoped.outputs().get(column).name()), lexical, true);
        if (projection == null) return null;
        // Only tags and checked structural operations run here, not the tensor producers.
        var shadow = new Block(List.of(), local.prelude, List.of(projection.shadow()));
        return new Arm(shadow, index -> {
            var selected = projection.member().apply(index);
            var steps = new ArrayList<>(lexical);
            steps.addAll(selected.steps());
            return local.body(selected.outputs().getFirst(), steps);
        });
    }

    private Block rename(Block branch) {
        return new StructuredRandom.Renaming(fresh).block(branch, Map.of());
    }

    private EditedSequenceObjective scope(Block renamed) {
        var local = new EditedSequenceObjective(this);
        renamed.steps().forEach(local::define);
        return local;
    }

    private Port mapLength(SequenceMap map) {
        if (StructuredOps.hasRandomUpdates(map.body())) return null;
        var counts = new ArrayList<Port>();
        // Even a column not read by the projected row determines row agreement.
        for (var name : map.inputs()) {
            if (!(types.get(name).type() instanceof ValueType.Sequence)) continue;
            var length = structuralLength(selection(name));
            if (length == null) return null;
            counts.add(length);
        }
        if (counts.size() == 1) return counts.getFirst();
        return append(prelude, StructuredOps.kernel(counts, List.of(fresh.get()), args -> {
            var count = args.getFirst();
            var mismatch = count.notEqualTo(args.get(1));
            for (int i = 2; i < args.size(); i++) mismatch = mismatch.logicalOr(count.notEqualTo(args.get(i)));
            return List.of(count.add(PackedSequenceOps.checkedZero(mismatch)));
        }));
    }

    private Port structuralLength(Selection selection) {
        if (!selection.edits().isEmpty()) {
            var projection = project(selection, List.of(), true);
            return projection == null ? null : sequenceLength(projection.shadow());
        }
        return switch (definitions.get(selection.base())) {
            case Builtin builtin when builtin.kind() == Kind.SEQUENCE_CONSTRUCT || builtin.kind() == Kind.SEQUENCE_EMPTY ->
                    append(prelude, StructuredOps.kernel(List.of(), List.of(fresh.get()),
                            ignored -> List.of(Tensor.scalar(ScalarValue.int64(builtin.inputs().size())))));
            case Builtin split when split.kind() == Kind.SPLIT_TO_SEQUENCE -> splitLength(split);
            case SequenceMap map -> mapLength(map);
            case If branch -> {
                var condition = fixed(branch.condition());
                if (condition == null) yield null;
                int column = branch.outputs().indexOf(types.get(selection.base()));
                var yes = lengthArm(branch.whenTrue(), column);
                var no = lengthArm(branch.whenFalse(), column);
                yield yes == null || no == null ? null : append(prelude,
                        StructuredOps.conditional(condition, yes, no, List.of(fresh.get())));
            }
            case null, default -> {
                var point = actual.get(selection.base());
                yield point != null && point.type() instanceof ValueType.Sequence ? sequenceLength(point) : null;
            }
        };
    }

    private Block lengthArm(Block branch, int column) {
        var renamed = rename(branch);
        var local = scope(renamed);
        var length = local.structuralLength(local.selection(renamed.outputs().get(column).name()));
        return length == null ? null : new Block(List.of(), local.prelude, List.of(length));
    }

    private Port splitLength(Builtin split) {
        var data = fixed(split.inputs().getFirst());
        if (data == null) return null;
        var sizes = split.inputs().size() == 1 ? null : fixed(split.inputs().get(1));
        if (split.inputs().size() > 1 && sizes == null) return null;
        return append(prelude, StructuredOps.kernel(sizes == null ? List.of(data) : List.of(data, sizes),
                List.of(fresh.get()), args -> List.of(SplitSequenceAdjoints.memberCount(args.getFirst(),
                        args.size() == 1 ? Optional.empty() : Optional.of(args.getLast()), split.axis()))));
    }

    private Port sequenceLength(Port value) {
        return append(prelude, StructuredOps.sequenceLength(fresh.get(), value));
    }

    private Port ordinalSequence(Port length) {
        var ids = append(prelude, StructuredOps.kernel(List.of(length), List.of(fresh.get()),
                args -> List.of(RuntimeShapeOps.iota(args.getFirst()))));
        return append(prelude, StructuredOps.split(fresh.get(), ids, Optional.empty(), 0, false));
    }

    private Port tag(List<Member> branches, String name) {
        long id = --root.nextTag;
        branches.add(new Member(id, types.get(name)));
        return append(prelude, StructuredOps.kernel(List.of(), List.of(fresh.get()),
                ignored -> List.of(Tensor.scalar(ScalarValue.int64(id)))));
    }

    private Block originalMember(Port base, Port index) {
        var at = StructuredOps.sequenceAt(fresh.get(), base, index);
        return new Block(List.of(), List.of(at), at.outputs());
    }

    private Block mappedMember(Port base, SequenceMap map, Port index) {
        var row = map.body();
        var steps = new ArrayList<Step>();
        var operands = new HashMap<String, String>();
        for (int i = 0; i < row.inputs().size(); i++) {
            var operand = types.get(map.inputs().get(i));
            if (operand.type() instanceof ValueType.Sequence)
                operand = append(steps, StructuredOps.sequenceAt(fresh.get(), operand, index));
            operands.put(row.inputs().get(i).name(), operand.name());
        }
        int column = map.outputs().indexOf(base);
        var projected = new Block(List.of(), row.steps(), List.of(row.outputs().get(column)));
        var bound = new StructuredRandom.Renaming(fresh).block(projected, operands);
        steps.addAll(bound.steps());
        return new Block(List.of(), steps, bound.outputs());
    }

    private Block choose(Port origin, List<Member> members, int start, int end, List<Step> expressions) {
        if (end - start == 1) return body(members.get(start).value(), expressions);
        int split = (start + end) >>> 1;
        return branch(origin, members.get(split - 1).tag(), choose(origin, members, start, split, expressions),
                choose(origin, members, split, end, expressions));
    }

    private Block branch(Port origin, long boundary, Block yes, Block no) {
        var matches = StructuredOps.kernel(List.of(origin), List.of(fresh.get()),
                args -> List.of(args.getFirst().greaterOrEqual(Tensor.scalar(ScalarValue.int64(boundary)))));
        var choice = StructuredOps.conditional(matches.outputs().getFirst(), yes, no, List.of(fresh.get()));
        return new Block(List.of(), List.of(matches, choice), choice.outputs());
    }

    private Block conditional(Port condition, Block yes, Block no) {
        var choice = StructuredOps.conditional(condition, yes, no, List.of(fresh.get()));
        return new Block(List.of(), List.of(choice), choice.outputs());
    }

    private Block body(Port member, List<Step> expressions) {
        return PackedReplaySlice.close(new Block(List.of(), expressions, List.of(member)),
                name -> types.containsKey(name) ? types.get(name).type() : null);
    }

    private Port fixed(String name) {
        if (actual.containsKey(name)) return actual.get(name);
        var pending = new ArrayDeque<Visit>();
        pending.push(new Visit(name, null));
        while (!pending.isEmpty()) {
            var visit = pending.pop();
            if (actual.containsKey(visit.name())) continue;
            if (visit.ready() == null) {
                var producer = definitions.get(visit.name());
                var operation = operation(producer);
                List<String> deps = switch (operation) {
                    case Kernel kernel when producer == operation -> kernel.inputs();
                    case ValueConstant _ when producer == operation -> List.of();
                    case Kernel _, If _, Loop _, Scan _, SequenceMap _, ValueConstant _ -> references(producer);
                    case Builtin builtin when builtin.kind() == Kind.IDENTITY || builtin.kind() == Kind.SEQUENCE_LENGTH
                            || builtin.kind() == Kind.SEQUENCE_AT || builtin.kind() == Kind.OPTIONAL_HAS_ELEMENT ->
                            producer == operation ? builtin.inputs() : null;
                    case ValueOperation value when value.kind() != ValueKind.VALUE_GRID_SAMPLE ->
                            producer == operation ? value.inputs() : null;
                    case null, default -> null;
                };
                if (deps == null) return null;
                pending.push(new Visit(visit.name(), producer));
                for (var dep : deps.reversed()) if (!actual.containsKey(dep)) pending.push(new Visit(dep, null));
            } else {
                var step = visit.ready();
                var outputs = step.outputs().stream().map(_ -> fresh.get()).toList();
                var bound = switch (operation(step)) {
                    case Kernel _, If _, Loop _, Scan _, SequenceMap _ ->
                            StructuredValueReplay.rebindRegion(step, types::get, actual::get, outputs, fresh);
                    case ValueConstant ignored -> StructuredValueReplay.rebindExact(step, types::get, actual::get, outputs, fresh);
                    case Builtin builtin -> StructuredValueReplay.rebind(builtin, builtin.inputs().stream().map(actual::get).toList(), outputs);
                    case ValueOperation value -> StructuredValueReplay.rebind(value, types::get,
                            value.inputs().stream().map(actual::get).toList(), outputs);
                    default -> throw new AssertionError(step);
                };
                if (bound.isEmpty()) return null;
                var rebound = bound.orElseThrow();
                prelude.add(rebound);
                for (int i = 0; i < outputs.size(); i++) actual.put(step.outputs().get(i).name(), rebound.outputs().get(i));
            }
        }
        return actual.get(name);
    }

    private static Step operation(Step original) {
        return original instanceof Annotated annotated ? annotated.operation() : original;
    }

    private static List<String> references(Step step) {
        var names = new LinkedHashSet<String>();
        references(step, names::add);
        return List.copyOf(names);
    }

    private static void references(Step step, Consumer<String> add) {
        switch (step) {
            case Annotated tagged -> {
                references(tagged.operation(), add);
                for (var name : tagged.ports())
                    if (tagged.outputs().stream().noneMatch(port -> port.name().equals(name))) add.accept(name);
            }
            case Kernel kernel -> kernel.inputs().forEach(add);
            case Builtin builtin -> builtin.inputs().forEach(add);
            case ValueOperation value -> value.inputs().forEach(add);
            case If branch -> {
                add.accept(branch.condition());
                captures(branch.whenTrue(), add);
                captures(branch.whenFalse(), add);
            }
            case Loop loop -> {
                loop.tripCount().ifPresent(add);
                loop.condition().ifPresent(add);
                loop.initial().forEach(add);
                captures(loop.body(), add);
            }
            case Scan scan -> {
                scan.lengths().ifPresent(add);
                scan.inputs().forEach(add);
                captures(scan.body(), add);
            }
            case SequenceMap map -> {
                map.inputs().forEach(add);
                captures(map.body(), add);
            }
            case ValueConstant ignored -> { }
            case StructuredGraph.StoredInput ignored -> { }
        }
    }

    private static void captures(Block block, Consumer<String> add) {
        var locals = new HashSet<String>();
        block.inputs().forEach(port -> locals.add(port.name()));
        Consumer<String> external = name -> {
            if (!locals.contains(name)) add.accept(name);
        };
        for (var step : block.steps()) {
            references(step, external);
            step.outputs().forEach(port -> locals.add(port.name()));
        }
        block.outputs().forEach(port -> external.accept(port.name()));
    }

    private static Port append(List<Step> steps, Step step) {
        steps.add(step);
        return step.outputs().getFirst();
    }
}
