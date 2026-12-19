package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.StructuredGraph.Annotated;
import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Builtin;
import io.github.pho001.synaptik.artifact.StructuredGraph.If;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kernel;
import io.github.pho001.synaptik.artifact.StructuredGraph.Loop;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.Scan;
import io.github.pho001.synaptik.artifact.StructuredGraph.SequenceMap;
import io.github.pho001.synaptik.artifact.StructuredGraph.Step;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueKind;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpression;
import io.github.pho001.synaptik.tensor.shape.ExpressionDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.ArrayList;
import java.util.BitSet;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.function.Function;
import java.util.function.Predicate;
import java.util.function.Supplier;

/** Re-infers pure host dependencies for replay at a replacement point. */
public final class StructuredValueReplay {
    private StructuredValueReplay() {}

    /**
     * Rebinds a supported host instruction without its annotations. Operands and output names are in native
     * port order, with no slots for omitted wire ports. Unsupported instructions return empty; validation
     * failures on supported instructions are propagated.
     */
    public static Optional<Step> rebind(Step original, List<Port> operands, List<String> outputs) {
        var operation = original instanceof Annotated annotated ? annotated.operation() : original;
        return switch (operation) {
            case Builtin collection -> switch (collection.kind()) {
                case DEFAULT_INPUT, STATE_VALUE -> Optional.empty();
                default -> {
                    checkArity(collection.inputs().size(), collection.outputs().size(), operands, outputs);
                    yield Optional.of(StructuredOps.rebindCollection(collection, operands, outputs.getFirst()));
                }
            };
            case ValueOperation value -> rebindValue(value, operands, outputs);
            default -> Optional.empty();
        };
    }

    /**
     * Rebinds a host instruction using its original lexical operand types when needed.
     * Fitted map projections keep their fitted result layout and validate the replacement map type.
     */
    public static Optional<Step> rebind(Step original, Function<String, Port> formals, List<Port> operands, List<String> outputs) {
        var operation = original instanceof Annotated annotated ? annotated.operation() : original;
        if (operation instanceof Builtin collection && sequenceDeclaration(collection, formals) instanceof ValueType.Sequence declaration) {
            checkArity(collection.inputs().size(), collection.outputs().size(), operands, outputs);
            var actual = StructuredOps.rebindCollection(collection, operands, outputs.getFirst());
            if (!declaration.accepts(actual.outputs().getFirst().type()))
                throw new IllegalArgumentException(collection.kind() + " declaration differs from the replacement sequence type");
            // The host checks a narrowed subtree even when its leaves aren't read.
            return Optional.of(new Builtin(collection.kind(), actual.inputs(), List.of(new Port(outputs.getFirst(), declaration)),
                    actual.axis(), actual.flag()));
        }
        if (operation instanceof ValueOperation value
                && (value.kind() == ValueKind.ML_DICT_VECTORIZER || value.kind() == ValueKind.ML_CAST_MAP)) {
            checkArity(value.inputs().size(), value.outputs().size(), operands, outputs);
            return Optional.of(StructuredAdjoints.replayMapProjection(formals.apply(value.inputs().getFirst()),
                    operands.getFirst(), value, outputs.getFirst()));
        }
        if (operation instanceof ValueOperation value && value.kind() == ValueKind.SEQUENCE_UNPACK_GRADIENT) {
            checkArity(value.inputs().size(), value.outputs().size(), operands, outputs);
            var sequence = formals.apply(value.inputs().getFirst());
            var cotangent = formals.apply(value.inputs().getLast());
            if (sequence == null || cotangent == null) return Optional.empty();
            return Optional.of(CollectionAdjoints.rebindSequenceUnpack(value, sequence, cotangent,
                    operands.getFirst(), operands.getLast(), outputs.getFirst()));
        }
        return rebind(operation, operands, outputs);
    }

    /**
     * Binds a pure native instruction at replacement captures with identical descriptors.
     * Local binders are renamed before lookup; a missing or differently typed capture
     * means the instruction needs a new specialization, not a shallow name substitution.
     */
    public static Optional<Step> rebindExact(Step original, Function<String, Port> formals,
                                             Function<String, Port> point, List<String> outputs,
                                             Supplier<String> temporary) {
        if (outputs.size() != original.outputs().size() || StructuredOps.hasRandomUpdates(original)) return Optional.empty();
        return renameExact(original, formals, point, outputs, temporary);
    }

    private static Optional<Step> renameExact(Step original, Function<String, Port> formals,
                                             Function<String, Port> point, List<String> outputs,
                                             Supplier<String> temporary) {
        var rebound = new ArrayList<Port>(outputs.size());
        for (int i = 0; i < outputs.size(); i++) rebound.add(new Port(outputs.get(i), original.outputs().get(i).type()));
        var bindings = new HashMap<String, String>();
        var incompatible = new boolean[1];
        var rename = new StructuredRandom.Renaming(temporary, name -> bindings.computeIfAbsent(name, capture -> {
            var formal = formals.apply(capture);
            var actual = point.apply(capture);
            if (formal == null || actual == null || !formal.type().equals(actual.type())) {
                incompatible[0] = true;
                return capture;
            }
            return actual.name();
        }));
        var result = rename.step(original, Map.of(), rebound);
        return incompatible[0] ? Optional.empty() : Optional.of(result);
    }

    /**
     * Binds a pure kernel or region to fixed replacement captures. Supported kernels,
     * conditionals, loops, scans and sequence maps re-infer result types without executing
     * the computation. The resolvers return null for uncaptured values. Returns empty when a
     * requested instruction cannot be rebound without changing its execution contract.
     * An explicit RNG cursor is an ordinary operand; kernels binding a private RNG slot are not replayable here.
     */
    public static Optional<Step> rebindRegion(Step original, Function<String, Port> formals,
                                              Function<String, Port> point, List<String> outputs,
                                              Supplier<String> temporary) {
        if (outputs.size() != original.outputs().size() || !pure(original)) return Optional.empty();
        try {
            return Optional.ofNullable(rebindNative(original, formals, point, outputs, temporary));
        } catch (IllegalArgumentException | IndexOutOfBoundsException | ArithmeticException incompatible) {
            // Planning neither executes a row nor observes which branch is taken.
            return Optional.empty();
        }
    }

    private static boolean pure(Step original) {
        return switch (operation(original)) {
            case Kernel kernel -> DenseRowReplay.readOnly(kernel);
            case If branch -> pure(branch.whenTrue()) && pure(branch.whenFalse());
            case Loop loop -> pure(loop.body());
            case Scan scan -> pure(scan.body());
            case SequenceMap map -> pure(map.body());
            default -> true;
        };
    }

    private static boolean pure(Block block) {
        return block.steps().stream().allMatch(StructuredValueReplay::pure);
    }

    private static Step operation(Step original) {
        return original instanceof Annotated annotated ? annotated.operation() : original;
    }

    private static Step rebindNative(Step original, Function<String, Port> formals, Function<String, Port> point,
                                     List<String> outputs, Supplier<String> temporary) {
        var exact = renameExact(original, formals, point, outputs, temporary);
        if (exact.isPresent()) return exact.orElseThrow();
        var operation = operation(original);
        if (operation instanceof Kernel kernel) {
            var operands = new ArrayList<Port>(kernel.inputs().size());
            for (var name : kernel.inputs()) {
                var formal = formals.apply(name);
                var actual = point.apply(name);
                if (formal == null || actual == null || !formal.type().accepts(actual.type())) return null;
                operands.add(actual);
            }
            return DenseRowReplay.reinfer(kernel, original instanceof Annotated annotated ? annotated : null, operands, outputs);
        }
        return portableHostRegion(operation)
                ? annotateHost(original, rebindHostRegion(operation, formals, point, outputs, temporary), point) : null;
    }

    private static Step annotateHost(Step original, Step rebound, Function<String, Port> point) {
        if (rebound == null || !(original instanceof Annotated annotation)) return rebound;
        var results = new HashMap<String, Port>();
        for (int i = 0; i < original.outputs().size(); i++)
            results.put(original.outputs().get(i).name(), rebound.outputs().get(i));
        var ports = annotation.ports().stream().map(name -> scopedPort(results, point, name)).toList();
        if (ports.stream().anyMatch(Objects::isNull)) return null;
        var descriptions = annotation.descriptions();
        GraphAnnotations.checkPlacement(descriptions.nodes().get(0), descriptions.configurations(),
                index -> index >= ports.size() ? null : ValueTypes.shape(ports.get(index).type()));
        return new Annotated(rebound, descriptions, ports.stream().map(Port::name).toList());
    }

    record Prepared(Block block, List<Port> point, List<Integer> targets, List<Step> steps) {}

    /** Cuts fixed host computations at their native tensor results, not at their wire definitions. */
    static Prepared prepare(Block source, List<Port> point, List<Integer> targets, BitSet active,
                            Predicate<ValueType> numeric, Supplier<String> temporary) {
        var fixed = new HashMap<String, Port>();
        var declared = new HashMap<String, Port>();
        var cuts = new ArrayList<Port>();
        var actuals = new ArrayList<Port>();
        var ordinals = new int[point.size()];
        for (int i = 0; i < point.size(); i++) {
            var formal = source.inputs().get(i);
            var actual = point.get(i);
            declared.put(formal.name(), formal);
            if (!active.get(i)) fixed.put(formal.name(), actual);
            if (numeric.test(formal.type()) || !active.get(i) && CollectionAdjoints.sequenceDepth(formal.type()) > 1) {
                ordinals[i] = cuts.size();
                cuts.add(formal);
                actuals.add(actual);
            }
        }
        var prelude = new ArrayList<Step>();
        var body = new ArrayList<Step>();
        var hostArguments = hostArguments(source, numeric);
        for (var step : source.steps()) {
            var rebound = fixedStep(step, declared, fixed, hostArguments, numeric, temporary);
            for (var output : step.outputs()) declared.put(output.name(), output);
            if (rebound == null) {
                body.add(step);
                continue;
            }
            prelude.add(rebound);
            for (int i = 0; i < rebound.outputs().size(); i++) {
                var original = step.outputs().get(i);
                var actual = rebound.outputs().get(i);
                fixed.put(original.name(), actual);
                if (numeric.test(actual.type()) || CollectionAdjoints.sequenceDepth(actual.type()) > 1) {
                    cuts.add(new Port(original.name(), actual.type()));
                    actuals.add(actual);
                }
            }
        }
        return new Prepared(new Block(cuts, body, source.outputs()), actuals,
                targets.stream().map(index -> ordinals[index]).toList(), prelude);
    }

    private static Set<String> hostArguments(Block source, Predicate<ValueType> numeric) {
        var arguments = new HashSet<String>();
        for (var step : source.steps().reversed()) {
            switch (operation(step)) {
                case ValueOperation value when value.kind() != ValueKind.VALUE_GRID_SAMPLE -> arguments.addAll(value.inputs());
                case Builtin collection when fixedSequenceGeometry(collection) || forwardsSequence(collection) ->
                        arguments.addAll(collection.inputs());
                case If branch when branch.outputs().stream().anyMatch(port -> !numeric.test(port.type())) ->
                        arguments.add(branch.condition());
                case Kernel kernel when kernel.outputs().stream().anyMatch(port -> arguments.contains(port.name())) ->
                        arguments.addAll(kernel.inputs());
                default -> { }
            }
        }
        return arguments;
    }

    private static Step fixedStep(Step step, Map<String, Port> declared, Map<String, Port> fixed,
                                  Set<String> hostArguments, Predicate<ValueType> numeric, Supplier<String> temporary) {
        var operation = operation(step);
        if (operation instanceof Kernel kernel) {
            if (kernel.outputs().stream().noneMatch(port -> hostArguments.contains(port.name()))
                    || kernel.inputs().stream().anyMatch(name -> !fixed.containsKey(name))) return null;
            return rebindRegion(step, declared::get, fixed::get,
                    kernel.outputs().stream().map(_ -> temporary.get()).toList(), temporary).orElse(null);
        }
        // GridSample can have a stricter historical rank contract than its operands.
        // Keep it out of generic preparation; that contract must not disappear.
        List<String> inputs = switch (step) {
            case ValueOperation host when host.kind() != ValueKind.VALUE_GRID_SAMPLE -> host.inputs();
            case Builtin collection when collection.kind() != StructuredGraph.Kind.DEFAULT_INPUT
                    && collection.kind() != StructuredGraph.Kind.STATE_VALUE
                    && (fixedSequenceGeometry(collection) || sequenceDeclaration(collection, declared::get) != null
                        || collection.inputs().stream().anyMatch(name -> !numeric.test(declared.get(name).type()))
                        || collection.outputs().stream().anyMatch(port -> !numeric.test(port.type()))) -> collection.inputs();
            default -> null;
        };
        if (inputs != null) {
            var args = inputs.stream().map(fixed::get).toList();
            if (args.stream().noneMatch(Objects::isNull))
                return rebind(step, declared::get, args, step.outputs().stream().map(_ -> temporary.get()).toList()).orElse(null);
        } else if (operation instanceof StructuredGraph.ValueConstant
                || portableHostRegion(operation)
                   && step.outputs().stream().anyMatch(port -> !numeric.test(port.type()))) {
            return rebindRegion(step, declared::get, fixed::get,
                    step.outputs().stream().map(_ -> temporary.get()).toList(), temporary).orElse(null);
        }
        return null;
    }

    private static boolean forwardsSequence(Builtin collection) {
        return collection.outputs().getFirst().type() instanceof ValueType.Sequence
                && switch (collection.kind()) {
                    case IDENTITY, OPTIONAL_GET_ELEMENT, SEQUENCE_AT, SEQUENCE_ERASE -> true;
                    default -> false;
                };
    }

    private static ValueType sequenceDeclaration(Builtin collection, Function<String, Port> formals) {
        if (!forwardsSequence(collection)) return null;
        var source = formals.apply(collection.inputs().getFirst());
        if (source == null) return null;
        var inferred = switch (collection.kind()) {
            case SEQUENCE_AT -> ((ValueType.Sequence) source.type()).element();
            case OPTIONAL_GET_ELEMENT -> source.type() instanceof ValueType.OptionalValue optional ? optional.element() : source.type();
            default -> source.type();
        };
        var declared = collection.outputs().getFirst().type();
        return declared.equals(inferred) ? null : declared;
    }

    private static boolean fixedSequenceGeometry(Builtin collection) {
        return collection.kind() == StructuredGraph.Kind.SEQUENCE_LENGTH || collection.kind() == StructuredGraph.Kind.SEQUENCE_ERASE;
    }

    private static boolean portableHostRegion(Step step) {
        return step instanceof If || step instanceof Loop || step instanceof Scan || step instanceof SequenceMap;
    }

    private static Step rebindHostRegion(Step original, Function<String, Port> formals, Function<String, Port> point,
                                         List<String> outputs, Supplier<String> temporary) {
        return switch (original) {
            case If branch -> {
                var predicate = point.apply(branch.condition());
                if (predicate == null) yield null;
                var yes = rebindHostBlock(branch.whenTrue(), formals, point, temporary);
                var no = yes == null ? null : rebindHostBlock(branch.whenFalse(), formals, point, temporary);
                yield no == null ? null : preserveIfDeclarations(branch, StructuredOps.conditional(predicate, yes, no, outputs));
            }
            case Loop loop -> rebindLoop(loop, formals, point, outputs, temporary);
            case Scan scan -> {
                var lengths = scan.lengths().map(point);
                if (scan.lengths().isPresent() != lengths.isPresent()) yield null;
                int carried = scan.carried();
                var operands = new ArrayList<Port>(scan.inputs().size());
                List<ValueType> memberTypes = null;
                for (int i = 0; i < scan.inputs().size(); i++) {
                    var name = scan.inputs().get(i);
                    var originalPort = formals.apply(name);
                    var operand = point.apply(name);
                    boolean stream = i >= carried;
                    if (originalPort == null || operand == null) yield null;
                    int axis = stream ? scan.inputAxes().get(i - carried) : 0;
                    if (!sameScanMember(originalPort.type(), operand.type(), scan.batched(), stream, axis)) {
                        var formal = scan.body().inputs().get(i).type();
                        var member = scanMember(operand.type(), scan.batched(), stream, axis);
                        if (member == null || !formal.accepts(member)
                                || !ValueTypes.withShape(originalPort.type(), ValueTypes.shape(operand.type())).equals(operand.type()))
                            yield null;
                        if (ValueTypes.shape(formal).isRanked()) {
                            // Keep the symbolic member contract; other formals may share its dimensions.
                            if (!stream && !scan.body().outputs().get(i).type().accepts(member)) yield null;
                        } else {
                            // Specialize a generic carry only when its feedback has no independent shape.
                            if (!stream && ValueTypes.shape(scan.body().outputs().get(i).type()).isRanked()) yield null;
                            if (memberTypes == null) {
                                memberTypes = new ArrayList<>(scan.body().inputs().size());
                                for (var input : scan.body().inputs()) memberTypes.add(input.type());
                            }
                            memberTypes.set(i, member);
                        }
                    }
                    operands.add(operand);
                }
                if (lengths.isPresent()) {
                    var formal = formals.apply(scan.lengths().orElseThrow());
                    if (formal == null || !sameScanMember(formal.type(), lengths.orElseThrow().type(), true, false, 0)) yield null;
                }
                var body = rebindHostBlock(scan.body(), memberTypes, formals, point, temporary);
                if (body == null) yield null;
                for (int i = 0; i < carried; i++) {
                    var next = body.outputs().get(i).type();
                    var formal = scan.body().inputs().get(i).type();
                    var entry = memberTypes == null ? formal : memberTypes.get(i);
                    if (entry.equals(formal)) {
                        if (!scan.body().outputs().get(i).type().equals(next)) yield null;
                    } else if (ValueTypes.shape(next).isRanked() ? !entry.equals(next) : !next.accepts(entry)) yield null;
                }
                var rebound = StructuredOps.scan(lengths, scan.batched(), operands, scan.inputAxes(), scan.reverseInputs(),
                        scan.outputAxes(), scan.reverseOutputs(), body, outputs, scan.outputs());
                yield preserveScanDeclarations(scan, rebound, formals);
            }
            case SequenceMap map -> {
                var operands = map.inputs().stream().map(point).toList();
                if (operands.stream().anyMatch(Objects::isNull)) yield null;
                var memberTypes = new ArrayList<ValueType>(operands.size());
                for (int i = 0; i < operands.size(); i++) {
                    var originalPort = formals.apply(map.inputs().get(i));
                    var operand = operands.get(i);
                    if (originalPort == null || !originalPort.type().accepts(operand.type())) yield null;
                    var formal = map.body().inputs().get(i).type();
                    var replacement = mapMember(operand.type());
                    // Specialize an inferred or entirely generic member type, not a separately declared constraint.
                    memberTypes.add(formal.equals(mapMember(originalPort.type()))
                            || formal.equals(ValueTypes.unranked(formal)) && formal.accepts(replacement) ? replacement : formal);
                }
                var body = rebindHostBlock(map.body(), memberTypes, formals, point, temporary);
                if (body == null) yield null;
                var rebound = StructuredOps.sequenceMap(operands, body, outputs);
                ArrayList<Port> publications = null;
                for (int i = 0; i < outputs.size(); i++) {
                    var declaration = (ValueType.Sequence) map.outputs().get(i).type();
                    var actual = rebound.outputs().get(i);
                    if (declaration.element().equals(map.body().outputs().get(i).type())
                            || declaration.equals(actual.type())) continue;
                    if (!declaration.accepts(actual.type())) yield null;
                    if (publications == null) publications = new ArrayList<>(rebound.outputs());
                    publications.set(i, new Port(actual.name(), declaration));
                }
                yield publications == null ? rebound : new SequenceMap(rebound.inputs(), body, publications);
            }
            default -> throw new AssertionError(original);
        };
    }

    private static If preserveIfDeclarations(If original, If rebound) {
        ArrayList<Port> publications = null;
        for (int i = 0; i < rebound.outputs().size(); i++) {
            var actual = rebound.outputs().get(i);
            var declaration = original.outputs().get(i).type();
            if (inferredIfOutput(declaration, original.whenTrue().outputs().get(i).type(),
                    original.whenFalse().outputs().get(i).type())) continue;
            // Validate each branch before publishing the declared type: a join can hide a
            // conflicting rank or extent by generalizing it.
            if (!ifBoundaryAccepts(declaration, rebound.whenTrue().outputs().get(i).type())
                    || !ifBoundaryAccepts(declaration, rebound.whenFalse().outputs().get(i).type())) return null;
            if (declaration.equals(actual.type())) continue;
            if (publications == null) publications = new ArrayList<>(rebound.outputs());
            publications.set(i, new Port(actual.name(), declaration));
        }
        return publications == null ? rebound : new If(rebound.condition(), rebound.whenTrue(), rebound.whenFalse(), publications);
    }

    private static boolean ifBoundaryAccepts(ValueType declaration, ValueType branch) {
        if (declaration instanceof ValueType.OptionalValue optional && !(branch instanceof ValueType.OptionalValue))
            return optional.element().accepts(branch);
        if (branch instanceof ValueType.OptionalValue optional && !(declaration instanceof ValueType.OptionalValue))
            return declaration.accepts(optional.element());
        return declaration.accepts(branch);
    }

    private static boolean inferredIfOutput(ValueType declaration, ValueType yes, ValueType no) {
        if (yes.equals(no)) return declaration.equals(yes);
        if (!declaration.accepts(yes) || !declaration.accepts(no)) return false;
        return switch (declaration) {
            case ValueType.Sequence sequence -> inferredIfOutput(sequence.element(),
                    ((ValueType.Sequence) yes).element(), ((ValueType.Sequence) no).element());
            case ValueType.OptionalValue optional -> inferredIfOutput(optional.element(),
                    ((ValueType.OptionalValue) yes).element(), ((ValueType.OptionalValue) no).element());
            case ValueType.Associative map -> inferredIfOutput(map.element(),
                    ((ValueType.Associative) yes).element(), ((ValueType.Associative) no).element());
            default -> inferredIfShape(ValueTypes.shape(declaration), ValueTypes.shape(yes), ValueTypes.shape(no));
        };
    }

    private static boolean inferredIfShape(Shape declaration, Shape yes, Shape no) {
        if (!yes.isRanked() || !no.isRanked() || yes.rank() != no.rank()) return !declaration.isRanked();
        if (!declaration.isRanked() || declaration.rank() != yes.rank()) return false;
        for (int i = 0; i < declaration.rank(); i++) {
            var extent = declaration.dimension(i);
            var left = yes.dimension(i);
            var right = no.dimension(i);
            if (left.equals(right)) {
                if (!extent.equals(left)) return false;
            } else if (!(extent instanceof ExpressionDimension expression)
                    || !(expression.expression() instanceof DimensionExpression.Unknown unknown)
                    || unknown.minimum() != 0 || unknown.maximum().isPresent()
                    || declaration.dimensions().lastIndexOf(extent) != i
                    || yes.dimensions().contains(extent) || no.dimensions().contains(extent)) {
                // join creates a distinct, unbounded anonymous extent for each differing
                // axis. An otherwise identical declaration has no distinguishable origin.
                return false;
            }
        }
        return true;
    }

    private static Loop rebindLoop(Loop loop, Function<String, Port> formals, Function<String, Port> point,
                                   List<String> outputs, Supplier<String> temporary) {
        var limit = loop.tripCount().map(point);
        var condition = loop.condition().map(point);
        if (loop.tripCount().isPresent() != limit.isPresent()
                || loop.condition().isPresent() != condition.isPresent()) return null;
        var initial = loop.initial().stream().map(point).toList();
        var original = loop.initial().stream().map(formals).toList();
        if (initial.stream().anyMatch(Objects::isNull)) return null;
        var carryTypes = invariantLoopCarryTypes(loop.body(), original, initial);
        if (carryTypes != null) {
            try {
                var body = rebindHostBlock(loop.body(), carryTypes, formals, point, temporary, true);
                if (body != null) {
                    var rebound = preserveLoopDeclarations(loop, original,
                            StructuredOps.loop(limit, condition, initial, body, outputs, loop.outputs()));
                    if (rebound != null) return rebound;
                }
            } catch (IllegalArgumentException | IndexOutOfBoundsException | ArithmeticException incompatible) {
                // Keep generic replay when specialization encounters a contract it cannot re-infer.
            }
        }
        var body = rebindHostBlock(loop.body(), formals, point, temporary);
        return body == null ? null : preserveLoopDeclarations(loop, original,
                StructuredOps.loop(limit, condition, initial, body, outputs, loop.outputs()));
    }

    private static List<ValueType> invariantLoopCarryTypes(Block body, List<Port> original, List<Port> initial) {
        HashMap<String, Port> aliases = null;
        for (int i = 0; i < initial.size(); i++) {
            var formal = body.inputs().get(i + 2);
            var entry = initial.get(i).type();
            var old = original.get(i);
            if (old != null && !old.type().equals(entry) && !formal.type().equals(entry)
                    && formal.type().equals(ValueTypes.unranked(entry))) {
                if (aliases == null) aliases = new HashMap<>();
                aliases.put(formal.name(), formal);
            }
        }
        if (aliases == null) return null;
        // Only unchanged feedback proves the entry descriptor holds at every visit.
        // A generic formal can otherwise receive values of different ranks or extents.
        for (var step : body.steps()) {
            if (operation(step) instanceof Builtin identity && identity.kind() == StructuredGraph.Kind.IDENTITY) {
                var source = aliases.get(identity.inputs().getFirst());
                var result = identity.outputs().getFirst();
                if (source != null && source.type().equals(result.type())) aliases.put(result.name(), source);
            }
        }
        ArrayList<ValueType> carryTypes = null;
        for (int i = 0; i < initial.size(); i++) {
            var formal = body.inputs().get(i + 2);
            var next = body.outputs().get(i + 1);
            if (aliases.get(next.name()) != formal || !next.type().equals(formal.type())) continue;
            if (carryTypes == null) {
                carryTypes = new ArrayList<>(body.inputs().size());
                for (var input : body.inputs()) carryTypes.add(input.type());
            }
            carryTypes.set(i + 2, initial.get(i).type());
        }
        return carryTypes;
    }

    private static Loop preserveLoopDeclarations(Loop original, List<Port> initial, Loop rebound) {
        ArrayList<Port> publications = null;
        for (int i = 0; i < rebound.outputs().size(); i++) {
            var declaration = original.outputs().get(i).type();
            var actual = rebound.outputs().get(i);
            var type = actual.type();
            if (declaration.equals(type)) continue;
            var emission = original.body().outputs().get(i + 1).type();
            if (i < initial.size()) {
                // A final carry can be published unwrapped even though the body works with an optional.
                if (!(declaration instanceof ValueType.OptionalValue) && type instanceof ValueType.OptionalValue optional) {
                    if (!declaration.accepts(optional.element())) return null;
                } else {
                    if (initial.get(i) == null) continue;
                    var entry = initial.get(i).type();
                    var formal = original.body().inputs().get(i + 2).type();
                    if (formal instanceof ValueType.OptionalValue) {
                        if (!(entry instanceof ValueType.OptionalValue)) entry = new ValueType.OptionalValue(entry);
                        if (!(emission instanceof ValueType.OptionalValue)) emission = new ValueType.OptionalValue(emission);
                    }
                    if (!formal.accepts(entry) || !formal.accepts(emission)) continue;
                    var inferred = ValueTypes.join(entry, emission);
                    if (declaration.equals(inferred)) continue;
                    // A join with differing ranked extents can allocate anonymous dimensions;
                    // a failed equality check alone cannot establish an independent declaration there.
                    if (!inferred.equals(emission) && !inferred.equals(entry)
                            && !inferred.equals(ValueTypes.unranked(inferred))) continue;
                    if (!declaration.accepts(type)) return null;
                }
                type = declaration;
            } else {
                if (declaration.equals(emission) && !ValueTypes.shape(emission).isRanked()) continue;
                var shape = ValueTypes.shape(declaration);
                if (shape.isRanked() && shape.rank() > 0
                        && shape.dimension(0) instanceof ExpressionDimension axis
                        && axis.expression() instanceof DimensionExpression.Unknown visits
                        && visits.minimum() == 0 && visits.maximum().isEmpty()
                        && declaration.equals(ValueTypes.withShape(emission,
                                ValueTypes.insertAxis(ValueTypes.shape(emission), 0, axis)))) {
                    // The stacked type allocates only its leading extent. Keep that exact
                    // extent, and derive the member shape without comparing fresh Unknowns.
                    var item = rebound.body().outputs().get(i + 1).type();
                    type = item.equals(emission) ? declaration
                            : ValueTypes.withShape(item, ValueTypes.insertAxis(ValueTypes.shape(item), 0, axis));
                } else {
                    if (!declaration.accepts(type)) return null;
                    type = declaration;
                }
            }
            if (!type.equals(actual.type())) {
                if (publications == null) publications = new ArrayList<>(rebound.outputs());
                publications.set(i, new Port(actual.name(), type));
            }
        }
        return publications == null ? rebound
                : new Loop(rebound.tripCount(), rebound.condition(), rebound.initial(), rebound.body(), publications);
    }

    private static ValueType scanMember(ValueType operand, boolean batched, boolean stream, int axis) {
        var shape = ValueTypes.shape(operand);
        int removed = (batched ? 1 : 0) + (stream ? 1 : 0);
        if (!shape.isRanked() || shape.rank() < removed) return null;
        if (removed == 0) return operand;
        int time = stream ? shape.normalizeAxis(axis) : -1;
        var extents = new Dimension[shape.rank() - removed];
        for (int i = batched ? 1 : 0, member = 0; i < shape.rank(); i++)
            if (i != time) extents[member++] = shape.dimension(i);
        return ValueTypes.withShape(operand, Shape.ofDimensions(extents));
    }

    private static Scan preserveScanDeclarations(Scan original, Scan rebound, Function<String, Port> formals) {
        var inferred = StructuredOps.scan(original.lengths().map(formals), original.batched(),
                original.inputs().stream().map(formals).toList(), original.inputAxes(), original.reverseInputs(),
                original.outputAxes(), original.reverseOutputs(), original.body(), original.outputs().stream().map(Port::name).toList(),
                original.outputs());
        var publications = new ArrayList<Port>(rebound.outputs().size());
        for (int i = 0; i < rebound.outputs().size(); i++) {
            var actual = rebound.outputs().get(i);
            var declaration = original.outputs().get(i).type();
            if (declaration instanceof ValueType.Sequence sequence) {
                if (!sequence.element().accepts(rebound.body().outputs().get(i).type())) return null;
                actual = new Port(actual.name(), declaration);
            } else if (!declaration.equals(inferred.outputs().get(i).type())) {
                if (!declaration.accepts(actual.type())) return null;
                actual = new Port(actual.name(), declaration);
            }
            publications.add(actual);
        }
        return new Scan(rebound.lengths(), rebound.batched(), rebound.inputs(), rebound.inputAxes(), rebound.reverseInputs(),
                rebound.outputAxes(), rebound.reverseOutputs(), rebound.body(), publications);
    }

    // Time and batch determine the number of visits, not the body's argument ABI.
    private static boolean sameScanMember(ValueType formal, ValueType actual, boolean batched, boolean stream, int axis) {
        if (formal.equals(actual)) return true;
        var old = ValueTypes.shape(formal);
        var replacement = ValueTypes.shape(actual);
        if (!old.isRanked() || !replacement.isRanked() || old.rank() != replacement.rank()
                || !ValueTypes.withShape(formal, replacement).equals(actual)) return false;
        int time = stream ? old.normalizeAxis(axis) : -1;
        for (int i = batched ? 1 : 0; i < old.rank(); i++)
            if (i != time && !old.dimension(i).equals(replacement.dimension(i))) return false;
        return true;
    }

    private static ValueType mapMember(ValueType type) {
        return type instanceof ValueType.Sequence sequence ? sequence.element() : type;
    }

    private static Block rebindHostBlock(Block branch, Function<String, Port> declared, Function<String, Port> point,
                                         Supplier<String> temporary) {
        return rebindHostBlock(branch, null, declared, point, temporary);
    }

    private static Block rebindHostBlock(Block branch, List<ValueType> inputTypes, Function<String, Port> declared,
                                         Function<String, Port> point, Supplier<String> temporary) {
        return rebindHostBlock(branch, inputTypes, declared, point, temporary, false);
    }

    private static Block rebindHostBlock(Block branch, List<ValueType> inputTypes, Function<String, Port> declared,
                                         Function<String, Port> point, Supplier<String> temporary, boolean invariantCarry) {
        var localFormals = new HashMap<String, Port>();
        var localActuals = new HashMap<String, Port>();
        var inputs = new ArrayList<Port>(branch.inputs().size());
        for (int i = 0; i < branch.inputs().size(); i++) {
            var formal = branch.inputs().get(i);
            var actual = new Port(temporary.get(), inputTypes == null ? formal.type() : inputTypes.get(i));
            inputs.add(actual);
            localFormals.put(formal.name(), formal);
            localActuals.put(formal.name(), actual);
        }
        Function<String, Port> formals = name -> scopedPort(localFormals, declared, name);
        Function<String, Port> actuals = name -> scopedPort(localActuals, point, name);
        var steps = new ArrayList<Step>(branch.steps().size());
        for (var declaredStep : branch.steps()) {
            var names = declaredStep.outputs().stream().map(_ -> temporary.get()).toList();
            var operation = operation(declaredStep);
            var rebound = invariantCarry && portableHostRegion(operation)
                    ? renameExact(declaredStep, formals, actuals, names, temporary).orElse(null)
                    : rebindNative(declaredStep, formals, actuals, names, temporary);
            if (rebound == null) {
                var operands = switch (operation) {
                    case Builtin collection -> collection.inputs();
                    case ValueOperation value when value.kind() != ValueKind.VALUE_GRID_SAMPLE -> value.inputs();
                    default -> null;
                };
                if (operands == null) return null;
                var arguments = operands.stream().map(actuals).toList();
                if (arguments.stream().anyMatch(Objects::isNull)) return null;
                rebound = annotateHost(declaredStep, rebind(declaredStep, formals, arguments, names).orElse(null), actuals);
                // Specializing a formal must not retire shape constraints on a host result.
                if (invariantCarry && rebound != null) {
                    for (int i = 0; i < rebound.outputs().size(); i++) {
                        var type = declaredStep.outputs().get(i).type();
                        if (!type.equals(rebound.outputs().get(i).type()) && !type.equals(ValueTypes.unranked(type)))
                            return null;
                    }
                }
            }
            if (rebound == null) return null;
            steps.add(rebound);
            for (int i = 0; i < rebound.outputs().size(); i++) {
                var port = declaredStep.outputs().get(i);
                localFormals.put(port.name(), port);
                localActuals.put(port.name(), rebound.outputs().get(i));
            }
        }
        var outputs = new ArrayList<Port>(branch.outputs().size());
        for (var declaration : branch.outputs()) {
            var actual = actuals.apply(declaration.name());
            if (actual == null) return null;
            var inferred = formals.apply(declaration.name());
            if (inferred != null && !declaration.type().equals(inferred.type())) {
                if (!declaration.type().accepts(actual.type())) return null;
                actual = new Port(actual.name(), declaration.type());
            }
            outputs.add(actual);
        }
        var quantization = branch.quantization().stream()
                .map(binding -> binding.rename(name -> quantizationName(actuals.apply(name), name))).toList();
        return new Block(inputs, steps, outputs, branch.description(), quantization);
    }

    private static String quantizationName(Port port, String original) {
        if (port == null || !(port.type() instanceof ValueType.Tensor || port.type() instanceof ValueType.Sparse))
            throw new IllegalArgumentException("Unbound or nonnumeric quantization reference: " + original);
        return port.name();
    }

    private static Port scopedPort(Map<String, Port> local, Function<String, Port> outer, String name) {
        var port = local.get(name);
        return port == null ? outer.apply(name) : port;
    }

    private static Optional<Step> rebindValue(ValueOperation value, List<Port> operands, List<String> outputs) {
        switch (value.kind()) {
            case ML_CAST_MAP, ML_DICT_VECTORIZER, SEQUENCE_UNPACK_GRADIENT -> {
                return Optional.empty();
            }
            default -> { }
        }
        checkArity(value.inputs().size(), value.outputs().size(), operands, outputs);
        var result = outputs.getFirst();
        return Optional.of(switch (value.kind()) {
            case MAP_PACK, MAP_PROJECTION_INDICES -> {
                var input = operands.getFirst();
                if (!(input.type() instanceof ValueType.Associative map))
                    throw new IllegalArgumentException("Map rebinding requires a map operand");
                yield value.kind() == ValueKind.MAP_PACK ? CollectionAdjoints.packMap(input.name(), map, result)
                        : CollectionAdjoints.projectionIndices(input.name(), map, result, value.integers(), value.text());
            }
            case SEQUENCE_PACK, SEQUENCE_LAYOUT -> {
                var input = operands.getFirst();
                if (!(input.type() instanceof ValueType.Sequence sequence))
                    throw new IllegalArgumentException("Sequence rebinding requires a sequence operand");
                yield value.kind() == ValueKind.SEQUENCE_PACK ? CollectionAdjoints.packSequence(input.name(), sequence, result)
                        : CollectionAdjoints.sequenceLayout(input.name(), sequence, outputs);
            }
            case SEQUENCE_ADDRESSES -> {
                var input = operands.getFirst();
                if (!(input.type() instanceof ValueType.Sequence sequence))
                    throw new IllegalArgumentException("SequenceAddresses rebinding requires a sequence operand");
                yield CollectionAdjoints.sequenceAddresses(input.name(), sequence, operands.getLast(), result);
            }
            case MAP_UNPACK_GRADIENT -> {
                var input = operands.getFirst();
                var gradient = operands.getLast();
                if (!(input.type() instanceof ValueType.Associative map) || !(gradient.type() instanceof ValueType.Tensor dense))
                    throw new IllegalArgumentException("MapUnpackGradient rebinding requires a map and dense cotangent");
                yield CollectionAdjoints.unpackMap(input.name(), map, gradient.name(), dense, result);
            }
            case TEXT_CONCAT, TEXT_SPLIT, TEXT_REGEX_FULL_MATCH, TEXT_EQUAL, TEXT_NORMALIZER ->
                    TextOps.rebind(value, operands, outputs);
            case ML_ZIP_MAP, ML_CATEGORY_MAPPER, ML_LABEL_ENCODER, ML_TEXT_FEATURE_EXTRACTOR,
                    ML_TEXT_ONE_HOT_ENCODER, TEXT_TF_IDF -> ValueFeatureOps.rebind(value, operands, result);
            case VALUE_TRANSPOSE, VALUE_RESHAPE, VALUE_FLATTEN, VALUE_EXPAND, VALUE_SQUEEZE, VALUE_UNSQUEEZE,
                    VALUE_WHERE, VALUE_CONCAT, VALUE_GATHER, VALUE_SHAPE, VALUE_SIZE, VALUE_NONZERO ->
                    ValueLayoutOps.rebind(value, operands, result);
            case VALUE_SLICE, VALUE_GATHER_ELEMENTS, VALUE_GATHER_ND, VALUE_TILE, VALUE_COMPRESS, VALUE_REVERSE_SEQUENCE ->
                    ValueIndexingOps.rebind(value, operands, result);
            case VALUE_SPLIT, VALUE_PAD, VALUE_SCATTER_ELEMENTS, VALUE_SCATTER_ND, VALUE_TRILU, VALUE_ONE_HOT,
                    VALUE_TENSOR_SCATTER -> ValueUpdateOps.rebind(value, operands, outputs);
            case VALUE_UNIQUE -> ValueOrderOps.rebindUnique(value, operands.getFirst(), outputs);
            case VALUE_CENTER_CROP_PAD -> ValueImageOps.rebindCenterCropPad(value, operands.getFirst(), operands.get(1), result);
            case IMAGE_DECODE -> ValueImageOps.rebindDecode(value, operands.getFirst(), result);
            case VALUE_GRID_SAMPLE -> ValueImageOps.rebindGridSample(value, operands.getFirst(), operands.get(1), result);
            case VALUE_RESIZE -> ValueImageOps.rebindResize(value, operands, result);
            case COMPLEX_COL2IM -> ValueImageOps.rebindFoldColumns(value, operands.getFirst(), operands.get(1), operands.get(2), result);
            case VALUE_SPACE_TO_DEPTH, VALUE_DEPTH_TO_SPACE -> ValueImageOps.rebindPacking(value, operands.getFirst(), result);
            case VALUE_CAST, VALUE_CAST_LIKE, VALUE_BITCAST -> ValueCastOps.rebind(value, operands, result);
            case ML_CAST_MAP, ML_DICT_VECTORIZER, SEQUENCE_UNPACK_GRADIENT ->
                    throw new AssertionError("Unsupported replay kind: " + value.kind());
        });
    }

    private static void checkArity(int inputs, int results, List<Port> operands, List<String> outputs) {
        if (inputs != operands.size() || results != outputs.size()) {
            throw new IllegalArgumentException("Replacement host instruction has different port arity");
        }
    }
}
