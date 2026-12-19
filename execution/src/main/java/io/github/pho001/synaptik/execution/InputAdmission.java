package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.specialization.GraphSpecializer;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.function.Function;

import static io.github.pho001.synaptik.execution.Execution.InputIssue;
import static io.github.pho001.synaptik.execution.Execution.InputMismatch;
import static io.github.pho001.synaptik.execution.Execution.Phase;

/** Admission of public tensor descriptors; never reads concrete tensor values or opens a device. */
final class InputAdmission {
    private static final TensorDescriptor NO_SHAPE = new TensorDescriptor(DataType.BOOL, Shape.scalar());

    private InputAdmission() {}

    static ShapeBindings program(ModelProgram program, Phase phase, List<TensorDescriptor> actual,
                                 Map<String, TensorDescriptor> overrides, ShapeBindings fixed) {
        Objects.requireNonNull(actual, "actual");
        Objects.requireNonNull(overrides, "namedOverrides");
        if (phase != Phase.INFERENCE && !overrides.isEmpty()) {
            throw mismatch(phase, InputIssue.OVERRIDE, "Named overrides are only accepted for inference");
        }
        return switch (phase) {
            case TRAINING -> {
                var training = program.training().orElseThrow(() ->
                        mismatch(phase, InputIssue.MISSING_PHASE, "Model has no captured training program"));
                var expected = StatefulSpecializations.descriptors(training.graph());
                if (training.accumulationClear().isPresent()) expected = expected.subList(0, expected.size() - 1);
                yield graph(phase, training.graph(), expected, actual, fixed);
            }
            case EVALUATION -> {
                var evaluation = program.evaluation().orElseThrow(() ->
                        mismatch(phase, InputIssue.MISSING_PHASE, "Model has no stored evaluation graph and named metrics"));
                yield graph(phase, evaluation.graph(), StatefulSpecializations.descriptors(evaluation.graph()), actual, fixed);
            }
            case INFERENCE -> inference(program, actual, overrides, fixed);
        };
    }

    private static ShapeBindings inference(ModelProgram program, List<TensorDescriptor> actual,
                                           Map<String, TensorDescriptor> overrides, ShapeBindings fixed) {
        var structured = program.structuredInference().orElse(null);
        if (structured == null) {
            if (!overrides.isEmpty()) {
                var definitions = program.overrideInputTypes();
                for (var entry : overrides.entrySet()) requireOverride(entry.getKey(), definitions.get(entry.getKey()), entry.getValue());
            }
            var inference = program.inference();
            return graph(Phase.INFERENCE, inference, StatefulSpecializations.descriptors(inference), actual, fixed);
        }
        var defaults = structuredDefaults(program, structured);
        for (var entry : overrides.entrySet()) requireOverride(entry.getKey(), defaults.types().get(entry.getKey()), entry.getValue());
        var expected = new ArrayList<TensorDescriptor>(structured.root().inputs().size());
        for (int i = 0; i < structured.root().inputs().size(); i++) {
            if (!(structured.root().inputs().get(i).type() instanceof ValueType.Tensor tensor)) {
                throw new InputMismatch(Phase.INFERENCE, InputIssue.COMPOSITE, i,
                        "Public input " + (i + 1) + " is composite; use Java runValues for composite inputs or results", null);
            }
            expected.add(tensor.descriptor());
        }
        for (var port : structured.root().outputs()) {
            if (!(port.type() instanceof ValueType.Tensor)) {
                throw mismatch(Phase.INFERENCE, InputIssue.COMPOSITE, "Public output " + port.name()
                        + " is composite; use Java runValues for composite inputs or results");
            }
        }
        boolean symbolic = check(Phase.INFERENCE, expected, actual, Function.identity(), fixed);
        if (!defaults.equations().isEmpty()) {
            var withDefaults = new ArrayList<TensorDescriptor>(actual.size() + defaults.equations().size());
            withDefaults.addAll(actual);
            return bindStructured(defaults, expected, withDefaults, fixed);
        }
        return symbolic ? bind(Phase.INFERENCE, expected, actual, fixed) : fixed;
    }

    static void structuredValues(StructuredGraph structured, StructuredDefaults defaults, List<? extends Value> arguments,
                                 Map<String, ? extends Value> overrides, ShapeBindings fixed) {
        var declarations = structured.root().inputs();
        if (arguments.size() != declarations.size()) {
            throw mismatch(Phase.INFERENCE, InputIssue.ARITY,
                    "Input count mismatch: expected " + declarations.size() + ", got " + arguments.size());
        }
        for (var entry : overrides.entrySet()) {
            requireOverrideType(entry.getKey(), defaults.types().get(entry.getKey()), entry.getValue().type());
        }

        var expected = new ArrayList<TensorDescriptor>(arguments.size());
        var actual = new ArrayList<TensorDescriptor>(arguments.size());
        for (int i = 0; i < arguments.size(); i++) {
            var declaration = declarations.get(i).type();
            Value argument = arguments.get(i);
            while (declaration instanceof ValueType.OptionalValue optional && argument != null) {
                declaration = optional.element();
                if (argument instanceof OptionalValue wrapped) argument = wrapped.value().orElse(null);
            }
            var value = argument == null ? null : argument.type();
            if (declaration instanceof ValueType.Tensor tensor && value instanceof ValueType.Tensor concrete) {
                expected.add(tensor.descriptor());
                actual.add(concrete.descriptor());
            } else {
                // Containers keep the interpreter's own per-element contract. Top-level shaped
                // values participate in root dimension equations, including text and sparse values.
                var expectedShape = valueShape(declaration);
                var actualShape = valueShape(value);
                if (expectedShape != null && actualShape != null) {
                    expected.add(new TensorDescriptor(DataType.BOOL, expectedShape));
                    actual.add(new TensorDescriptor(DataType.BOOL, actualShape));
                } else {
                    expected.add(NO_SHAPE);
                    actual.add(NO_SHAPE);
                }
            }
        }
        boolean symbolic = check(Phase.INFERENCE, expected, actual, Function.identity(), fixed);
        if (!defaults.equations().isEmpty()) bindStructured(defaults, expected, actual, fixed);
        else if (symbolic) bind(Phase.INFERENCE, expected, actual, fixed);
    }

    record StructuredDefaults(Map<String, ValueType> types, List<ShapeEquation> equations) {}

    private record ShapeEquation(TensorDescriptor declared, TensorDescriptor stored) {}

    static StructuredDefaults structuredDefaults(ModelProgram program, StructuredGraph graph) {
        var types = program.overrideInputTypes();
        if (types.isEmpty()) return new StructuredDefaults(types, List.of());
        var equations = new ArrayList<ShapeEquation>(types.size());
        for (var step : graph.root().steps()) {
            for (var port : step.outputs()) {
                var declared = valueShape(port.type());
                var stored = valueShape(types.get(port.name()));
                if (declared != null && stored != null) {
                    // A replacement must have exactly the default's type and shape. Either
                    // way, that concrete shape constrains symbols on the required root ports.
                    equations.add(new ShapeEquation(new TensorDescriptor(DataType.BOOL, declared),
                            new TensorDescriptor(DataType.BOOL, stored)));
                }
            }
        }
        return new StructuredDefaults(types, List.copyOf(equations));
    }

    private static ShapeBindings bindStructured(StructuredDefaults defaults, ArrayList<TensorDescriptor> expected,
                                                ArrayList<TensorDescriptor> actual, ShapeBindings fixed) {
        int required = expected.size();
        for (var equation : defaults.equations()) {
            expected.add(equation.declared());
            actual.add(equation.stored());
        }
        return bind(Phase.INFERENCE, expected, actual, fixed, required);
    }

    private static Shape valueShape(ValueType value) {
        return switch (value) {
            case ValueType.Tensor tensor -> tensor.descriptor().shape();
            case ValueType.SparseTensor sparse -> sparse.shape();
            case ValueType.Text text -> text.shape();
            case ValueType.Complex complex -> complex.shape();
            case null, default -> null;
        };
    }

    static void requireOverride(String name, ValueType expected, TensorDescriptor actual) {
        requireOverrideType(name, expected, new ValueType.Tensor(actual));
    }

    private static void requireOverrideType(String name, ValueType expected, ValueType actual) {
        if (expected == null) throw unknownOverride(name);
        if (!expected.equals(actual)) {
            throw mismatch(Phase.INFERENCE, InputIssue.OVERRIDE, "Inference override descriptor mismatch: " + name
                    + " | Expected " + expected + " | Data " + actual);
        }
    }

    static InputMismatch unknownOverride(String name) {
        return mismatch(Phase.INFERENCE, InputIssue.OVERRIDE, "Inference input is not overridable: " + name);
    }

    static ShapeBindings graph(Phase phase, StatefulGraph graph, List<TensorDescriptor> expected,
                               List<TensorDescriptor> actual, ShapeBindings fixed) {
        boolean deferred = StatefulSpecializations.requiresRuntime(graph);
        return graph(phase, graph, expected, actual, fixed, deferred,
                deferred ? StatefulSpecializations.directShapeOperands(graph) : List.of());
    }

    static ShapeBindings graph(Phase phase, StatefulGraph graph, List<TensorDescriptor> expected,
                               List<TensorDescriptor> actual, ShapeBindings fixed, boolean deferred, List<ShapeOperand> directOperands) {
        boolean symbolic = check(phase, expected, actual, Function.identity(), fixed);
        checkShapeOperands(phase, actual, Function.identity(), directOperands);
        var bindings = symbolic ? bind(phase, expected, actual, fixed) : fixed;
        if (!deferred) verifySpecialization(phase, graph, bindings);
        return bindings;
    }

    record ShapeOperand(int index, int maximumLength) {}

    static <T> void checkShapeOperands(Phase phase, List<T> actual, Function<T, TensorDescriptor> descriptor,
                                      List<ShapeOperand> directOperands) {
        for (var operand : directOperands) {
            int index = operand.index();
            // Callers supply only public inputs, without the generated accumulation control.
            if (index >= actual.size()) break;
            try {
                GraphSpecializer.shapeOperandLength(descriptor.apply(actual.get(index)), operand.maximumLength());
            } catch (IllegalArgumentException failure) {
                throw new InputMismatch(phase, InputIssue.DESCRIPTOR, index,
                        "Input " + (index + 1) + " descriptor mismatch | " + failure.getMessage(), failure);
            }
        }
    }

    static void verifySpecialization(Phase phase, StatefulGraph graph, ShapeBindings bindings) {
        try {
            new StatefulGraph(GraphSpecializer.specialize(graph.graph(), bindings),
                    graph.schema(), graph.bindings(), graph.forwardOutputCount());
        } catch (IllegalArgumentException | ArithmeticException failure) {
            throw new InputMismatch(phase, InputIssue.SPECIALIZATION, -1, failure.getMessage(), failure);
        }
    }

    /** Local ABI checks also serve static sessions, without allocating a descriptor list on valid calls. */
    static <T> boolean check(Phase phase, List<TensorDescriptor> expected, List<T> actual,
                             Function<T, TensorDescriptor> descriptor) {
        return check(phase, expected, actual, descriptor, null);
    }

    static <T> boolean check(Phase phase, List<TensorDescriptor> expected, List<T> actual,
                                     Function<T, TensorDescriptor> descriptor, ShapeBindings fixed) {
        if (actual.size() != expected.size()) {
            throw mismatch(phase, InputIssue.ARITY, "Input count mismatch: expected " + expected.size() + ", got " + actual.size());
        }
        boolean infer = false;
        for (int i = 0; i < expected.size(); i++) {
            var wanted = expected.get(i);
            var supplied = descriptor.apply(actual.get(i));
            boolean concrete = wanted.shape().isFullyStatic();
            if (!wanted.hasSameElementType(supplied) || !supplied.shape().isFullyStatic()
                    || (concrete ? !wanted.shape().equals(supplied.shape())
                            : knownAxesDiffer(wanted.shape(), supplied.shape(), fixed))) {
                throw new InputMismatch(phase, InputIssue.DESCRIPTOR, i, "Input " + (i + 1)
                        + " descriptor mismatch | Expected " + wanted + " | Data " + supplied, null);
            }
            infer |= !concrete;
        }
        return infer;
    }

    private static boolean knownAxesDiffer(Shape expected, Shape actual, ShapeBindings fixed) {
        if (!expected.isRanked()) return false;
        if (expected.rank() != actual.rank()) return true;
        for (int axis = 0; axis < expected.rank(); axis++) {
            var declared = expected.dimension(axis);
            if (declared instanceof StaticDimension) {
                if (!declared.equals(actual.dimension(axis))) return true;
            } else if (fixed != null) {
                try {
                    var extent = fixed.knownExtent(declared);
                    if (extent.isPresent() && extent.getAsLong() != ((StaticDimension) actual.dimension(axis)).size()) return true;
                } catch (IllegalArgumentException | ArithmeticException inconsistent) {
                    // The joint solver reports invalid equations as DIMENSIONS rather than descriptor mismatches.
                }
            }
        }
        return false;
    }

    static ShapeBindings bind(Phase phase, List<TensorDescriptor> expected, List<TensorDescriptor> actual,
                               ShapeBindings fixed) {
        return bind(phase, expected, actual, fixed, expected.size());
    }

    private static ShapeBindings bind(Phase phase, List<TensorDescriptor> expected, List<TensorDescriptor> actual,
                                      ShapeBindings fixed, int positionalCount) {
        try {
            return ShapeBindings.infer(expected, actual, fixed);
        } catch (IllegalArgumentException | ArithmeticException failure) {
            int index = conflictingPort(expected, actual, fixed, positionalCount);
            throw new InputMismatch(phase, InputIssue.DIMENSIONS, index, failure.getMessage(), failure);
        }
    }

    private static int conflictingPort(List<TensorDescriptor> expected, List<TensorDescriptor> actual,
                                       ShapeBindings fixed, int positionalCount) {
        if (expected.size() == 1 && positionalCount == 1) return 0;
        for (int i = 0; i < positionalCount; i++) {
            if (expected.get(i).shape().isFullyStatic()) continue;
            try {
                ShapeBindings.infer(List.of(expected.get(i)), List.of(actual.get(i)), fixed);
            } catch (ShapeBindings.UnresolvedInputDimension unresolved) {
                // A missing operand may be supplied by a different port, so it is not a local fault.
            } catch (IllegalArgumentException | ArithmeticException local) {
                return i;
            }
        }
        return -1;
    }

    static ShapeBindings constrain(ShapeBindings saved, ShapeBindings additional) {
        if (additional.dimensions().isEmpty()) return saved;
        var merged = new HashMap<>(saved.dimensions());
        additional.dimensions().forEach((dimension, extent) -> {
            var previous = merged.putIfAbsent(dimension, extent);
            if (previous != null && !previous.equals(extent)) {
                throw new IllegalArgumentException("Conflicting dimension constraint: " + dimension);
            }
        });
        return new ShapeBindings(merged);
    }

    private static InputMismatch mismatch(Phase phase, InputIssue reason, String message) {
        return new InputMismatch(phase, reason, -1, message, null);
    }
}
