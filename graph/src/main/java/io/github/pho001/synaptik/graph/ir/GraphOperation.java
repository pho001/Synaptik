package io.github.pho001.synaptik.graph.ir;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.internal.RuntimeRandomResiduals;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.OptionalInt;

/**
 * Pure graph semantics; structured operations own closed, independently scoped regions.
 * Operand and result lists on {@link GraphNode} are positional boundaries, not cross-region IDs.
 * See {@link GraphRegion} for aliased semantic roles and distinct physical publications.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="logicalGraph"}
 *
 */
public sealed interface GraphOperation {
    /**
     * An addressable authored identity. Its result has a new local ID but the same descriptor
     * and symbolic tensor as its sole operand after source binding.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="bindAuthoredGraph"}
     */
    record Alias() implements GraphOperation {}

    /**
     * A bodyless immutable frontend operation retained with its original parameters.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="logicalGraph"}
     *
     * @param operation primitive or bodyless structured description; control flow requires regions
     */
    record Primitive(Operation operation) implements GraphOperation {
        /**
         * Creates a bodyless graph operation.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="logicalGraph"}
         *
         * @param operation non-null frontend description without a nested body
         * @throws IllegalArgumentException if the description owns a control-flow body
         * @throws NullPointerException if operation is null
         */
        public Primitive {
            Objects.requireNonNull(operation, "operation");
            if (operation instanceof StructuredOperation structured) {
                boolean hasBody = switch (structured) {
                    case StructuredOperation.If ignored -> true;
                    case StructuredOperation.While ignored -> true;
                    case StructuredOperation.RuntimeIf ignored -> true;
                    case StructuredOperation.RuntimeLoop ignored -> true;
                    case StructuredOperation.Scan ignored -> true;
                    case StructuredOperation.RngState ignored -> false;
                    case StructuredOperation.Dropout ignored -> false;
                    case StructuredOperation.DropoutWithMode ignored -> false;
                    case StructuredOperation.RandomUniform ignored -> false;
                    case StructuredOperation.RandomNormal ignored -> false;
                    case StructuredOperation.RandomDraw ignored -> false;
                    case StructuredOperation.Rnn ignored -> false;
                    case StructuredOperation.Gru ignored -> false;
                    case StructuredOperation.Lstm ignored -> false;
                };
                if (hasBody) throw new IllegalArgumentException("body-bearing operations require graph regions");
            }
        }
    }

    /**
     * Conditional with operands {@code predicate, formals...} and outputs ordered as
     * semantic results, true residuals, then false residuals. Branch formals and
     * semantic result descriptors must match exactly; residual roles may differ.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="graphControlDescriptors"}
     *
     * @param whenTrue region selected by a scalar BOOL true predicate
     * @param whenFalse region selected by a scalar BOOL false predicate
     */
    record If(GraphRegion whenTrue, GraphRegion whenFalse) implements GraphOperation {
        /**
         * Creates a conditional with descriptor-compatible branches.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="graphControlDescriptors"}
         *
         * @param whenTrue non-null true branch
         * @param whenFalse non-null false branch
         * @throws IllegalArgumentException if branch formals or semantic results differ
         * @throws NullPointerException if either branch is null
         */
        public If {
            Objects.requireNonNull(whenTrue, "whenTrue");
            Objects.requireNonNull(whenFalse, "whenFalse");
            requireDescriptors(whenTrue.graph(), whenTrue.graph().inputs(),
                    whenFalse.graph(), whenFalse.graph().inputs(), "if formal");
            requireDescriptors(whenTrue.graph(), whenTrue.results(),
                    whenFalse.graph(), whenFalse.results(), "if result");
        }
    }

    /**
     * Pre-test loop with carry formals first and invariant formals afterward. Both
     * regions receive the same ordered inputs; the condition returns one scalar BOOL,
     * the body returns only next carries, and neither region exposes residuals.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="graphControlDescriptors"}
     *
     * @param condition predicate region evaluated before each iteration
     * @param body next-carry region
     * @param carryCount positive number of leading formals replaced on each iteration
     */
    record While(GraphRegion condition, GraphRegion body, int carryCount) implements GraphOperation {
        /**
         * Creates a descriptor-compatible pre-test loop.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="graphControlDescriptors"}
         *
         * @param condition non-null scalar BOOL condition region
         * @param body non-null carry-update region
         * @param carryCount number of leading carried formals and outer results
         * @throws IllegalArgumentException if arity, carry descriptors, predicate or residuals are invalid
         * @throws NullPointerException if a region is null
         */
        public While {
            Objects.requireNonNull(condition, "condition");
            Objects.requireNonNull(body, "body");
            if (carryCount < 1 || carryCount > body.graph().inputs().size())
                throw new IllegalArgumentException("while requires valid carry formals");
            if (!condition.residuals().isEmpty() || !body.residuals().isEmpty())
                throw new IllegalArgumentException("while regions have no residual boundary");
            requireDescriptors(condition.graph(), condition.graph().inputs(),
                    body.graph(), body.graph().inputs(), "while formal");
            if (condition.results().size() != 1)
                throw new IllegalArgumentException("while condition requires one result");
            requirePredicate(descriptor(condition.graph(), condition.results().getFirst()));
            if (body.results().size() != carryCount)
                throw new IllegalArgumentException("while body result count must match carry count");
            for (int i = 0; i < carryCount; i++)
                requireSame(descriptor(body.graph(), body.graph().inputs().get(i)),
                        descriptor(body.graph(), body.results().get(i)), "while carry");
        }
    }

    /**
     * Inference-only lazy conditional with operands {@code predicate, formals...}.
     * Corresponding results must have matching dtypes, but may differ in rank or extent.
     * @param whenTrue selected region when the predicate is true
     * @param whenFalse selected region when the predicate is false
     */
    record RuntimeIf(GraphRegion whenTrue, GraphRegion whenFalse) implements GraphOperation {
        public RuntimeIf {
            Objects.requireNonNull(whenTrue, "whenTrue");
            Objects.requireNonNull(whenFalse, "whenFalse");
            if (!whenTrue.residuals().isEmpty() || !whenFalse.residuals().isEmpty())
                throw new IllegalArgumentException("runtime if regions have no residual boundary");
            requireDescriptors(whenTrue.graph(), whenTrue.graph().inputs(),
                    whenFalse.graph(), whenFalse.graph().inputs(), "runtime if formal");
            if (whenTrue.results().size() != whenFalse.results().size())
                throw new IllegalArgumentException("runtime if result count mismatch");
            for (int i = 0; i < whenTrue.results().size(); i++)
                requireType(descriptor(whenTrue.graph(), whenTrue.results().get(i)),
                        descriptor(whenFalse.graph(), whenFalse.results().get(i)), "runtime if result");
        }
    }

    /**
     * Inference-only loop with operands {@code limit, initialCondition, carry..., captures...}.
     * Body formals are {@code iteration, currentCondition, carry..., captures...}.
     * Body results are {@code nextCondition, nextCarry..., emissions...}; outer results are
     * final carries and time-major emission histories. Saved body residuals each add four
     * packed vectors: lanes, lane offsets, dimensions and dimension offsets.
     * An unranked formal permits its carry to change rank. Ordinary histories still require
     * matching shapes within an invocation; packed residuals do not.
     * @param body closed step region with optional packed residual roles
     * @param carryCount number of leading carry formals after iteration and condition
     * @param hasLimit whether the scalar INT64 limit is used (zero placeholder otherwise)
     * @param usesCondition whether the scalar BOOL condition is tested (true placeholder otherwise)
     */
    record RuntimeLoop(GraphRegion body, int carryCount, boolean hasLimit,
                       boolean usesCondition) implements GraphOperation {
        public RuntimeLoop {
            Objects.requireNonNull(body, "body");
            Graph graph = body.graph();
            if (carryCount < 0 || graph.inputs().size() < 2L + carryCount
                    || body.results().size() < 1L + carryCount || body.results().size() < 2)
                throw new IllegalArgumentException("runtime loop region role count mismatch");
            requireScalar(descriptor(graph, graph.inputs().getFirst()), DataType.INT64, "runtime loop iteration");
            requireScalar(descriptor(graph, graph.inputs().get(1)), DataType.BOOL, "runtime loop current condition");
            requireScalar(descriptor(graph, body.results().getFirst()), DataType.BOOL, "runtime loop next condition");
            for (int i = 0; i < carryCount; i++) {
                TensorDescriptor formal = descriptor(graph, graph.inputs().get(i + 2));
                TensorDescriptor next = descriptor(graph, body.results().get(i + 1));
                requireType(next, formal, "runtime loop carry");
                if (formal.shape().isRanked() && (!next.shape().isRanked() || formal.shape().rank() != next.shape().rank()))
                    throw new IllegalArgumentException("runtime loop next carry rank must match the ranked formal");
            }
        }
    }

    /**
     * Closed step graph whose formals are carries, sequence slices, then invariants.
     * Results are next carries followed by emissions; outer results are final carries,
     * time-stacked emissions and time-stacked residuals. Length-aware scans add a final
     * outer lengths operand, not an extra body formal.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="graphControlDescriptors"}
     *
     * @param body independently scoped step graph
     * @param carryCount number of leading carry formals and results
     * @param sequenceCount positive number of time-major sequence inputs
     * @param invariantCount number of trailing unchanged step formals
     * @param emissionCount number of per-step semantic outputs after carries
     * @param reverse whether iteration traverses time in reverse
     * @param lengthAware whether per-row lengths mask step activity
     * @param rowCarryCount number of leading carries whose row axis is zero
     * @param sequenceRowAxes optional row axis for each sequence slice; empty list for all-valid scans
     * @param activity optional lexical presence rules with node IDs local to body
     */
    record Scan(GraphRegion body, int carryCount, int sequenceCount, int invariantCount,
                int emissionCount, boolean reverse, boolean lengthAware, int rowCarryCount,
                List<OptionalInt> sequenceRowAxes, Optional<GraphScanActivity> activity) implements GraphOperation {
        /**
         * Copies row declarations and validates role counts, carry descriptors and local activity IDs.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="graphControlDescriptors"}
         *
         * @param body non-null step region
         * @param carryCount number of carried formals
         * @param sequenceCount positive number of sequence formals
         * @param invariantCount number of unchanged formals
         * @param emissionCount number of emitted results
         * @param reverse reverse traversal flag
         * @param lengthAware per-row length masking flag
         * @param rowCarryCount leading row-indexed carry count
         * @param sequenceRowAxes per-sequence optional slice row axes
         * @param activity optional lexical activity rules
         * @throws IllegalArgumentException if role counts, declarations, descriptors or activity IDs are invalid
         * @throws NullPointerException if required metadata is null
         */
        public Scan {
            Objects.requireNonNull(body, "body");
            sequenceRowAxes = List.copyOf(sequenceRowAxes);
            Objects.requireNonNull(activity, "activity");
            if (carryCount < 0 || sequenceCount < 1 || invariantCount < 0 || emissionCount < 0
                    || (long) carryCount + emissionCount < 1)
                throw new IllegalArgumentException("invalid scan role counts");
            if (body.graph().inputs().size() != (long) carryCount + sequenceCount + invariantCount
                    || body.results().size() != (long) carryCount + emissionCount)
                throw new IllegalArgumentException("scan region role count mismatch");
            for (int i = 0; i < carryCount; i++)
                requireSame(descriptor(body.graph(), body.graph().inputs().get(i)),
                        descriptor(body.graph(), body.results().get(i)), "scan carry");
            if (rowCarryCount < 0 || rowCarryCount > carryCount)
                throw new IllegalArgumentException("invalid row carry count");
            if (lengthAware && sequenceRowAxes.size() != sequenceCount)
                throw new IllegalArgumentException("sequence row axes count mismatch");
            for (OptionalInt axis : sequenceRowAxes)
                if (axis.isPresent() && axis.getAsInt() < 0)
                    throw new IllegalArgumentException("sequence row axes must be nonnegative");
            if (!lengthAware && (rowCarryCount != 0 || !sequenceRowAxes.isEmpty()))
                throw new IllegalArgumentException("all-valid scan has no row declarations");
            if (activity.isPresent()) {
                GraphScanActivity control = activity.orElseThrow();
                if (control.channelCount() > carryCount)
                    throw new IllegalArgumentException("scan activity exceeds carry count");
                requireLocalNodes(body.graph(), control.operations().keySet());
                requireLocalNodes(body.graph(), control.merges().keySet());
                requireLocalNodes(body.graph(), control.accumulators().keySet());
            }
        }
    }

    /**
     * Looks up a named authored region.
     * @param name case-sensitive role: {@code whenTrue} or {@code whenFalse} for If,
     *             {@code condition} or {@code body} for While, or {@code body} for Scan
     * @return the region in that role
     * @throws IllegalArgumentException if this operation has no such named region
     */
    default GraphRegion region(String name) {
        return switch (this) {
            case If branch when "whenTrue".equals(name) -> branch.whenTrue();
            case If branch when "whenFalse".equals(name) -> branch.whenFalse();
            case While loop when "condition".equals(name) -> loop.condition();
            case While loop when "body".equals(name) -> loop.body();
            case Scan scan when "body".equals(name) -> scan.body();
            default -> throw unknownRegion(name);
        };
    }

    /**
     * Replaces a named authored region and validates the operation's full region boundary.
     * @param name case-sensitive role as in {@link #region(String)}
     * @param region new region for that role
     * @return operation with the named region replaced
     * @throws IllegalArgumentException if the role is unknown, the new boundary is incompatible,
     *                                  or the Scan uses length or activity rules
     * @throws NullPointerException if the new region is null for a recognized role
     */
    default GraphOperation withRegion(String name, GraphRegion region) {
        return switch (this) {
            case If branch when "whenTrue".equals(name) -> new If(region, branch.whenFalse());
            case If branch when "whenFalse".equals(name) -> new If(branch.whenTrue(), region);
            case While loop when "condition".equals(name) -> new While(region, loop.body(), loop.carryCount());
            case While loop when "body".equals(name) -> new While(loop.condition(), region, loop.carryCount());
            case Scan scan when "body".equals(name) -> {
                Objects.requireNonNull(region, "region");
                // Row rules may no longer hold, and activity keys refer to the original body node IDs.
                if (scan.lengthAware() || scan.activity().isPresent())
                    throw new IllegalArgumentException("Cannot replace a length-aware or active Scan body");
                yield new Scan(region, scan.carryCount(), scan.sequenceCount(), scan.invariantCount(),
                        scan.emissionCount(), scan.reverse(), scan.lengthAware(), scan.rowCarryCount(),
                        scan.sequenceRowAxes(), scan.activity());
            }
            default -> throw unknownRegion(name);
        };
    }

    private IllegalArgumentException unknownRegion(String name) {
        return new IllegalArgumentException("Unknown " + getClass().getSimpleName() + " region: " + name);
    }

    /**
     * Validates structural control-flow arity only, not primitive shape inference.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="graphControlDescriptors"}
     *
     * @param inputCount number of enclosing node operands
     * @param outputCount number of enclosing node results
     * @throws IllegalArgumentException if counts are invalid or disagree with region roles
     */
    default void validateArity(int inputCount, int outputCount) {
        if (inputCount < 0 || outputCount < 1)
            throw new IllegalArgumentException("invalid node arity");
        switch (this) {
            case Primitive ignored -> { }
            case Alias ignored -> requireArity(inputCount, outputCount, 1, 1);
            case If operation -> requireArity(inputCount, outputCount,
                    (long) operation.whenTrue().graph().inputs().size() + 1,
                    (long) operation.whenTrue().results().size() + operation.whenTrue().residuals().size()
                            + operation.whenFalse().residuals().size());
            case While operation -> requireArity(inputCount, outputCount,
                    operation.body().graph().inputs().size(), operation.carryCount());
            case RuntimeIf operation -> requireArity(inputCount, outputCount,
                    (long) operation.whenTrue().graph().inputs().size() + 1,
                    operation.whenTrue().results().size());
            case RuntimeLoop operation -> requireArity(inputCount, outputCount,
                    operation.body().graph().inputs().size(), operation.body().results().size() - 1L
                            + (long) RuntimeRandomResiduals.PACKED_WIDTH * operation.body().residuals().size());
            case Scan operation -> requireArity(inputCount, outputCount,
                    (long) operation.carryCount() + operation.sequenceCount() + operation.invariantCount()
                            + (operation.lengthAware() ? 1 : 0),
                    (long) operation.carryCount() + operation.emissionCount() + operation.body().residuals().size());
        }
    }

    private static void requireArity(int inputs, int outputs, long expectedInputs, long expectedOutputs) {
        if (inputs != expectedInputs || outputs != expectedOutputs)
            throw new IllegalArgumentException("control operation arity mismatch");
    }

    private static void requireLocalNodes(Graph graph, Iterable<NodeId> nodes) {
        for (NodeId id : nodes)
            if (id.value() >= graph.nodes().size())
                throw new IllegalArgumentException("activity node is outside its scan body");
    }

    private static TensorDescriptor descriptor(Graph graph, ValueId id) {
        return graph.value(id).descriptor();
    }

    private static void requireDescriptors(Graph leftGraph, List<ValueId> left,
                                           Graph rightGraph, List<ValueId> right, String role) {
        if (left.size() != right.size()) throw new IllegalArgumentException(role + " count mismatch");
        for (int i = 0; i < left.size(); i++)
            requireSame(descriptor(leftGraph, left.get(i)), descriptor(rightGraph, right.get(i)), role);
    }

    private static void requireSame(TensorDescriptor left, TensorDescriptor right, String role) {
        if (!left.equals(right)) throw new IllegalArgumentException(role + " descriptors must match exactly");
    }

    private static void requireType(TensorDescriptor actual, TensorDescriptor expected, String role) {
        if (!actual.hasSameElementType(expected))
            throw new IllegalArgumentException(role + " dtypes must match");
    }

    private static void requireScalar(TensorDescriptor descriptor, DataType type, String role) {
        if (descriptor.dataType() != type || descriptor.hasLogicalFormat() || !descriptor.shape().equals(Shape.scalar()))
            throw new IllegalArgumentException(role + " must be scalar " + type);
    }

    private static void requirePredicate(TensorDescriptor descriptor) {
        if (descriptor.dataType() != DataType.BOOL || !descriptor.shape().equals(Shape.scalar()))
            throw new IllegalArgumentException("predicate must be scalar BOOL");
    }
}
