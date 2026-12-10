package io.github.pho001.synaptik.tensor.operation;

import io.github.pho001.synaptik.tensor.*;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.*;
import java.util.*;

/** Explicit ROW/SHARED proofs for length-aware lexical bodies, independent of runtime lengths.
 * <p>ROW facts track which logical coordinate denotes a batch row. SHARED means independent of row identity; it does not mean that tensor values are constant. Terminal row reductions may feed isolated shared accumulations but cannot be reused as ordinary row values. This proof is deliberately stricter than comparing runtime extents.</p>
 * <p>Semantic example (construction does not execute the described values):</p>
 * <pre>{@code
 * var row = ScanSemantics.declared(
 *         new io.github.pho001.synaptik.tensor.TensorDescriptor(
 *                 io.github.pho001.synaptik.tensor.dtype.DataType.FLOAT32,
 *                 io.github.pho001.synaptik.tensor.shape.Shape.of(2, 3)),
 *         java.util.OptionalInt.of(0),
 *         new io.github.pho001.synaptik.tensor.shape.StaticDimension(2));
 * // FLOAT32 [2,3]: axis 0 is ROW; the static feature domain has extent 3.
 * }</pre>
 */
public final class ScanSemantics {
    private ScanSemantics() {}
    private static IllegalArgumentException failure() { return new IllegalArgumentException("unproved scan row coordinate or shared-state isolation"); }
    private static int row(Scan.ValueSemantics fact) { return fact.rowAxis().orElse(-1); }
    private static int merge(int a, int b) { if (a >= 0 && b >= 0 && a != b) throw failure(); return Math.max(a, b); }
    private static boolean one(Shape shape, int axis) { return shape.dimension(axis).equals(new StaticDimension(1)); }
    private static boolean same(Scan.ValueSemantics fact, Shape shape, int axis) { return row(fact) >= 0 ? row(fact) == axis : one(shape, axis); }
    /**
     * Validates a lexical ROW or SHARED declaration. A row axis must equal the batch dimension by dimension identity/equality, not merely by a coincidental runtime size; all non-row extents must be static.
     * <pre>{@code
     * var descriptor = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
     * var fact = ScanSemantics.declared(descriptor, OptionalInt.of(0), new StaticDimension(2));
     * // FLOAT32 [2,3] has row axis 0; fact.terminal() is false.
     * }</pre>
     *
     * @param descriptor non-null value descriptor being classified
     * @param axis non-null optional row coordinate; empty declares SHARED
     * @param batch non-null static or dynamic batch dimension shared by row declarations
     * @return non-terminal semantics with the declared row coordinate and no contributor routes
     * @throws IllegalArgumentException if row identity or the non-row static shape cannot be proved
     * @throws ArithmeticException if the non-empty feature count overflows a signed long
     */
    public static Scan.ValueSemantics declared(TensorDescriptor descriptor, OptionalInt axis, Dimension batch) {
        Objects.requireNonNull(descriptor, "descriptor"); Objects.requireNonNull(axis, "rowAxis"); Objects.requireNonNull(batch, "batch");
        if (!(batch instanceof StaticDimension) && !(batch instanceof DynamicDimension)) throw failure();
        Shape shape = descriptor.shape(); int row = axis.orElse(-1);
        if (row >= shape.rank() || row < -1 || row >= 0 && !shape.dimension(row).equals(batch)) throw failure();
        boolean empty = false;
        for (int i = 0; i < shape.rank(); i++) if (i != row) {
            if (!(shape.dimension(i) instanceof StaticDimension fixed)) throw failure();
            empty |= fixed.size() == 0;
        }
        if (!empty) {
            long features = 1;
            for (int i = 0; i < shape.rank(); i++) if (i != row)
                features = Math.multiplyExact(features, ((StaticDimension) shape.dimension(i)).size());
        }
        return new Scan.ValueSemantics(axis, false, List.of());
    }
    /**
     * Proves row-coordinate preservation and shared-state isolation for a length-aware scan body. Numerical equality of extents is not evidence of row identity; no valid-length values are read.
     * <pre>{@code
     * var step = Tensor.input(DataType.FLOAT32, Shape.of(2, 3));
     * var body = new ScanBody(List.of(), List.of(step), List.of(), List.of(), List.of(step));
     * var scan = new StructuredOperation.Scan(body, false, true, 0, List.of(OptionalInt.of(0)));
     * ScanSemantics.validate(scan, List.of(
     *         new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)),
     *         new TensorDescriptor(DataType.INT64, Shape.of(2))));
     * // Four time slices; FLOAT32 [2,3] emission preserves row axis 0.
     * // Only descriptors are proved: no tensor values or lengths are executed.
     * }</pre>
     *
     * @param scan non-null length-aware scan with row declarations
     * @param inputs ordered full scan operand descriptors, ending in INT64[batch] valid lengths
     * @throws IllegalArgumentException if row isolation, shared accumulation or a body contributor route cannot be proved
     */
    public static void validate(StructuredOperation.Scan scan, List<TensorDescriptor> inputs) { facts(scan, inputs); }
    /**
     * Proves a length-aware body and returns lexical semantics for its formal and produced tensor identities. Shared carry updates must be isolated additive accumulations; row carries and emissions retain row axis zero.
     * <pre>{@code
     * var step = Tensor.input(DataType.FLOAT32, Shape.of(2, 3));
     * var body = new ScanBody(List.of(), List.of(step), List.of(), List.of(), List.of(step));
     * var scan = new StructuredOperation.Scan(body, false, true, 0, List.of(OptionalInt.of(0)));
     * var proof = ScanSemantics.facts(scan, List.of(
     *         new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3)),
     *         new TensorDescriptor(DataType.INT64, Shape.of(2))));
     * int rowAxis = proof.get(step).rowAxis().orElseThrow(); // 0 for FLOAT32 [2,3].
     * // The map uses lexical tensor identities; no numerical execution occurs.
     * }</pre>
     *
     * @param scan non-null length-aware scan whose lexical body is analyzed
     * @param inputs ordered scan descriptors including the final INT64 row-length vector
     * @return unmodifiable identity-keyed map from body tensors to proved semantics
     * @throws IllegalArgumentException if body row coordinates, shared-state isolation or length metadata cannot be proved
     */
    public static Map<Tensor, Scan.ValueSemantics> facts(StructuredOperation.Scan scan, List<TensorDescriptor> inputs) {
        ScanBody body = scan.body(); int c = body.carry().size(), s = body.step().size();
        TensorDescriptor lengths = inputs.getLast();
        if (lengths.dataType() != DataType.INT64 || lengths.shape().rank() != 1) throw failure();
        Dimension batch = lengths.shape().dimension(0);
        var facts = new IdentityHashMap<Tensor, Scan.ValueSemantics>();
        var sharedRoots = new IdentityHashMap<Tensor, Tensor>();
        for (int i = 0; i < body.formals().size(); i++) {
            int axis = -1;
            if (i < c) { if (i < scan.rowCarryCount()) axis = 0; else sharedRoots.put(body.carry().get(i), body.nextCarry().get(i)); }
            else if (i < c + s) axis = scan.sequenceRowAxes().get(i - c).orElse(-1);
            facts.put(body.formals().get(i), declared(body.formals().get(i).descriptor(), axis < 0 ? OptionalInt.empty() : OptionalInt.of(axis), batch));
        }
        Set<Tensor> dependent = ScanBody.identitySet(); dependent.addAll(sharedRoots.keySet());
        for (TensorProducer producer : body.producers()) {
            for (int i = 0; i < producer.inputs().size(); i++) {
                Tensor input = producer.inputs().get(i);
                if (dependent.contains(input) && (i != 0 || !(producer.operation() instanceof Operation.Add)
                        || sharedRoots.get(input) != producer.output(0))) throw failure();
            }
            var results = ordinary(producer.operation(), producer.inputs().stream().map(Tensor::descriptor).toList(),
                    producer.inputs().stream().map(facts::get).toList(), producer.outputDescriptors(), batch);
            for (int i = 0; i < results.size(); i++) {
                facts.put(producer.output(i), results.get(i));
                if (results.get(i).directInputs().stream().anyMatch(j -> dependent.contains(producer.inputs().get(j)))) dependent.add(producer.output(i));
            }
        }
        for (int i = 0; i < c; i++) {
            Tensor root = body.nextCarry().get(i);
            if (i < scan.rowCarryCount()) { if (row(facts.get(root)) != 0 || facts.get(root).terminal()) throw failure(); }
            else {
                TensorProducer p = root.provenance().orElseThrow(ScanSemantics::failure).producer();
                if (!(p.operation() instanceof Operation.Add) || p.inputs().getFirst() != body.carry().get(i)
                        || row(facts.get(root)) >= 0 || row(facts.get(p.inputs().get(1))) >= 0
                        || !p.inputs().get(1).descriptor().equals(body.carry().get(i).descriptor()) || dependent.contains(p.inputs().get(1))) throw failure();
            }
        }
        for (Tensor root : body.emissions()) if (row(facts.get(root)) != 0 || facts.get(root).terminal()) throw failure();
        return Collections.unmodifiableMap(facts);
    }
    /**
     * Propagates contributor-aware row semantics through one operation after requiring canonical descriptor inference. This is a lexical proof, not runtime masking; unsupported row transformations are rejected.
     * <pre>{@code
     * var descriptor = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
     * var batch = new StaticDimension(2);
     * var row = ScanSemantics.declared(descriptor, OptionalInt.of(0), batch);
     * var result = ScanSemantics.ordinary(new Operation.Add(),
     *         List.of(descriptor, descriptor), List.of(row, row),
     *         List.of(descriptor), batch);
     * // FLOAT32 [2,3] + FLOAT32 [2,3] retains row axis 0.
     * // result.getFirst().directInputs() is [0,1]; no values are computed.
     * }</pre>
     *
     * @param operation non-null typed operation whose contributor routes are analyzed
     * @param inputs ordered operation input descriptors
     * @param facts one lexical ROW/SHARED fact per input in the same order
     * @param outputs canonical output descriptors in operation slot order
     * @param batch common static or dynamic row dimension
     * @return one proved lexical fact for each output slot
     * @throws IllegalArgumentException if descriptors are noncanonical or contributor-aware row isolation cannot be proved
     */
    public static List<Scan.ValueSemantics> ordinary(Operation operation, List<TensorDescriptor> inputs,
            List<Scan.ValueSemantics> facts, List<TensorDescriptor> outputs, Dimension batch) {
        if (inputs.size() != facts.size()) throw failure();
        if (!OperationInference.infer(operation, inputs).equals(outputs))
            throw new IllegalArgumentException("noncanonical scan ordinary descriptors");
        for (int i = 0; i < inputs.size(); i++) declared(inputs.get(i), facts.get(i).rowAxis(), batch);
        if (operation instanceof StructuredOperation.If conditional)
            return ControlFlowScanSemantics.conditional(conditional, facts, batch);
        if (operation instanceof StructuredOperation.While loop)
            return ControlFlowScanSemantics.loop(loop, facts, batch);
        if (operation instanceof StructuredOperation) throw failure();
        var result = new ArrayList<Scan.ValueSemantics>();
        boolean anyRow = facts.stream().anyMatch(f -> row(f) >= 0);
        for (int slot = 0; slot < outputs.size(); slot++) {
            List<Integer> routes = routes(operation, inputs.size(), slot);
            int axis = anyRow ? outputRow(operation, inputs, facts, outputs.get(slot).shape(), slot) : -1;
            boolean terminal = false;
            for (int input : routes) terminal |= facts.get(input).terminal() || row(facts.get(input)) >= 0 && axis < 0;
            if (axis >= 0 && terminal) throw failure();
            OptionalInt optional = axis < 0 ? OptionalInt.empty() : OptionalInt.of(axis);
            declared(outputs.get(slot), optional, batch);
            result.add(new Scan.ValueSemantics(optional, terminal, routes));
        }
        return List.copyOf(result);
    }
    private static List<Integer> routes(Operation operation, int count, int slot) {
        if (operation instanceof Operation.SliceByDescriptor) return List.of(0);
        if (operation instanceof NeuralOperation.BatchNormTraining) return switch (slot) {
            case 0 -> List.of(0, 1, 2); case 1 -> List.of(0, 3); case 2 -> List.of(0, 4); case 3, 4 -> List.of(0); default -> throw failure();
        };
        if (operation instanceof NeuralOperation.ScaledDotProductAttention && slot == 1) return count == 4 ? List.of(0, 1, 3) : List.of(0, 1);
        var routes = new ArrayList<Integer>(); for (int i = 0; i < count; i++) routes.add(i); return List.copyOf(routes);
    }
    private static int descriptorSliceRow(Operation.SliceByDescriptor slice, int row) {
        for (var axis : slice.axes()) if (axis.axis() == row) throw failure();
        return row;
    }

    private static int pointwise(List<TensorDescriptor> inputs, List<Scan.ValueSemantics> facts, Shape output) {
        int axis = -1;
        for (int i = 0; i < inputs.size(); i++) if (row(facts.get(i)) >= 0)
            axis = merge(axis, row(facts.get(i)) + output.rank() - inputs.get(i).shape().rank());
        if (axis >= 0) for (int i = 0; i < inputs.size(); i++) if (row(facts.get(i)) < 0) {
            int aligned = axis - output.rank() + inputs.get(i).shape().rank();
            if (aligned >= 0 && !one(inputs.get(i).shape(), aligned)) throw failure();
        }
        return axis;
    }
    private static int outputRow(Operation operation, List<TensorDescriptor> inputs, List<Scan.ValueSemantics> facts, Shape out, int slot) {
        Shape in = inputs.getFirst().shape(); int row = row(facts.getFirst());
        return switch (operation) {
            case Operation.Add ignored -> pointwise(inputs, facts, out);
            case Operation.Sub ignored -> pointwise(inputs, facts, out);
            case Operation.Mul ignored -> pointwise(inputs, facts, out);
            case Operation.Div ignored -> pointwise(inputs, facts, out);
            case Operation.Expand ignored -> pointwise(inputs, facts, out);
            case ElementwiseOperation ignored -> pointwise(inputs, facts, out);
            case Operation.Reshape ignored -> row < 0 ? -1 : reshape(in, row, out);
            case Operation.ExpandDims a -> row < 0 ? -1 : row + (a.axis() <= row ? 1 : 0);
            case Operation.Squeeze a -> remove(row, a.axis());
            case Operation.Sum a -> reduce(row, a.axes(), a.keepDimensions(), true);
            case Operation.SumWithAxes _, Operation.ReduceWithAxes _, Operation.CumulativeWithAxis _,
                    Operation.ReshapeFromShape _, Operation.ExpandFromShape _,
                    Operation.FullFromShape _, Operation.SliceFromBounds _, Operation.TopKFromK _,
                    Operation.IotaFromSize _, Operation.PadFromSizes _, Operation.ShapeTransformFrom _,
                    Operation.RuntimeGridSample _, Operation.RuntimeGridSampleVjp _ -> throw failure();
            case Operation.SliceByDescriptor a -> descriptorSliceRow(a, row);
            case Operation.SumToShape ignored -> row < 0 || row < in.rank() - out.rank()
                    || !in.dimension(row).equals(out.dimension(row - in.rank() + out.rank())) ? -1 : row - in.rank() + out.rank();
            case ReductionOperation a -> reduction(a, inputs, facts, out);
            case IndexOperation a -> index(a, inputs, facts, out);
            case LinearOperation.Matmul _ -> matmul(inputs, facts, out);
            case LinearOperation.Contract contraction -> contract(contraction, inputs, facts);
            case LinearOperation.Determinant _, LinearOperation.Fourier _ -> {
                if (row >= in.rank() - 2) throw failure();
                yield row;
            }
            case LinearOperation.Diagonal a -> {
                int first = in.normalizeAxis(a.firstAxis()), second = in.normalizeAxis(a.secondAxis());
                if (row == first || row == second) throw failure();
                yield remove(row, second);
            }
            case SpatialOperation a -> spatial(a, inputs, facts, out);
            case NeuralOperation a -> neural(a, inputs, facts, out, slot);
            case Operation.Neg ignored -> row;
            case Operation.Reciprocal ignored -> row;
            case Operation.Exp ignored -> row;
            case Operation.Log ignored -> row;
            case Operation.Sqrt ignored -> row;
            case Operation.Cast ignored -> row;
            case Operation.Full ignored -> -1;
            case StructuredOperation ignored -> throw failure();
        };
    }
    private static int remove(int row, int axis) { if (row == axis) throw failure(); return row < 0 ? -1 : row - (axis < row ? 1 : 0); }
    private static int reduce(int row, List<Integer> axes, boolean keep, boolean sum) {
        if (row < 0) return -1;
        if (axes.contains(row)) { if (!sum) throw failure(); return -1; }
        int result = row; if (!keep) for (int axis : axes) if (axis < row) result--; return result;
    }
    private static int along(int row, int axis) { if (row == axis) throw failure(); return row; }
    private static int reduction(ReductionOperation op, List<TensorDescriptor> inputs, List<Scan.ValueSemantics> facts, Shape out) {
        int row = inputs.size() > 1 ? pointwise(inputs, facts, inputs.getFirst().shape()) : row(facts.getFirst());
        return switch (op) {
            case ReductionOperation.Reduce a -> reduce(row, a.axes(), a.keepDimensions(), a.kind() == Operation.ReduceKind.SUM);
            case ReductionOperation.Mean a -> reduce(row, a.axes(), a.keepDimensions(), false);
            case ReductionOperation.Prod a -> reduce(row, a.axes(), a.keepDimensions(), false);
            case ReductionOperation.Min a -> reduce(row, a.axes(), a.keepDimensions(), false);
            case ReductionOperation.Max a -> reduce(row, a.axes(), a.keepDimensions(), false);
            case ReductionOperation.All a -> reduce(row, a.axes(), a.keepDimensions(), false);
            case ReductionOperation.Any a -> reduce(row, a.axes(), a.keepDimensions(), false);
            case ReductionOperation.LogSumExp a -> reduce(row, a.axes(), a.keepDimensions(), false);
            case ReductionOperation.L1Norm a -> reduce(row, a.axes(), a.keepDimensions(), false);
            case ReductionOperation.L2Norm a -> reduce(row, a.axes(), a.keepDimensions(), false);
            case ReductionOperation.Variance a -> reduce(row, a.axes(), a.keepDimensions(), false);
            case ReductionOperation.StandardDeviation a -> reduce(row, a.axes(), a.keepDimensions(), false);
            case ReductionOperation.MaskedSum a -> reduce(row, List.of(a.axis()), false, true);
            case ReductionOperation.MaskedMean a -> reduce(row, List.of(a.axis()), false, false);
            case ReductionOperation.ArgMin a -> reduce(row, List.of(a.axis()), a.keepDimensions(), false);
            case ReductionOperation.ArgMax a -> reduce(row, List.of(a.axis()), a.keepDimensions(), false);
            case ReductionOperation.CumSum a -> along(row, a.axis());
            case ReductionOperation.CumProd a -> along(row, a.axis());
            case ReductionOperation.Sort a -> along(row, a.axis());
            case ReductionOperation.Argsort a -> along(row, a.axis());
            case ReductionOperation.TopK a -> along(row, a.axis());
        };
    }
    private static long product(Shape shape, int from, int to) {
        for (int i = from; i < to; i++) if (shape.dimension(i).equals(new StaticDimension(0))) return 0;
        long product = 1;
        for (int i = from; i < to; i++) {
            if (!(shape.dimension(i) instanceof StaticDimension fixed)) throw failure();
            product = Math.multiplyExact(product, fixed.size());
        }
        return product;
    }
    private static int reshape(Shape input, int row, Shape output) {
        if (input.equals(output)) return row;
        long before = product(input, 0, row), after = product(input, row + 1, input.rank());
        for (int axis = 0; axis < output.rank(); axis++) if (output.dimension(axis).equals(input.dimension(row))
                && before == product(output, 0, axis) && after == product(output, axis + 1, output.rank())) return axis;
        throw failure();
    }
    private static int index(IndexOperation op, List<TensorDescriptor> inputs, List<Scan.ValueSemantics> facts, Shape out) {
        int row = facts.isEmpty() ? -1 : row(facts.getFirst());
        return switch (op) {
            case IndexOperation.Iota _, IndexOperation.ShapeOf _ -> -1;
            case IndexOperation.DescriptorRange _, IndexOperation.UnsignedBinary _ -> pointwise(inputs, facts, out);
            case IndexOperation.ExpandChecked _ -> pointwise(inputs, facts, out);
            case IndexOperation.ReshapeChecked _ -> row < 0 ? -1 : reshape(inputs.getFirst().shape(), row, out);
            case IndexOperation.Contiguous _, IndexOperation.NarrowIntegerCast _, IndexOperation.EncodedCast _,
                 IndexOperation.LogicalBitCast _ -> row;
            case IndexOperation.OneHot ignored -> row;
            case IndexOperation.Permute a -> row < 0 ? -1 : a.axes().indexOf(row);
            case IndexOperation.Select a -> remove(row, a.axis());
            case IndexOperation.Concat a -> composition(inputs, facts, a.axis(), false);
            case IndexOperation.Stack a -> composition(inputs, facts, a.axis(), true);
            case IndexOperation.Pad a -> { if (row >= 0 && (a.before().get(row) != 0 || a.after().get(row) != 0)) throw failure(); yield row; }
            case IndexOperation.BoundaryPad a -> {
                if (row >= 0 && (a.before().get(row) != 0 || a.after().get(row) != 0)) throw failure();
                yield row;
            }
            case IndexOperation.ReverseSequence a -> {
                if (row(facts.get(1)) >= 0 || row == inputs.getFirst().shape().normalizeAxis(a.timeAxis())) throw failure();
                yield row;
            }
            case IndexOperation.Tile a -> { if (row >= 0 && a.repeats().get(row) != 1) throw failure(); yield row; }
            case IndexOperation.TupleWidth ignored -> row;
            case IndexOperation.Crop a -> region(inputs, facts, a.targetShape(), a.prefixShape());
            case IndexOperation.PrefixUpdate a -> region(inputs, facts, inputs.get(1).shape(), a.prefixShape());
            case IndexOperation.Slice a -> slice(inputs, facts, a.slice());
            case IndexOperation.SliceUpdate a -> slice(inputs, facts, a.slice());
            case IndexOperation.Gather a -> gather(inputs, facts, a.axis(), false, -1);
            case IndexOperation.GatherElements a -> gather(inputs, facts, inputs.getFirst().shape().normalizeAxis(a.axis()), true, -1);
            case IndexOperation.GatherNd a -> gather(inputs, facts, -1, false, a.batchDimensions());
            case IndexOperation.ScatterAdd a -> scatter(inputs, facts, a.axis(), false, -1, true);
            case IndexOperation.ScatterElements a -> scatter(inputs, facts, inputs.getFirst().shape().normalizeAxis(a.axis()),
                    true, -1, a.reduction() == ScatterReduction.ADD);
            case IndexOperation.ScatterNd a -> scatter(inputs, facts, -1, false, a.batchDimensions(), a.reduction() == ScatterReduction.ADD);
        };
    }
    private static int composition(List<TensorDescriptor> inputs, List<Scan.ValueSemantics> facts, int axis, boolean stack) {
        int result = -1;
        for (int i = 0; i < inputs.size(); i++) { int row = row(facts.get(i)); if (row < 0) continue;
            if (!stack && axis == row && inputs.size() != 1) throw failure(); result = merge(result, row + (stack && axis <= row ? 1 : 0)); }
        if (result >= 0) for (int i = 0; i < inputs.size(); i++) if (row(facts.get(i)) < 0
                && !one(inputs.get(i).shape(), result - (stack && axis < result ? 1 : 0))) throw failure();
        return result;
    }
    private static int region(List<TensorDescriptor> inputs, List<Scan.ValueSemantics> facts, Shape target, Shape prefix) {
        int row = row(facts.getFirst()); if (inputs.size() == 2) {
            row = merge(row, row(facts.get(1)));
            if (row >= 0 && (!same(facts.get(0), inputs.get(0).shape(), row) || !same(facts.get(1), inputs.get(1).shape(), row))) throw failure();
        }
        if (row >= 0 && (!target.dimension(row).equals(inputs.getFirst().shape().dimension(row)) || !prefix.dimension(row).equals(new StaticDimension(0)))) throw failure();
        return row;
    }
    private static int slice(List<TensorDescriptor> inputs, List<Scan.ValueSemantics> facts, SliceSpec spec) {
        int row = row(facts.getFirst()); if (inputs.size() == 2) {
            row = merge(row, row(facts.get(1)));
            if (row >= 0 && (!same(facts.get(0), inputs.get(0).shape(), row) || !same(facts.get(1), inputs.get(1).shape(), row))) throw failure();
        }
        int position = spec.axes().indexOf(row);
        if (position >= 0 && (spec.starts().get(position) != 0 || spec.steps().get(position) != 1
                || !inputs.getFirst().shape().dimension(row).equals(new StaticDimension(spec.lengths().get(position))))) throw failure();
        return row;
    }
    private static int gather(List<TensorDescriptor> inputs, List<Scan.ValueSemantics> facts, int axis, boolean elements, int prefix) {
        Shape data = inputs.get(0).shape(), indices = inputs.get(1).shape(); int d = row(facts.get(0)), i = row(facts.get(1));
        if (prefix >= 0) {
            int depth = Math.toIntExact(((StaticDimension) indices.dimension(-1)).size());
            if (i == indices.rank() - 1 || d >= prefix && d < prefix + depth) throw failure();
            int result = d < 0 ? -1 : d < prefix ? d : indices.rank() - 1 + d - prefix - depth;
            if (i >= 0) result = merge(result, i);
            if (result >= 0 && result < prefix && (d < 0 && !one(data, result) || i < 0 && !one(indices, result))) throw failure(); return result;
        }
        if (d == axis) throw failure();
        if (elements) { int result = merge(d, i); if (result >= 0 && (d < 0 && result != axis && !one(data, result) || i < 0 && !one(indices, result))) throw failure(); return result; }
        int result = d < 0 ? -1 : d < axis ? d : d + indices.rank() - 1; return i < 0 ? result : merge(result, axis + i);
    }
    private static int scatter(List<TensorDescriptor> inputs, List<Scan.ValueSemantics> facts, int axis, boolean elements, int prefix, boolean add) {
        int base = row(facts.get(0)), index = row(facts.get(1)), update = row(facts.get(2));
        Shape indices = inputs.get(1).shape(), updates = inputs.get(2).shape();
        if (base < 0 && (!add || facts.get(1).terminal() || facts.get(2).terminal())) throw failure();
        if (prefix >= 0) {
            int depth = Math.toIntExact(((StaticDimension) indices.dimension(-1)).size()); if (index == indices.rank() - 1) throw failure();
            if (base < 0) {
                if (update >= indices.rank() - 1) { if (index >= 0) throw failure(); return -1; }
                int contributor = merge(index, update);
                if (contributor < 0 || contributor >= indices.rank() - 1 || !same(facts.get(1), indices, contributor) || !same(facts.get(2), updates, contributor)) throw failure(); return -1;
            }
            if (base >= prefix && base < prefix + depth) throw failure();
            int mapped = base < prefix ? base : indices.rank() - 1 + base - prefix - depth;
            if (!same(facts.get(2), updates, mapped) || base < prefix && !same(facts.get(1), indices, base) || base >= prefix && index >= 0) throw failure(); return base;
        }
        if (elements) {
            if (base < 0) { int contributor = merge(index, update); if (contributor < 0 || !same(facts.get(1), indices, contributor) || !same(facts.get(2), updates, contributor)) throw failure(); }
            // A row mask spans the whole batch. An element scatter cannot shrink that coordinate.
            else if (base == axis || !indices.dimension(base).equals(inputs.getFirst().shape().dimension(base))
                    || !same(facts.get(1), indices, base) || !same(facts.get(2), updates, base)) throw failure();
            return base;
        }
        if (base < 0) {
            if (update >= 0 && (update < axis || update >= axis + indices.rank())) { if (index >= 0) throw failure(); return -1; }
            int contributor = merge(index, update < 0 ? -1 : update - axis);
            if (contributor < 0 || contributor >= indices.rank() || !same(facts.get(1), indices, contributor) || !same(facts.get(2), updates, axis + contributor)) throw failure(); return -1;
        }
        if (base == axis || index >= 0 || !same(facts.get(2), updates, base < axis ? base : base + indices.rank() - 1)) throw failure(); return base;
    }
    private static int contract(LinearOperation.Contract operation, List<TensorDescriptor> inputs,
            List<Scan.ValueSemantics> facts) {
        Shape left = inputs.get(0).shape(), right = inputs.get(1).shape();
        int l = row(facts.get(0)), r = row(facts.get(1));
        int leftPair = -1, rightPair = -1;
        for (int pair = 0; pair < operation.leftAxes().size(); pair++) {
            if (left.normalizeAxis(operation.leftAxes().get(pair)) == l) leftPair = pair;
            if (right.normalizeAxis(operation.rightAxes().get(pair)) == r) rightPair = pair;
        }
        if (leftPair >= 0 || rightPair >= 0) {
            if (leftPair < 0 || rightPair < 0 || leftPair != rightPair) throw failure();
            return -1;
        }
        // Free row axes in both operands would form a Cartesian product of rows.
        if (l >= 0 && r >= 0) throw failure();
        if (l >= 0) {
            int output = l;
            for (int axis : operation.leftAxes()) if (left.normalizeAxis(axis) < l) output--;
            return output;
        }
        if (r >= 0) {
            int output = left.rank() - operation.leftAxes().size() + r;
            for (int axis : operation.rightAxes()) if (right.normalizeAxis(axis) < r) output--;
            return output;
        }
        return -1;
    }

    private static int matmul(List<TensorDescriptor> inputs, List<Scan.ValueSemantics> facts, Shape out) {
        Shape left = inputs.get(0).shape(), right = inputs.get(1).shape();
        int l = row(facts.get(0)), r = row(facts.get(1));
        int lk = left.rank() - 1, rk = right.rank() == 1 ? 0 : right.rank() - 2;
        if (l == lk || r == rk) {
            if (l != lk || r != rk) throw failure();
            return -1;
        }
        int prefix = Math.max(Math.max(0, left.rank() - 2), Math.max(0, right.rank() - 2));
        int lm = l < 0 ? -1 : l < left.rank() - 2 ? l + prefix - (left.rank() - 2) : prefix;
        int rm = r < 0 ? -1 : r < right.rank() - 2 ? r + prefix - (right.rank() - 2)
                : prefix + (left.rank() == 1 ? 0 : 1);
        int result = merge(lm, rm);
        if (result >= 0 && result < prefix) for (int i = 0; i < 2; i++) {
            if (row(facts.get(i)) >= 0) continue;
            Shape shape = inputs.get(i).shape();
            int axis = result - prefix + Math.max(0, shape.rank() - 2);
            if (axis >= 0 && !one(shape, axis)) throw failure();
        }
        return result;
    }
    private static int spatial(SpatialOperation op, List<TensorDescriptor> inputs, List<Scan.ValueSemantics> facts, Shape out) {
        return ScanSpatialSemantics.outputRow(op, inputs, facts, out);
    }
    private static int neural(NeuralOperation op, List<TensorDescriptor> inputs, List<Scan.ValueSemantics> facts, Shape out, int slot) {
        int row = row(facts.getFirst());
        return switch (op) {
            case NeuralOperation.Softmax a -> along(row, a.axis());
            case NeuralOperation.LogSoftmax a -> along(row, a.axis());
            case NeuralOperation.LayerNorm a -> normalized(inputs, facts, out, a.normalizedShape());
            case NeuralOperation.AffineLayerNorm a -> normalized(inputs, facts, out, a.normalizedShape());
            case NeuralOperation.RmsNorm a -> normalized(inputs, facts, out, a.normalizedShape());
            case NeuralOperation.AffineRmsNorm a -> normalized(inputs, facts, out, a.normalizedShape());
            case NeuralOperation.BatchNormTraining a -> batchNorm(op, inputs, facts, a.channelAxis(), true, slot);
            case NeuralOperation.BatchNormInference a -> batchNorm(op, inputs, facts, a.channelAxis(), false, slot);
            case NeuralOperation.MeanSquaredError a -> loss(inputs, facts, -1, a.reduction(), false);
            case NeuralOperation.DenseCategoricalCrossEntropyWithLogits a -> loss(inputs, facts, a.axis(), a.reduction(), false);
            case NeuralOperation.IndexCategoricalCrossEntropyWithLogits a -> loss(inputs, facts, a.axis(), a.reduction(), true);
            case NeuralOperation.ScaledDotProductAttention ignored -> attention(inputs, facts, out, slot);
        };
    }
    private static int normalized(List<TensorDescriptor> inputs, List<Scan.ValueSemantics> facts, Shape out, Shape normalized) {
        int row = row(facts.getFirst()); if (row >= inputs.getFirst().shape().rank() - normalized.rank()) throw failure();
        return pointwise(inputs, facts, out);
    }
    private static int batchNorm(Operation operation, List<TensorDescriptor> inputs, List<Scan.ValueSemantics> facts,
                                 int channel, boolean training, int slot) {
        int result = -1;
        for (int input : routes(operation, inputs.size(), slot)) {
            int row = row(facts.get(input)); if (row < 0) continue;
            if (input == 0) {
                if (training && row != channel) throw failure();
                result = merge(result, slot == 0 ? row : 0);
            } else result = merge(result, slot == 0 ? channel : 0);
        }
        if (result >= 0 && (slot != 0 || result == channel))
            for (int input : routes(operation, inputs.size(), slot))
                if (row(facts.get(input)) < 0 && !one(inputs.get(input).shape(), input == 0 ? channel : 0)) throw failure();
        return result;
    }
    private static int attention(List<TensorDescriptor> inputs, List<Scan.ValueSemantics> facts, Shape output, int slot) {
        int prefix = output.rank() - 2, result = -1;
        for (int input = 0; input < 3; input++) {
            Shape shape = inputs.get(input).shape(); int row = row(facts.get(input)); if (row < 0) continue;
            if (row < shape.rank() - 2) result = merge(result, row + prefix - (shape.rank() - 2));
            else if (input == 0 && row == shape.rank() - 2) result = merge(result, prefix);
            else if (input == 2 && row == shape.rank() - 1) { if (slot == 0) result = merge(result, prefix + 1); }
            else throw failure();
        }
        if (inputs.size() == 4) {
            int row = row(facts.get(3));
            if (row >= 0) {
                int mapped = row + prefix + 2 - inputs.get(3).shape().rank();
                if (mapped == prefix + 1) throw failure(); result = merge(result, mapped);
            }
        }
        if (result >= 0 && result < prefix) for (int input = 0; input < inputs.size(); input++) {
            if (row(facts.get(input)) >= 0) continue;
            Shape shape = inputs.get(input).shape();
            int axis = input == 3 ? result - prefix - 2 + shape.rank() : result - prefix + shape.rank() - 2;
            if (axis >= 0 && !one(shape, axis)) throw failure();
        }
        if (result == prefix) {
            if (row(facts.get(0)) < 0 && !one(inputs.get(0).shape(), inputs.get(0).shape().rank() - 2)) throw failure();
            if (inputs.size() == 4 && row(facts.get(3)) < 0) {
                Shape mask = inputs.get(3).shape(); if (mask.rank() >= 2 && !one(mask, mask.rank() - 2)) throw failure();
            }
        }
        return result;
    }
    private static int loss(List<TensorDescriptor> inputs, List<Scan.ValueSemantics> facts,
                            int axis, LossReduction reduction, boolean indexed) {
        if (reduction != LossReduction.NONE) throw failure();
        int left = row(facts.get(0)), right = row(facts.get(1));
        if (axis >= 0 && (left == axis || !indexed && right == axis)) throw failure();
        int mappedLeft = left < 0 ? -1 : left - (axis >= 0 && axis < left ? 1 : 0);
        int mappedRight = indexed ? right : right < 0 ? -1 : right - (axis >= 0 && axis < right ? 1 : 0);
        int result = merge(mappedLeft, mappedRight);
        int logitsAxis = result + (axis >= 0 && axis <= result ? 1 : 0);
        if (mappedLeft < 0 && !one(inputs.get(0).shape(), logitsAxis)) throw failure();
        if (mappedRight < 0 && !one(inputs.get(1).shape(), indexed ? result : logitsAxis)) throw failure();
        return result;
    }
}
