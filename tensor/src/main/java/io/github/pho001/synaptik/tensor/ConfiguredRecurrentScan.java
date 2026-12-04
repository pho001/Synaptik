package io.github.pho001.synaptik.tensor;

import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.Set;
import java.util.function.Supplier;

/**
 * Configurable recurrent cells composed with {@link Scan}. The fixed canonical kernels in
 * {@link RecurrentScan} remain available when custom gates, packing, or multi-direction layout are not needed.
 */
public final class ConfiguredRecurrentScan {
    private ConfiguredRecurrentScan() {}

    /** The input, state, and sequence result layout. Weight layouts are unaffected. */
    public enum Layout { TIME_MAJOR, BATCH_MAJOR }
    /** Bidirectional scans publish forward, then reverse, on the direction axis. */
    public enum Direction { FORWARD, REVERSE, BIDIRECTIONAL }
    /** The result ports to construct. */
    public enum Output { SEQUENCE, FINAL_HIDDEN, FINAL_CELL }
    /** Terminal policy for a row whose valid prefix is empty. */
    public enum EmptyPrefix { RETAIN_INITIAL, ZERO }
    /** Whether the GRU reset gate acts before or after the candidate's recurrent projection. */
    public enum ResetMode { BEFORE_LINEAR, AFTER_LINEAR }

    /** A direction's gate functions and cell-specific settings. */
    public sealed interface Cell permits Rnn, Gru, Lstm {}

    /** An RNN with one activation of the input and recurrent projections. */
    public record Rnn(RecurrentActivation activation) implements Cell {
        public Rnn { Objects.requireNonNull(activation, "activation"); }
    }

    /** A GRU with shared reset/update activation and a separate candidate activation. */
    public record Gru(RecurrentActivation gate, RecurrentActivation candidate, ResetMode resetMode) implements Cell {
        public Gru {
            Objects.requireNonNull(gate, "gate");
            Objects.requireNonNull(candidate, "candidate");
            Objects.requireNonNull(resetMode, "resetMode");
        }
    }

    /** An LSTM with gate, candidate, and cell-output activations; coupling sets forget to one minus input. */
    public record Lstm(RecurrentActivation gate, RecurrentActivation candidate, RecurrentActivation cellOutput,
                       boolean coupledInputForget) implements Cell {
        public Lstm {
            Objects.requireNonNull(gate, "gate");
            Objects.requireNonNull(candidate, "candidate");
            Objects.requireNonNull(cellOutput, "cellOutput");
        }
    }

    /**
     * Weights are [D,G*H,F] and [D,G*H,H]. Optional input and recurrent biases are each [D,G*H].
     * Gate order is reset/update/candidate for GRU and input/forget/candidate/output for LSTM.
     * Optional LSTM peepholes are [D,3*H], ordered input/forget/output. Omitted biases and peepholes add nothing.
     */
    public record Weights(Tensor input, Tensor recurrent, Tensor inputBias, Tensor recurrentBias, Tensor peepholes) {
        public Weights {
            Objects.requireNonNull(input, "input weights");
            Objects.requireNonNull(recurrent, "recurrent weights");
        }
    }

    /**
     * Packed recurrent weights and optional combined input/recurrent bias. Each permutation
     * lists the source gate for each canonical gate. A zero hidden width is inferred from
     * a static state or weight extent. The peephole permutation is used only with peepholes.
     */
    public record PackedWeights(Tensor input, Tensor recurrent, Tensor bias, Tensor peepholes, long hiddenWidth,
                                List<Integer> gates, List<Integer> peepholeGates) {
        public PackedWeights {
            Objects.requireNonNull(input, "input weights");
            Objects.requireNonNull(recurrent, "recurrent weights");
            if (hiddenWidth < 0) throw new IllegalArgumentException("Hidden width must not be negative");
            gates = List.copyOf(gates);
            peepholeGates = List.copyOf(peepholeGates);
        }
    }

    /**
     * Configuration in direction order. All directions use the same cell family. A nonnegative clip
     * limits gate and candidate preactivations; positive infinity disables clipping. The LSTM cell-output
     * activation receives the unclipped cell state.
     */
    public record Options(Layout layout, Direction direction, List<? extends Cell> cells, float clip,
                          Set<Output> outputs, EmptyPrefix emptyPrefix) {
        public Options {
            Objects.requireNonNull(layout, "layout");
            Objects.requireNonNull(direction, "direction");
            Objects.requireNonNull(emptyPrefix, "emptyPrefix");
            cells = List.copyOf(cells);
            outputs = Set.copyOf(outputs);
            if (cells.size() != (direction == Direction.BIDIRECTIONAL ? 2 : 1))
                throw new IllegalArgumentException("Expected one recurrent cell per direction");
            if (cells.size() == 2 && cells.getFirst().getClass() != cells.getLast().getClass())
                throw new IllegalArgumentException("Recurrent directions must use the same cell family");
            if (!(clip >= 0)) throw new IllegalArgumentException("Recurrent clip must be nonnegative");
            if (outputs.contains(Output.FINAL_CELL) && !(cells.getFirst() instanceof Lstm))
                throw new IllegalArgumentException("Only an LSTM has a final cell output");
        }

        /** Uses the native policy of retaining initial state for empty prefixes. */
        public Options(Layout layout, Direction direction, List<? extends Cell> cells, float clip, Set<Output> outputs) {
            this(layout, direction, cells, clip, outputs, EmptyPrefix.RETAIN_INITIAL);
        }
    }

    /** Sequence and terminal ports; unrequested ports are null. */
    public record Result(Tensor sequence, Tensor finalHidden, Tensor finalCell) {}

    /**
     * Builds the recurrence using input [T,B,F] or [B,T,F]; initial states are [D,B,H] or [B,D,H].
     * Sequence results are [T,D,B,H] or [B,T,D,H]; terminal results match initial-state layout.
     * All data tensors share one floating dtype, using FLOAT64 work for FLOAT64 and FLOAT32 otherwise.
     * H is inferred from a positive static state or weight extent. Initial states default to zero.
     * Optional INT64 valid lengths [B] default to T and are checked in [0,T] at execution. Inactive
     * emissions are zero. Reverse scans visit the same valid prefix in descending order and publish
     * emissions in original time order. GRU uses (1-update)*candidate + update*previous; in AFTER_LINEAR
     * mode the reset also scales the candidate's recurrent bias, unlike in BEFORE_LINEAR mode.
     *
     * @param input floating input sequence
     * @param validLengths nullable INT64 valid-prefix lengths
     * @param initialHidden nullable initial hidden value
     * @param initialCell nullable initial cell value, applicable only to an LSTM
     * @param weights packed weights and optional biases/peepholes
     * @param options layouts, cell definitions, and selected ports
     * @return requested lazy tensor expressions
     */
    public static Result apply(Tensor input, Tensor validLengths, Tensor initialHidden, Tensor initialCell,
                               Weights weights, Options options) {
        int gates = gates(options);
        long hidden = hiddenWidth(gates, weights.input(), weights.recurrent(), initialHidden, initialCell,
                weights.inputBias() == null ? weights.recurrentBias() : weights.inputBias(), gates, weights.peepholes());
        var geometry = new Geometry(input, options, hidden);
        var canonical = new Weights(geometry.inputWeights(weights.input()), geometry.recurrentWeights(weights.recurrent()),
                geometry.gateVector(weights.inputBias(), gates, "Input bias"),
                geometry.gateVector(weights.recurrentBias(), gates, "Recurrent bias"),
                geometry.gateVector(weights.peepholes(), 3, "Peepholes"));
        return applyChecked(input, validLengths, initialHidden, initialCell, canonical, options, geometry);
    }

    /** Applies the same recurrence to combined bias and explicitly ordered packed gates. */
    public static Result applyPacked(Tensor input, Tensor validLengths, Tensor initialHidden, Tensor initialCell,
                                     PackedWeights weights, Options options) {
        int gates = gates(options);
        var order = checkedOrder(weights.gates(), gates);
        long hidden = weights.hiddenWidth() != 0 ? weights.hiddenWidth()
                : hiddenWidth(gates, weights.input(), weights.recurrent(), initialHidden, initialCell, weights.bias(), 2 * gates, weights.peepholes());
        var geometry = new Geometry(input, options, hidden);
        var w = reorder(geometry.inputWeights(weights.input()), hidden, order);
        var r = reorder(geometry.recurrentWeights(weights.recurrent()), hidden, order);
        var bias = geometry.gateVector(weights.bias(), 2 * gates, "Combined bias");
        long width = Math.multiplyExact(hidden, gates);
        var b = bias == null ? null : reorder(bias.sliceAxis(1, 0, width), hidden, order);
        var rb = bias == null ? null : reorder(bias.sliceAxis(1, width, Math.multiplyExact(2, width)), hidden, order);
        var p = geometry.gateVector(weights.peepholes(), 3, "Peepholes");
        if (p != null) p = reorder(p, hidden, checkedOrder(weights.peepholeGates(), 3));
        var canonical = new Weights(w, r, b, rb, p);
        return applyChecked(input, validLengths, initialHidden, initialCell, canonical, options, geometry);
    }

    private static Result applyChecked(Tensor input, Tensor validLengths, Tensor initialHidden, Tensor initialCell,
                                       Weights weights, Options options, Geometry geometry) {
        boolean lstm = options.cells().getFirst() instanceof Lstm;
        if (!lstm && (initialCell != null || weights.peepholes() != null))
            throw new IllegalArgumentException("Initial cell and peepholes require an LSTM");
        var h = geometry.initial(initialHidden, "Initial hidden");
        var c = geometry.initial(initialCell, "Initial cell");
        var lengths = geometry.bind(validLengths, DataType.INT64, Shape.ofDimensions(geometry.batch),
                "Valid lengths", () -> geometry.batchExtent.expandDims(0));
        return geometry.guard(run(input, lengths, h, c, weights, options, geometry, lstm));
    }

    private static Result run(Tensor input, Tensor validLengths, Tensor initialHidden, Tensor initialCell,
                              Weights weights, Options options, Geometry geometry, boolean lstm) {
        var type = geometry.type;
        var time = geometry.time;
        var batch = geometry.batch;
        var features = geometry.features;
        var dirs = geometry.dirs;
        var width = geometry.width;
        var hidden = width.size();
        int directions = Math.toIntExact(dirs.size());
        boolean batchMajor = geometry.batchMajor;
        var state = Shape.ofDimensions(dirs, batch, width);

        var outputs = options.outputs();
        if (outputs.isEmpty()) return new Result(null, null, null);
        boolean emit = outputs.contains(Output.SEQUENCE), finalH = outputs.contains(Output.FINAL_HIDDEN),
                finalC = outputs.contains(Output.FINAL_CELL);
        if (batchMajor) input = input.permute(1, 0, 2);
        boolean empty = isZero(time) || isZero(batch);
        boolean zeroTerminal = options.emptyPrefix() == EmptyPrefix.ZERO;
        var work = type == DataType.FLOAT64 ? type : DataType.FLOAT32;
        boolean selectTerminal = (finalH || finalC) && (zeroTerminal || work != type);
        Tensor lengths = null, nonempty = null;
        if (validLengths != null) {
            lengths = checkedLengths(validLengths, timeExtent(input, time)).expandDims(1);
            if (empty || selectTerminal) nonempty = lengths.greaterThan(Tensor.scalar(ScalarValue.int64(0)));
        } else if (selectTerminal && time.isDynamic()) {
            nonempty = timeExtent(input, time).greaterThan(Tensor.scalar(ScalarValue.int64(0)));
        }

        var zero = Tensor.scalar(ScalarValue.zero(type));
        if (initialHidden != null && batchMajor) initialHidden = initialHidden.permute(1, 0, 2);
        if (initialCell != null && batchMajor) initialCell = initialCell.permute(1, 0, 2);
        if (empty) {
            // Keep the range check reachable from every requested result even when no cell executes.
            var emptyZero = nonempty == null ? zero : nonempty.cast(type);
            var y = emit ? emptyZero.expand(Shape.ofDimensions(time, dirs, batch, width)) : null;
            return format(y, finalH ? emptyState(initialHidden, state, zeroTerminal, nonempty, emptyZero, zero) : null,
                    finalC ? emptyState(initialCell, state, zeroTerminal, nonempty, emptyZero, zero) : null, batchMajor);
        }

        if (initialHidden == null) initialHidden = Tensor.full(state, ScalarValue.zero(type));
        if (lstm && initialCell == null) initialCell = Tensor.full(state, ScalarValue.zero(type));
        var x = cast(input, work);
        var w = cast(weights.input(), work);
        var r = cast(weights.recurrent(), work);
        var wb = cast(weights.inputBias(), work);
        var rb = cast(weights.recurrentBias(), work);
        var p = cast(weights.peepholes(), work);
        var h = cast(initialHidden, work);
        var c = cast(initialCell, work);
        var coordinates = lengths == null ? null : Tensor.iota(Shape.ofDimensions(time), 0, DataType.INT64);
        var sequences = emit ? new Tensor[directions] : null;
        var lastH = finalH ? new Tensor[directions] : null;
        var lastC = finalC ? new Tensor[directions] : null;
        boolean project = features.isDynamic();
        if (project && lengths != null) {
            // Preprojection is outside the scan for a symbolic contraction width. Sanitize padding
            // before that contraction, so the shared-weight adjoint never multiplies padding NaNs by zero.
            var active = coordinates.expandDims(1).expandDims(2).lessThan(lengths.expandDims(0));
            x = Tensor.where(active, x, Tensor.scalar(ScalarValue.zero(work)));
        }
        for (int d = 0; d < directions; d++) {
            boolean reverse = options.direction() == Direction.REVERSE || d == 1;
            var step = scan(options.cells().get(d), hidden, options.clip(), x, w.select(0, d).permute(1, 0),
                    r.select(0, d).permute(1, 0), select(wb, d), select(rb, d), select(p, d), h.select(0, d),
                    select(c, d), lengths, coordinates, reverse, emit, project);
            if (emit) sequences[d] = step.outputs().getFirst().expandDims(1);
            if (finalH) lastH[d] = step.finalCarry().getFirst().expandDims(0);
            if (finalC) lastC[d] = step.finalCarry().getLast().expandDims(0);
        }
        return format(emit ? cast(join(1, sequences), type) : null,
                finalH ? terminal(join(0, lastH), initialHidden, nonempty, zeroTerminal, zero, type) : null,
                finalC ? terminal(join(0, lastC), initialCell, nonempty, zeroTerminal, zero, type) : null, batchMajor);
    }

    private static ScanResult scan(Cell cell, long hidden, float clip, Tensor x, Tensor w, Tensor r,
                                   Tensor wb, Tensor rb, Tensor peepholes, Tensor initialH, Tensor initialC,
                                   Tensor lengths, Tensor coordinates, boolean reverse, boolean emit, boolean project) {
        var invariants = new Invariants();
        boolean resetBefore = cell instanceof Gru gru && gru.resetMode() == ResetMode.BEFORE_LINEAR;
        var recurrent = invariants.bind(resetBefore ? r.sliceAxis(1, 0, 2 * hidden) : r);
        var candidateWeights = resetBefore ? invariants.bind(r.sliceAxis(1, 2 * hidden, 3 * hidden)) : null;
        if (!(cell instanceof Gru) || resetBefore) {
            wb = wb == null ? rb : rb == null ? wb : wb.add(rb);
            rb = null;
        }
        var inputBias = invariants.bind(wb);
        var recurrentBias = invariants.bind(rb);
        var p = invariants.bind(peepholes);
        // A scan body can carry a symbolic batch axis but not a second symbolic contraction axis.
        if (project) x = x.matmul(w);
        var shape = x.descriptor().shape();
        var work = x.descriptor().dataType();
        var step = Tensor.input(work, Shape.ofDimensions(shape.dimension(1), shape.dimension(2)));
        var h = Tensor.input(initialH.descriptor());
        var c = initialC == null ? null : Tensor.input(initialC.descriptor());
        var zero = Tensor.scalar(ScalarValue.zero(work));
        Tensor active = null, index = null;
        if (lengths != null) {
            index = Tensor.input(DataType.INT64, Shape.scalar());
            active = index.lessThan(invariants.bind(lengths));
        }
        var currentH = active == null ? h : Tensor.where(active, h, zero);
        var currentC = active == null || c == null ? c : Tensor.where(active, c, zero);
        var projected = project ? step : (active == null ? step : Tensor.where(active, step, zero)).matmul(invariants.bind(w));
        if (inputBias != null) projected = projected.add(inputBias);
        var recurrence = currentH.matmul(recurrent);
        if (recurrentBias != null) recurrence = recurrence.add(recurrentBias);
        var next = new Step(hidden, clip, work).update(cell, projected, recurrence, currentH, currentC, candidateWeights, p);
        var emission = next.getFirst();
        if (active != null) {
            if (emit) emission = Tensor.where(active, emission, zero);
            var nextH = Tensor.where(active, next.getFirst(), h);
            next = c == null ? List.of(nextH) : List.of(nextH, Tensor.where(active, next.getLast(), c));
        }
        var inputs = lengths == null ? List.of(x) : List.of(x, coordinates);
        var stepFormals = index == null ? List.of(step) : List.of(step, index);
        var carry = c == null ? List.of(h) : List.of(h, c);
        var initial = c == null ? List.of(initialH) : List.of(initialH, initialC);
        var body = new ScanBody(carry, stepFormals, invariants.formals, next, emit ? List.of(emission) : List.of());
        // Physical coordinates keep the same prefix mask in either traversal direction.
        return Scan.apply(initial, inputs, invariants.values, body, reverse);
    }

    private static final class Invariants {
        private final List<Tensor> values = new ArrayList<>();
        private final List<Tensor> formals = new ArrayList<>();

        Tensor bind(Tensor value) {
            if (value == null) return null;
            var formal = Tensor.input(value.descriptor());
            values.add(value);
            formals.add(formal);
            return formal;
        }
    }

    private record Step(long hidden, Tensor lower, Tensor upper, ScalarValue one) {
        Step(long hidden, float clip, DataType type) {
            this(hidden, Float.isFinite(clip) ? bound(type, -clip) : null,
                    Float.isFinite(clip) ? bound(type, clip) : null, ScalarValue.one(type));
        }

        List<Tensor> update(Cell cell, Tensor x, Tensor r, Tensor h, Tensor c, Tensor candidateWeights, Tensor p) {
            return switch (cell) {
                case Rnn rnn -> List.of(activate(rnn.activation(), x.add(r)));
                case Gru gru -> List.of(gru(gru, x, r, h, candidateWeights));
                case Lstm lstm -> lstm(lstm, x.add(r), c, p);
            };
        }

        private Tensor gru(Gru cell, Tensor x, Tensor r, Tensor h, Tensor candidateWeights) {
            var gates = x.sliceAxis(1, 0, 2 * hidden).add(candidateWeights == null ? r.sliceAxis(1, 0, 2 * hidden) : r);
            var reset = activate(cell.gate(), gate(gates, 0));
            var update = activate(cell.gate(), gate(gates, 1));
            var candidate = candidateWeights == null ? reset.mul(gate(r, 2)) : reset.mul(h).matmul(candidateWeights);
            var value = activate(cell.candidate(), gate(x, 2).add(candidate));
            return Tensor.scalar(one).sub(update).mul(value).add(update.mul(h));
        }

        private List<Tensor> lstm(Lstm cell, Tensor z, Tensor c, Tensor p) {
            var i = activate(cell.gate(), peephole(gate(z, 0), c, p, 0));
            var f = cell.coupledInputForget() ? Tensor.scalar(one).sub(i) : activate(cell.gate(), peephole(gate(z, 1), c, p, 1));
            var nextC = f.mul(c).add(i.mul(activate(cell.candidate(), gate(z, 2))));
            var o = activate(cell.gate(), peephole(gate(z, 3), nextC, p, 2));
            return List.of(o.mul(cell.cellOutput().apply(nextC)), nextC);
        }

        private Tensor activate(RecurrentActivation activation, Tensor x) {
            return activation.apply(lower == null ? x : x.maximum(lower).minimum(upper));
        }

        private Tensor gate(Tensor x, int position) {
            return x.sliceAxis(1, position * hidden, (position + 1) * hidden);
        }

        private Tensor peephole(Tensor gate, Tensor state, Tensor p, int position) {
            return p == null ? gate : gate.add(state.mul(p.sliceAxis(0, position * hidden, (position + 1) * hidden)));
        }

        private static Tensor bound(DataType type, float value) {
            return Tensor.scalar(type == DataType.FLOAT64 ? ScalarValue.float64(value) : ScalarValue.float32(value));
        }
    }

    private static Tensor timeExtent(Tensor input, Dimension time) {
        return time instanceof StaticDimension fixed ? Tensor.scalar(ScalarValue.int64(fixed.size()))
                : RuntimeShapeOps.shape(input, 0, 1).squeeze(0);
    }

    private static Tensor checkedLengths(Tensor lengths, Tensor maximum) {
        var invalid = lengths.lessThan(Tensor.scalar(ScalarValue.int64(0))).logicalOr(lengths.greaterThan(maximum));
        // A checked Gather preserves the range guard in ordinary graph capture and export.
        var zero = Tensor.full(Shape.of(1), ScalarValue.int64(0));
        return lengths.add(zero.gather(invalid.cast(DataType.INT64), 0));
    }

    private static Result format(Tensor sequence, Tensor hidden, Tensor cell, boolean batchMajor) {
        if (!batchMajor) return new Result(sequence, hidden, cell);
        return new Result(sequence == null ? null : sequence.permute(2, 0, 1, 3),
                hidden == null ? null : hidden.permute(1, 0, 2), cell == null ? null : cell.permute(1, 0, 2));
    }

    private static Tensor terminal(Tensor value, Tensor initial, Tensor nonempty, boolean zeroTerminal, Tensor zero, DataType type) {
        value = cast(value, type);
        return nonempty == null ? value : Tensor.where(nonempty, value, zeroTerminal ? zero : initial);
    }

    private static Tensor emptyState(Tensor initial, Shape shape, boolean zeroTerminal,
                                     Tensor nonempty, Tensor emptyZero, Tensor zero) {
        if (zeroTerminal || initial == null) return emptyZero.expand(shape);
        return nonempty == null ? initial : Tensor.where(nonempty, zero, initial);
    }

    private static Tensor cast(Tensor value, DataType type) {
        return value == null || value.descriptor().dataType() == type ? value : value.cast(type);
    }

    private static Tensor select(Tensor value, int direction) {
        return value == null ? null : value.select(0, direction);
    }

    private static Tensor join(int axis, Tensor[] values) {
        return values.length == 1 ? values[0] : Tensor.concat(axis, values);
    }

    private static boolean isZero(Dimension dimension) {
        return dimension.staticSize().orElse(-1) == 0;
    }

    private static int gates(Options options) {
        return switch (options.cells().getFirst()) {
            case Rnn ignored -> 1;
            case Gru ignored -> 3;
            case Lstm ignored -> 4;
        };
    }

    private static long hiddenWidth(int gates, Tensor w, Tensor r, Tensor h, Tensor c, Tensor bias, int biasGroups, Tensor p) {
        long width = hiddenExtent(r, 3, 2, 1);
        if (width == 0) width = hiddenExtent(r, 3, 1, gates);
        if (width == 0) width = hiddenExtent(w, 3, 1, gates);
        if (width == 0) width = hiddenExtent(h, 3, 2, 1);
        if (width == 0) width = hiddenExtent(c, 3, 2, 1);
        if (width == 0) width = hiddenExtent(bias, 2, 1, biasGroups);
        if (width == 0) width = hiddenExtent(p, 2, 1, 3);
        if (width <= 0) throw new IllegalArgumentException("Recurrent hidden width must be positive and declared or inferable");
        return width;
    }

    private static long hiddenExtent(Tensor tensor, int rank, int axis, int groups) {
        if (tensor == null) return 0;
        var shape = tensor.descriptor().shape();
        if (!shape.isRanked() || shape.rank() != rank) return 0;
        var extent = shape.dimension(axis).staticSize().orElse(0);
        return extent % groups == 0 ? extent / groups : 0;
    }

    private static List<Integer> checkedOrder(List<Integer> order, int count) {
        if (order.size() != count) throw new IllegalArgumentException("Wrong number of packed gates");
        int seen = 0;
        for (int index : order) {
            if (index < 0 || index >= count || (seen & (1 << index)) != 0)
                throw new IllegalArgumentException("Packed gates must be a permutation");
            seen |= 1 << index;
        }
        return order;
    }

    private static Tensor reorder(Tensor value, long width, List<Integer> order) {
        boolean identity = true;
        for (int i = 0; i < order.size(); i++) if (order.get(i) != i) {
            identity = false;
            break;
        }
        if (identity) return value;
        var gates = new Tensor[order.size()];
        for (int i = 0; i < gates.length; i++) {
            int source = order.get(i);
            gates[i] = value.sliceAxis(1, source * width, (source + 1) * width);
        }
        return Tensor.concat(1, gates);
    }

    private static Tensor integer(long value) { return Tensor.scalar(ScalarValue.int64(value)); }

    private static final class Geometry {
        private final DataType type;
        private final Dimension time, batch, features;
        private final StaticDimension dirs, width, packed;
        private final boolean batchMajor;
        private final Tensor batchExtent, featureExtent;
        private Tensor invalid;

        Geometry(Tensor input, Options options, long hidden) {
            var descriptor = input.descriptor();
            type = descriptor.dataType();
            var shape = descriptor.shape();
            if (descriptor.hasLogicalFormat() || !type.isFloating() || !shape.isRanked() || shape.rank() != 3)
                throw new IllegalArgumentException("Recurrent input must be an ordinary floating rank-3 tensor");
            batchMajor = options.layout() == Layout.BATCH_MAJOR;
            int batchAxis = batchMajor ? 0 : 1;
            batch = shape.dimension(batchAxis);
            time = shape.dimension(1 - batchAxis);
            features = shape.dimension(2);
            dirs = new StaticDimension(options.cells().size());
            width = new StaticDimension(hidden);
            packed = new StaticDimension(Math.multiplyExact(gates(options), hidden));
            batchExtent = RuntimeShapeOps.extent(input, batchAxis);
            featureExtent = RuntimeShapeOps.extent(input, 2);
        }

        Tensor inputWeights(Tensor value) {
            return bind(value, type, Shape.ofDimensions(dirs, packed, features), "Input weights",
                    () -> Tensor.stack(0, integer(dirs.size()), integer(packed.size()), featureExtent));
        }

        Tensor recurrentWeights(Tensor value) {
            return bind(value, type, Shape.ofDimensions(dirs, packed, width), "Recurrent weights",
                    () -> Tensor.stack(0, integer(dirs.size()), integer(packed.size()), integer(width.size())));
        }

        Tensor gateVector(Tensor value, int gates, String role) {
            if (value == null) return null;
            long length = Math.multiplyExact(gates, width.size());
            return bind(value, type, Shape.of(dirs.size(), length), role,
                    () -> Tensor.stack(0, integer(dirs.size()), integer(length)));
        }

        Tensor initial(Tensor value, String role) {
            if (value == null) return null;
            var shape = batchMajor ? Shape.ofDimensions(batch, dirs, width) : Shape.ofDimensions(dirs, batch, width);
            return bind(value, type, shape, role, () -> {
                var directions = integer(dirs.size());
                return batchMajor ? Tensor.stack(0, batchExtent, directions, integer(width.size()))
                        : Tensor.stack(0, directions, batchExtent, integer(width.size()));
            });
        }

        Tensor bind(Tensor operand, DataType dtype, Shape expected, String role, Supplier<Tensor> sizes) {
            if (operand == null) return null;
            var descriptor = operand.descriptor();
            var actual = descriptor.shape();
            var message = role + " must have dtype " + dtype + " and shape " + expected;
            if (descriptor.hasLogicalFormat() || descriptor.dataType() != dtype || !actual.isRanked() || actual.rank() != expected.rank())
                throw new IllegalArgumentException(message);
            if (actual.equals(expected)) return operand;
            for (int axis = 0; axis < expected.rank(); axis++) {
                var from = actual.dimension(axis);
                var to = expected.dimension(axis);
                if (from.isStatic() && to.isStatic() && !from.equals(to)) throw new IllegalArgumentException(message);
            }
            var extents = sizes.get();
            var mismatch = RuntimeShapeOps.shape(operand).notEqualTo(extents).any();
            invalid = invalid == null ? mismatch : invalid.logicalOr(mismatch);
            return RuntimeShapeOps.reshape(operand, extents, true, expected);
        }

        Result guard(Result result) {
            if (invalid == null) return result;
            var checked = Tensor.full(Shape.of(1), ScalarValue.int64(0)).gather(invalid.cast(DataType.INT64), 0);
            return new Result(checked(result.sequence(), checked), checked(result.finalHidden(), checked), checked(result.finalCell(), checked));
        }

        private static Tensor checked(Tensor output, Tensor zero) {
            return output == null ? null
                    : RuntimeShapeOps.reshape(output, RuntimeShapeOps.shape(output).add(zero), true, output.descriptor().shape());
        }
    }
}
