package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.*;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.internal.GruCell;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.RecurrentDirection;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.*;
import io.github.pho001.synaptik.tensor.autograd.StructuredVjpRules.ActivityBuilder;

/** One differentiable working trajectory and one row-aware pullback for all live recurrent outputs. */
final class RecurrentVjpRules {
    private RecurrentVjpRules() {}

    static List<Tensor> single(Operation operation, List<Tensor> inputs, List<Tensor> outputs,
                               int selected, Tensor gradient) {
        Tensor[] seeds = new Tensor[outputs.size()]; seeds[selected] = gradient;
        var context = new VjpContext();
        return apply(operation, inputs, outputs, Arrays.asList(seeds), context).stream()
                .map(value -> value == null ? null : context.bind(value)).toList();
    }

    static List<Tensor> apply(Operation operation, List<Tensor> inputs, List<Tensor> outputs,
                              List<Tensor> seeds, VjpContext context) {
        boolean lstm = operation instanceof StructuredOperation.Lstm;
        boolean gru = operation instanceof StructuredOperation.Gru;
        RecurrentDirection direction = switch (operation) {
            case StructuredOperation.Rnn r -> r.direction();
            case StructuredOperation.Gru r -> r.direction();
            case StructuredOperation.Lstm r -> r.direction();
            default -> throw new IllegalArgumentException("not a recurrent operation");
        };
        int states = lstm ? 2 : 1, weight = lstm ? 4 : 3;
        DataType storage = inputs.getFirst().descriptor().dataType();
        DataType work = storage == DataType.FLOAT64 ? storage : DataType.FLOAT32;
        var values = new ArrayList<Tensor>(inputs.size());
        for (int i = 0; i < inputs.size(); i++) {
            Tensor value = inputs.get(i);
            // Each positional role remains distinct when actual tensors are tied.
            values.add(i == 1 ? value : cast(value.reshape(value.descriptor().shape()), work));
        }
        Tensor x = values.getFirst(), lengths = values.get(1), wi = values.get(weight), u = values.get(weight + 1);
        long time = size(x, 0), batch = size(x, 1), features = size(x, 2), width = size(values.get(2), 1);
        long rows = Math.multiplyExact(time, batch), packed = size(wi, 0);
        Tensor valid = Tensor.iota(Shape.of(time, batch), 0, DataType.INT64)
                .lessThan(lengths.reshape(1, batch).expand(Shape.of(time, batch)));
        Tensor safeX = Tensor.where(valid.expandDims(2), x, zero(x));
        Tensor projected = safeX.reshape(rows, features).matmul(wi.transpose()).reshape(time, batch, packed);
        if (values.size() > weight + 2) projected = projected.add(values.get(weight + 2));
        Forward forward = forward(values, projected, states, gru, lstm, direction, width);
        Tensor untouched = lengths.equalTo(Tensor.scalar(ScalarValue.int64(0))).expandDims(1);
        var publicValues = new ArrayList<Tensor>();
        publicValues.add(cast(forward.scan().outputs().getFirst(), storage));
        for (int i = 0; i < states; i++) publicValues.add(Tensor.where(untouched, inputs.get(2 + i),
                cast(forward.scan().finalCarry().get(i), storage)));
        context.primal(outputs, publicValues, forward.producer().outputs());

        var activity = new ActivityBuilder();
        activity.channelCount = states;
        activity.emissionSeed = seeds.getFirst() != null;
        var carry = new ArrayList<Tensor>(); var initial = new ArrayList<Tensor>();
        for (int i = 0; i < states; i++) {
            Tensor channel = Tensor.input(values.get(2 + i).descriptor());
            carry.add(channel); activity.seed(channel, i);
            initial.add(seeds.get(1 + i) == null ? zero(channel) : cast(seeds.get(1 + i), work));
            activity.initialPresence.add(seeds.get(1 + i) != null);
        }
        var steps = new ArrayList<Tensor>(); var sequences = new ArrayList<Tensor>();
        Tensor previous = step(forward.history(forward.previous()), steps, sequences);
        Tensor hidden = step(forward.scan().outputs().getFirst(), steps, sequences);
        var adjoints = new IdentityHashMap<Tensor, Tensor>();
        activity.accumulate(adjoints, hidden, carry.getFirst());
        if (seeds.getFirst() != null) {
            Tensor incoming = step(cast(seeds.getFirst(), work), steps, sequences);
            activity.seed(incoming, states); activity.accumulate(adjoints, hidden, incoming);
        }
        Tensor gh = adjoints.get(hidden), one = number(work, 1);
        Tensor invariant = Tensor.input(u.descriptor());
        Tensor dxp, dhp, dh, dc = null;
        if (!gru && !lstm) {
            dxp = gh.mul(one.sub(hidden.mul(hidden)));
            activity.mark(dxp, activity.scope(gh));
            dhp = dxp; dh = dxp.matmul(invariant);
            activity.mark(dh, activity.scope(dxp));
        } else if (gru) {
            Tensor reset = step(forward.history(forward.gates().get(0)), steps, sequences);
            Tensor update = step(forward.history(forward.gates().get(1)), steps, sequences);
            Tensor candidate = step(forward.history(forward.gates().get(2)), steps, sequences);
            Tensor hiddenCandidate = step(forward.history(forward.hiddenCandidate()), steps, sequences);
            Tensor dn = gh.mul(one.sub(update)).mul(one.sub(candidate.mul(candidate)));
            Tensor dz = gh.mul(previous.sub(candidate)).mul(update).mul(one.sub(update));
            Tensor dr = dn.mul(hiddenCandidate).mul(reset).mul(one.sub(reset));
            dxp = Tensor.concat(1, dr, dz, dn);
            dhp = Tensor.concat(1, dr, dz, dn.mul(reset));
            activity.mark(dxp, activity.scope(gh)); activity.mark(dhp, activity.scope(gh));
            dh = dhp.matmul(invariant).add(gh.mul(update));
            activity.mark(dh, activity.scope(gh));
        } else {
            Tensor cell = step(forward.history(forward.cell()), steps, sequences);
            Tensor previousCell = step(forward.history(forward.previousCell()), steps, sequences);
            var gates = new ArrayList<Tensor>();
            for (Tensor gate : forward.gates()) gates.add(step(forward.history(gate), steps, sequences));
            Tensor i = gates.get(0), f = gates.get(1), g = gates.get(2), o = gates.get(3);
            Tensor tanhCell = cell.tanh();
            Tensor fromHidden = gh.mul(o).mul(one.sub(tanhCell.mul(tanhCell)));
            activity.mark(fromHidden, activity.scope(gh));
            activity.accumulate(adjoints, cell, carry.get(1)); activity.accumulate(adjoints, cell, fromHidden);
            Tensor gc = adjoints.get(cell);
            Tensor di = gc.mul(g).mul(i).mul(one.sub(i));
            Tensor df = gc.mul(previousCell).mul(f).mul(one.sub(f));
            Tensor dg = gc.mul(i).mul(one.sub(g.mul(g)));
            Tensor dO = gh.mul(tanhCell).mul(o).mul(one.sub(o));
            activity.mark(di, activity.scope(gc)); activity.mark(df, activity.scope(gc));
            activity.mark(dg, activity.scope(gc)); activity.mark(dO, activity.scope(gh));
            dxp = Tensor.concat(1, di, df, dg, dO);
            BitSet scope = (BitSet) activity.scope(gc).clone(); scope.or(activity.scope(gh));
            activity.mark(dxp, scope);
            dhp = dxp; dh = dhp.matmul(invariant); dc = gc.mul(f);
            activity.mark(dh, scope); activity.mark(dc, activity.scope(gc));
        }
        var next = new ArrayList<Tensor>(); next.add(dh); if (lstm) next.add(dc);
        var emissions = new ArrayList<Tensor>(); emissions.add(dxp); if (gru) emissions.add(dhp);
        var body = new ScanBody(carry, steps, List.of(invariant), next, emissions, activity.finish(next, emissions));
        var reverse = Scan.apply(initial, sequences, List.of(u), lengths, states,
                Collections.nCopies(sequences.size(), OptionalInt.of(0)), body,
                direction != RecurrentDirection.REVERSE);
        Tensor inputDelta = reverse.outputs().getFirst();
        Tensor hiddenDelta = gru ? reverse.outputs().get(1) : inputDelta;
        Tensor[] result = new Tensor[inputs.size()];
        Tensor gx = inputDelta.reshape(rows, packed).matmul(wi).reshape(x.descriptor().shape());
        result[0] = cast(Tensor.where(valid.expandDims(2), gx, zero(gx)), storage);
        for (int i = 0; i < states; i++) result[2 + i] = cast(reverse.finalCarry().get(i), storage);
        result[weight] = cast(inputDelta.reshape(rows, packed).transpose().matmul(safeX.reshape(rows, features)), storage);
        Tensor previousHistory = forward.history(forward.previous());
        result[weight + 1] = cast(hiddenDelta.reshape(rows, packed).transpose()
                .matmul(previousHistory.reshape(rows, width)), storage);
        if (result.length > weight + 2) result[weight + 2] = cast(inputDelta.sum(new int[]{0, 1}, false), storage);
        return Arrays.asList(result);
    }

    private record Forward(ScanBody body, ScanResult scan, Tensor previous, Tensor previousCell,
                           Tensor cell, List<Tensor> gates, Tensor hiddenCandidate) {
        TensorProducer producer() { return scan.finalCarry().getFirst().provenance().orElseThrow().producer(); }
        Tensor history(Tensor value) {
            int position = body.retainedValues().indexOf(value);
            if (position < 0) throw new IllegalStateException("missing recurrent row residual");
            return producer().output(body.carry().size() + body.emissions().size() + position);
        }
    }

    private static Forward forward(List<Tensor> values, Tensor projected, int states, boolean gru,
                                   boolean lstm, RecurrentDirection direction, long width) {
        var initial = new ArrayList<Tensor>(); var carry = new ArrayList<Tensor>();
        for (int i = 0; i < states; i++) { initial.add(values.get(2 + i)); carry.add(Tensor.input(initial.get(i).descriptor())); }
        Tensor step = Tensor.input(projected.descriptor().dataType(),
                Shape.of(size(projected, 1), size(projected, 2)));
        Tensor ut = values.get(lstm ? 5 : 4).transpose();
        Tensor invariant = Tensor.input(ut.descriptor()), previous = carry.getFirst();
        Tensor hp = previous.matmul(invariant);
        Tensor hidden, cell = null, hiddenCandidate = null;
        var gates = new ArrayList<Tensor>();
        if (!gru && !lstm) hidden = step.add(hp).tanh();
        else if (gru) {
            var frame = GruCell.evaluate(previous, step, hp, width);
            hiddenCandidate = frame.recurrentCandidate();
            hidden = frame.hidden();
            gates.addAll(List.of(frame.reset(), frame.update(), frame.candidate()));
        } else {
            Tensor i = part(step, 0, width).add(part(hp, 0, width)).sigmoid();
            Tensor f = part(step, 1, width).add(part(hp, 1, width)).sigmoid();
            Tensor g = part(step, 2, width).add(part(hp, 2, width)).tanh();
            Tensor o = part(step, 3, width).add(part(hp, 3, width)).sigmoid();
            cell = f.mul(carry.get(1)).add(i.mul(g)); hidden = o.mul(cell.tanh());
            gates.addAll(List.of(i, f, g, o));
        }
        var next = new ArrayList<Tensor>(); next.add(hidden); if (lstm) next.add(cell);
        var body = new ScanBody(carry, List.of(step), List.of(invariant), next, List.of(hidden));
        var scan = Scan.apply(initial, List.of(projected), List.of(ut), values.get(1), states,
                List.of(OptionalInt.of(0)), body, direction == RecurrentDirection.REVERSE);
        return new Forward(body, scan, previous, lstm ? carry.get(1) : null, cell, List.copyOf(gates), hiddenCandidate);
    }

    private static Tensor step(Tensor sequence, List<Tensor> steps, List<Tensor> sequences) {
        Tensor formal = Tensor.input(sequence.descriptor().dataType(),
                Shape.ofDimensions(sequence.descriptor().shape().dimensions().subList(1,
                        sequence.descriptor().shape().rank()).toArray(io.github.pho001.synaptik.tensor.shape.Dimension[]::new)));
        steps.add(formal); sequences.add(sequence); return formal;
    }
    private static Tensor part(Tensor value, int gate, long width) {
        return value.slice(new long[]{gate * width}, new long[]{(gate + 1L) * width}, new int[]{1}, new long[]{1});
    }
    private static Tensor cast(Tensor value, DataType type) { return value.descriptor().dataType() == type ? value : value.cast(type); }
    private static Tensor zero(Tensor value) { return Tensor.full(value.descriptor().shape(), ScalarValue.zero(value.descriptor().dataType())); }
    private static Tensor number(DataType type, double value) { return Tensor.scalar(type == DataType.FLOAT64 ? ScalarValue.float64(value) : ScalarValue.float32((float) value)); }
    private static long size(Tensor value, int axis) { return ((StaticDimension) value.descriptor().shape().dimension(axis)).size(); }
}
