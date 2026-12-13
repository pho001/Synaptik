package io.github.pho001.synaptik.examples.docs;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.layers.control.Merging;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.GraphRngState;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.xla.XlaBackend;
import java.lang.foreign.ValueLayout;
import java.util.Arrays;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;

/** Initialized branching snippets and real XLA CPU value, gradient and explicit-state proofs. */
public final class BranchCompositionExamples {
    private BranchCompositionExamples() {}

    public static Merging.Branch mergingBranch() {
        // @start region="mergingBranch"
        Model identity = Model.builder().input(DataType.FLOAT32, 2).identity().build(); // F32[2] -> F32[2]
        Merging.Branch branch = new Merging.Branch("skip", identity);
        // A branch names one use, not a copy of the model or its parameter storage.
        // @end region="mergingBranch"
        return branch;
    }

    public static Model mergingConcat() {
        // @start region="mergingConcat"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        Model identity = Model.define(PrecisionPolicy.FLOAT32, List.of(input),
                new StateSchema(List.of()), Map.of(),
                (values, state, mode) -> ForwardResult.of(values.getFirst()));
        Model twice = Model.define(PrecisionPolicy.FLOAT32, List.of(input),
                new StateSchema(List.of()), Map.of(),
                (values, state, mode) -> ForwardResult.of(values.getFirst().mul(ScalarValue.float32(2))));
        Model joined = Merging.concat("joined", 0, List.of(
                new Merging.Branch("skip", identity), new Merging.Branch("twice", twice)));
        Tensor x = Tensor.full(Shape.of(2), ScalarValue.float32(2));
        Tensor y = joined.forward(x); // F32[4] = [2,2,4,4] when executed
        // @end region="mergingConcat"
        return joined;
    }

    public static Model mergingStack() {
        // @start region="mergingStack"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        Model identity = Model.define(PrecisionPolicy.FLOAT32, List.of(input),
                new StateSchema(List.of()), Map.of(),
                (values, state, mode) -> ForwardResult.of(values.getFirst()));
        Model twice = Model.define(PrecisionPolicy.FLOAT32, List.of(input),
                new StateSchema(List.of()), Map.of(),
                (values, state, mode) -> ForwardResult.of(values.getFirst().mul(ScalarValue.float32(2))));
        Model stacked = Merging.stack("stacked", 0, List.of(
                new Merging.Branch("skip", identity), new Merging.Branch("twice", twice)));
        Tensor x = Tensor.full(Shape.of(2), ScalarValue.float32(2));
        Tensor y = stacked.forward(x); // F32[2,2] = [[2,2],[4,4]] when executed
        // @end region="mergingStack"
        return stacked;
    }

    public static Model mergingAdd() {
        // @start region="mergingAdd"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        Tensor gain = Tensor.input(input);
        StateEntry parameter = new StateEntry("gain", StateRole.PARAMETER, input);
        Model scaled = Model.define(PrecisionPolicy.FLOAT32, List.of(input),
                new StateSchema(List.of(parameter)), Map.of("gain", gain),
                Map.of("gain", new Model.Initialization(Initializers.ones(), 0)),
                (values, state, mode) -> ForwardResult.of(values.getFirst().mul(state.get("gain"))));
        Model added = Merging.add("added", List.of(
                new Merging.Branch("first", scaled), new Merging.Branch("second", scaled)));
        StateSnapshot initial = added.initialState(); // only added/first/gain = [1,1], one canonical entry
        Tensor x = Tensor.full(Shape.of(2), ScalarValue.float32(2));
        Tensor y = added.forward(x); // F32[2] = [4,4] when executed with initial state fed explicitly
        Tensor dx = Autograd.grad(y.sum(), x); // F32[2] = [2,2]
        Tensor dg = Autograd.grad(y.sum(), gain); // F32[2] = [4,4]; both shared uses contribute
        // @end region="mergingAdd"
        return added;
    }

    public static Model mergingMultiply() {
        // @start region="mergingMultiply"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        Model identity = Model.define(PrecisionPolicy.FLOAT32, List.of(input),
                new StateSchema(List.of()), Map.of(),
                (values, state, mode) -> ForwardResult.of(values.getFirst()));
        Model twice = Model.define(PrecisionPolicy.FLOAT32, List.of(input),
                new StateSchema(List.of()), Map.of(),
                (values, state, mode) -> ForwardResult.of(values.getFirst().mul(ScalarValue.float32(2))));
        Model product = Merging.multiply("product", List.of(
                new Merging.Branch("skip", identity), new Merging.Branch("twice", twice)));
        Tensor x = Tensor.full(Shape.of(2), ScalarValue.float32(2));
        Tensor y = product.forward(x); // F32[2] = [8,8] when executed
        Tensor dx = Autograd.grad(y.sum(), x); // F32[2] = [8,8], product rule on both paths
        // @end region="mergingMultiply"
        return product;
    }

    public static Model commonInputs() {
        // @start region="mergingCommonInputs"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        Model plus = Model.define(PrecisionPolicy.FLOAT32, List.of(input, input),
                new StateSchema(List.of()), Map.of(),
                (values, state, mode) -> ForwardResult.of(values.get(0).add(values.get(1))));
        Model minus = Model.define(PrecisionPolicy.FLOAT32, List.of(input, input),
                new StateSchema(List.of()), Map.of(),
                (values, state, mode) -> ForwardResult.of(values.get(0).sub(values.get(1))));
        Model differenceOfSquares = Merging.multiply("difference", List.of(
                new Merging.Branch("plus", plus), new Merging.Branch("minus", minus)));
        Tensor a = Tensor.full(Shape.of(2), ScalarValue.float32(3));
        Tensor b = Tensor.full(Shape.of(2), ScalarValue.float32(2));
        Tensor y = differenceOfSquares.forward(List.of(a, b)).getFirst(); // F32[2] = [5,5]
        // Both branches receive exactly (a,b), not separate branch-specific inputs.
        // @end region="mergingCommonInputs"
        return differenceOfSquares;
    }

    public static Model sharedTrainingState() {
        // @start region="mergingTrainingState"
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        Tensor buffer = Tensor.input(DataType.FLOAT32, Shape.scalar());
        Tensor rng = Tensor.input(DataType.INT64, Shape.of(2));
        StateSchema schema = new StateSchema(List.of(
                new StateEntry("count", StateRole.BUFFER, buffer.descriptor()),
                new StateEntry("rng", StateRole.RNG, rng.descriptor())));
        Model block = Model.define(PrecisionPolicy.FLOAT32, List.of(input), schema,
                Map.of("count", buffer, "rng", rng), Map.of(
                        "count", new Model.Initialization(Initializers.zeros(), 0),
                        "rng", new Model.Initialization(Initializers.rng(), 17)),
                (values, state, mode) -> {
                    Tensor counted = values.getFirst().add(state.get("count"));
                    if (mode == ForwardMode.INFERENCE) return ForwardResult.of(counted);
                    var random = GraphRngState.fromTensor(state.get("rng")).uniform(Shape.of(2), DataType.FLOAT32);
                    return new ForwardResult(List.of(counted.add(random.output())), Map.of(
                            "count", state.get("count").add(ScalarValue.float32(1)), "rng", random.nextState().tensor()));
                });
        Model view = block.withInspection(block.layers(), block.structure()); // new view, same state leaves
        Model merged = Merging.add("training", List.of(
                new Merging.Branch("first", block), new Merging.Branch("second", view)));
        StateSnapshot initial = merged.initialState(); // count = 0; one shared RNG key/counter
        Tensor x = Tensor.full(Shape.of(2), ScalarValue.float32(2));
        ForwardResult training = merged.forward(x, ForwardMode.TRAINING);
        // First branch reads count=0; second reads count=1 and the first branch's next RNG state.
        Tensor nextCount = training.updates().get("training/first/count"); // scalar F32 = 2
        Tensor nextRng = training.updates().get("training/first/rng"); // after two draws, not one
        ForwardResult inference = merged.forward(x, ForwardMode.INFERENCE); // no updates or sampling
        // initial is unchanged; executing/committing training.updates() is the caller's responsibility.
        // @end region="mergingTrainingState"
        return merged;
    }

    public static void verify() {
        mergingBranch();
        Model added = mergingAdd();
        Model concat = mergingConcat();
        Model stack = mergingStack();
        Model multiply = mergingMultiply();
        Model common = commonInputs();
        Model training = sharedTrainingState();
        try (var runtime = XlaBackend.open()) { // pinned real CPU runtime; no mock evaluator
            Execution execution = Execution.on(runtime);
            Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(2));
            HostValue values = HostValue.floats(Shape.of(2), 2, 3);
            Map<Tensor, HostValue> feeds = feeds(added, added.initialState());
            feeds.put(x, values);
            Tensor sum = added.forward(x);
            expect(execution.compute(sum, feeds), Shape.of(2), 4, 6);
            var shared = execution.backward(sum.sum(), List.of(x, added.stateInputs().get("added/first/gain")), feeds);
            expect(shared.objective(), Shape.scalar(), 10);
            expect(shared.gradients().get(0), Shape.of(2), 2, 2);
            expect(shared.gradients().get(1), Shape.of(2), 4, 6);

            Map<Tensor, HostValue> statelessFeeds = Map.of(x, values);
            Tensor joined = concat.forward(x);
            expect(execution.compute(joined, statelessFeeds), Shape.of(4), 2, 3, 4, 6);
            expect(execution.backward(joined.sum(), List.of(x), statelessFeeds).gradients().getFirst(),
                    Shape.of(2), 3, 3);
            Tensor stacked = stack.forward(x);
            expect(execution.compute(stacked, statelessFeeds), Shape.of(2, 2), 2, 3, 4, 6);
            expect(execution.backward(stacked.sum(), List.of(x), statelessFeeds).gradients().getFirst(),
                    Shape.of(2), 3, 3);
            Tensor product = multiply.forward(x);
            expect(execution.compute(product, statelessFeeds), Shape.of(2), 8, 18);
            expect(execution.backward(product.sum(), List.of(x), statelessFeeds).gradients().getFirst(),
                    Shape.of(2), 8, 12);

            Tensor b = Tensor.input(x.descriptor());
            Map<Tensor, HostValue> commonFeeds = Map.of(x, values, b, HostValue.floats(Shape.of(2), 1, 2));
            Tensor difference = common.forward(List.of(x, b)).getFirst();
            expect(execution.compute(difference, commonFeeds), Shape.of(2), 3, 5);
            var commonGradients = execution.backward(difference.sum(), List.of(x, b), commonFeeds).gradients();
            expect(commonGradients.get(0), Shape.of(2), 4, 6);
            expect(commonGradients.get(1), Shape.of(2), -2, -4);

            StateSnapshot initial = training.initialState();
            Map<Tensor, HostValue> trainingFeeds = feeds(training, initial);
            trainingFeeds.put(x, values);
            ForwardResult actual = training.forward(x, ForwardMode.TRAINING);
            expect(execution.compute(actual.updates().get("training/first/count"), trainingFeeds), Shape.scalar(), 2);
            Tensor originalRng = training.stateInputs().get("training/first/rng");
            var firstDraw = GraphRngState.fromTensor(originalRng).uniform(Shape.of(2), DataType.FLOAT32);
            var secondDraw = firstDraw.nextState().uniform(Shape.of(2), DataType.FLOAT32);
            Tensor expected = x.add(firstDraw.output()).add(x.add(ScalarValue.float32(1)).add(secondDraw.output()));
            expect(execution.compute(actual.output().sub(expected), trainingFeeds), Shape.of(2), 0, 0);
            long[] actualRng = execution.compute(actual.updates().get("training/first/rng"), trainingFeeds).toLongArray();
            long[] expectedRng = execution.compute(secondDraw.nextState().tensor(), trainingFeeds).toLongArray();
            long[] original = initial.data("training/first/rng").toArray(ValueLayout.JAVA_LONG_UNALIGNED);
            if (!Arrays.equals(actualRng, expectedRng) || Arrays.equals(actualRng, original))
                throw new AssertionError("Shared RNG must advance through both branches");
            expect(execution.backward(actual.output().sum(), List.of(x), trainingFeeds).gradients().getFirst(),
                    Shape.of(2), 2, 2);
            ForwardResult inference = training.forward(x, ForwardMode.INFERENCE);
            if (!inference.updates().isEmpty()) throw new AssertionError("Inference published state updates");
            expect(execution.compute(inference.output(), trainingFeeds), Shape.of(2), 4, 6);
            if (initial.data("training/first/count").get(ValueLayout.JAVA_FLOAT_UNALIGNED, 0) != 0
                    || !Arrays.equals(original, initial.data("training/first/rng").toArray(ValueLayout.JAVA_LONG_UNALIGNED)))
                throw new AssertionError("Forward mutated the original detached snapshot");
        }
    }

    private static Map<Tensor, HostValue> feeds(Model model, StateSnapshot snapshot) {
        var feeds = new IdentityHashMap<Tensor, HostValue>();
        for (StateEntry entry : model.schema().entries())
            feeds.put(model.stateInputs().get(entry.name()), HostValue.copyOf(entry.descriptor(), snapshot.data(entry.name())));
        return feeds;
    }

    private static void expect(HostValue actual, Shape shape, float... expected) {
        if (!actual.descriptor().equals(new TensorDescriptor(DataType.FLOAT32, shape)))
            throw new AssertionError("Unexpected descriptor: " + actual.descriptor());
        float[] values = actual.toFloatArray();
        if (values.length != expected.length) throw new AssertionError("Unexpected element count");
        for (int i = 0; i < values.length; i++)
            if (!Float.isFinite(values[i]) || Math.abs(values[i] - expected[i]) > 1e-5f)
                throw new AssertionError("Element " + i + ": expected " + expected[i] + ", got " + values[i]);
    }
}
