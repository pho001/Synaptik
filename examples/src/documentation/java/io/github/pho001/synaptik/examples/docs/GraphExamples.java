package io.github.pho001.synaptik.examples.docs;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphBinding;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.capture.GradientRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.capture.GradientPublication;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.graph.ir.GraphScanActivity;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.NodeId;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.graph.specialization.GraphSpecializer;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.Gradients;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.autograd.VjpContext;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.If;
import io.github.pho001.synaptik.tensor.Scan;
import io.github.pho001.synaptik.tensor.ScanBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.While;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ArgExtremaTiePolicy;
import io.github.pho001.synaptik.tensor.operation.Conv1dAttrs;
import io.github.pho001.synaptik.tensor.operation.Conv2dAttrs;
import io.github.pho001.synaptik.tensor.operation.Conv3dAttrs;
import io.github.pho001.synaptik.tensor.operation.ElementwiseInference;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IfInference;
import io.github.pho001.synaptik.tensor.operation.IndexInference;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.LinearInference;
import io.github.pho001.synaptik.tensor.operation.LinearOperation;
import io.github.pho001.synaptik.tensor.operation.LossReduction;
import io.github.pho001.synaptik.tensor.operation.MaxPool2dAttrs;
import io.github.pho001.synaptik.tensor.operation.MaxPool3dAttrs;
import io.github.pho001.synaptik.tensor.operation.NeuralInference;
import io.github.pho001.synaptik.tensor.operation.NeuralOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.RecurrentDirection;
import io.github.pho001.synaptik.tensor.operation.ReductionInference;
import io.github.pho001.synaptik.tensor.operation.ReductionOperation;
import io.github.pho001.synaptik.tensor.operation.ScatterReduction;
import io.github.pho001.synaptik.tensor.operation.SpatialInference;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation;
import io.github.pho001.synaptik.tensor.operation.StructuredInference;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.operation.WhileInference;
import io.github.pho001.synaptik.tensor.operation.Window2dAttrs;
import io.github.pho001.synaptik.tensor.operation.Window3dAttrs;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceCacheStatus;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TraceEvent;
import io.github.pho001.synaptik.trace.TraceOutcome;
import io.github.pho001.synaptik.trace.TracePhase;
import io.github.pho001.synaptik.trace.TraceFailure;
import io.github.pho001.synaptik.trace.TracePayload;
import io.github.pho001.synaptik.trace.TraceSink;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;

/** Executable documentation of logical graph construction and real numerical consumption. */
public final class GraphExamples {
    private GraphExamples() {}

    /** Captures a scalar loss and one gradient with an explicit, stable input order. */
    public static CapturedGraph capture() {
        // @start region="capture"
        Tensor x = Tensor.input(DataType.FLOAT64, Shape.of(2)); // symbolic F64 [2]
        Tensor loss = x.mul(x).sum(); // symbolic F64 []; at x=[2,-3], loss=13
        CaptureRequest request = CaptureRequest.withGradients(loss, List.of(x))
                .withInputs(List.of(x)); // the sole input ABI port is x
        CapturedGraph captured = GraphCapture.capture(request);
        // Forward and gradient publication roles are separate from physical graph outputs.
        // No arrays have been uploaded, compiled or evaluated by capture.
        // @end region="capture"
        return captured;
    }

    /** Constructs a reusable symbolic derivative rather than mutable gradient storage. */
    public static Tensor automaticDifferentiation() {
        // @start region="automaticDifferentiation"
        Tensor x = Tensor.input(DataType.FLOAT64, Shape.of(2)); // F64 [2], unbound
        Tensor loss = x.mul(x).sum(); // F64 scalar, denotes x[0]^2+x[1]^2
        var gradients = loss.backward(); // one reverse traversal; still symbolic
        Tensor dx = gradients.get(x); // F64 [2]; at x=[2,-3], denotes [4,-6]
        Tensor second = dx.sum().backward().get(x); // F64 [2], denotes [2,2]
        // @end region="automaticDifferentiation"
        return second;
    }

    /** Specializes named geometry without rebuilding frontend expressions. */
    public static CapturedGraph shapeBindings() {
        // @start region="shapeBindings"
        var batch = new DynamicDimension("batch");
        Tensor x = Tensor.input(DataType.FLOAT64, Shape.ofDimensions(batch)); // F64 [batch]
        CapturedGraph symbolic = GraphCapture.capture(List.of(x.mul(x)));
        var bindings = new ShapeBindings(Map.of(batch, 3L)); // batch is exactly 3 here
        CapturedGraph concrete = GraphSpecializer.specialize(symbolic, bindings); // F64 [3]
        // ValueId/NodeId indices and publication roles are preserved; no device allocation.
        // @end region="shapeBindings"
        return concrete;
    }

    /** Builds closed branch, dynamic-loop and fixed-count scan templates. */
    public static List<Tensor> controlFlow() {
        // @start region="controlFlow"
        // Each independently closed template owns distinct formal/local Tensor identities.
        Tensor trueValue = Tensor.input(DataType.FLOAT64, Shape.scalar()); // lexical F64 []
        Tensor falseValue = Tensor.input(DataType.FLOAT64, Shape.scalar());
        Tensor conditionValue = Tensor.input(DataType.FLOAT64, Shape.scalar());
        Tensor bodyValue = Tensor.input(DataType.FLOAT64, Shape.scalar());
        Tensor zero = Tensor.scalar(ScalarValue.float64(0)); // outer initial carry
        Tensor three = Tensor.scalar(ScalarValue.float64(3)); // outer operand
        Tensor selected = If.apply(three.greaterThan(zero), List.of(three),
                new FunctionBody(List.of(trueValue), List.of(trueValue.mul(trueValue))),
                new FunctionBody(List.of(falseValue), List.of(falseValue.neg()))).getFirst(); // 9
        Tensor loop = While.apply(List.of(zero),
                new FunctionBody(List.of(conditionValue), List.of(conditionValue.lessThan(
                        Tensor.scalar(ScalarValue.float64(3))))),
                new FunctionBody(List.of(bodyValue), List.of(bodyValue.add(
                        Tensor.scalar(ScalarValue.float64(1)))))).getFirst(); // 3
        Tensor carry = Tensor.input(DataType.FLOAT64, Shape.scalar());
        Tensor step = Tensor.input(DataType.FLOAT64, Shape.scalar());
        Tensor next = carry.add(step);
        var body = new ScanBody(List.of(carry), List.of(step), List.of(),
                List.of(next), List.of(next));
        Tensor sequence = Tensor.full(Shape.of(3), ScalarValue.float64(2)); // F64 [3]=[2,2,2]
        var scan = Scan.apply(List.of(zero), List.of(sequence), List.of(), body, false);
        Tensor finalCarry = scan.finalCarry().getFirst(); // F64 []=6
        Tensor emissions = scan.outputs().getFirst(); // F64 [3]=[2,4,6]
        // @end region="controlFlow"
        return List.of(selected, loop, finalCarry, emissions);
    }

    /** Observes capture without changing captured values or retaining runtime resources. */
    public static List<TraceEvent> traceDiagnostics() {
        // @start region="traceDiagnostics"
        var events = new ArrayList<TraceEvent>();
        TraceContext trace = TraceContext.of(events::add, Set.of(TracePhase.CAPTURE));
        Tensor x = Tensor.input(DataType.FLOAT64, Shape.scalar()); // symbolic F64 []
        CapturedGraph captured = GraphCapture.capture(List.of(x.mul(x)), trace);
        // One completed CAPTURE event describes counts/timing, not a tensor execution trace.
        // captured is structurally equal to GraphCapture.capture(List.of(theSameOutput)).
        // @end region="traceDiagnostics"
        return List.copyOf(events);
    }

    /** Publishes prepared first and second derivatives without rerunning their AD. */
    public static CapturedGraph preparedGradients() {
        // @start region="preparedGradients"
        Tensor x = Tensor.input(DataType.FLOAT64, Shape.of(2)); // F64 [2], unbound
        Tensor loss = x.mul(x).sum(); // F64 []; at x=[2,-3], denotes 13
        Gradients first = loss.backward(); // prepares dx=[4,-6] symbolically
        Gradients second = first.get(x).sum().backward(); // d(sum(dx))/dx=[2,2]
        CaptureRequest prepared = CaptureRequest.fromGradients(List.of(loss), first, List.of(x))
                .withInputs(List.of(x));
        CapturedGraph firstOnly = GraphCapture.capture(prepared); // no second AD pass
        var firstPublication = firstOnly.gradients().getFirst(); // requestIndex=0, targetIndex=0
        var mixed = new CaptureRequest(List.of(loss), List.of(
                new GradientRequest.Prepared(first, List.of(x)),
                new GradientRequest.Prepared(second, List.of(x)),
                new GradientRequest.Automatic(loss, List.of(x))), Optional.of(List.of(x)));
        CapturedGraph captured = GraphCapture.capture(mixed);
        // Three gradient roles: prepared dx, prepared second derivative, automatic dx.
        // x is distinct within each request, but can be selected across independent requests.
        // @end region="preparedGradients"
        if (firstPublication.requestIndex() != 0 || firstPublication.targetIndex() != 0)
            throw new AssertionError("Prepared publication positions");
        return captured;
    }

    /** Infers a batch extent while preserving an explicit feature-dimension assignment. */
    public static ShapeBindings inferShapeBindings() {
        // @start region="inferShapeBindings"
        var batch = new DynamicDimension("batch");
        var features = new DynamicDimension("features");
        var symbolic = new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(batch, features));
        var actual = new TensorDescriptor(DataType.FLOAT32, Shape.of(3, 4)); // actual ABI F32 [3,4]
        var fixed = new ShapeBindings(Map.of(features, 4L)); // must not be overwritten
        ShapeBindings inferred = ShapeBindings.infer(List.of(symbolic), List.of(actual), fixed);
        // inferred.dimensions() binds batch=3 and preserves features=4.
        // @end region="inferShapeBindings"
        return inferred;
    }

    /** Declares one state leaf and a separate transient input with an appended update role. */
    public static StatefulGraph stateCapture() {
        // @start region="stateCapture"
        var scalar = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, scalar)));
        Tensor weight = Tensor.input(scalar); // old named state, F64 []
        Tensor delta = Tensor.input(scalar); // transient input, F64 []
        Tensor visible = weight.mul(weight); // user scalar publication
        Tensor update = weight.add(delta); // next state; at weight=2,delta=0.5 denotes 2.5
        var request = CaptureRequest.forward(List.of(visible)).withInputs(List.of(weight, delta));
        StatefulGraph stateful = StateCapture.capture(request, schema,
                Map.of("weight", weight), Map.of("weight", update));
        // bindings[0]: inputIndex=0, updateIndex=1 (forward publication index, not ValueId).
        // forwardOutputCount=1; only visible belongs to the original user-output prefix.
        // The appended update is F64 []; no state bytes were allocated or mutated.
        // @end region="stateCapture"
        return stateful;
    }

    /** Registers an equivalent private recipe, carries it with derivatives and imports it. */
    public static Tensor primalBridge() {
        // @start region="primalBridge"
        Tensor x = Tensor.scalar(ScalarValue.float64(3)); // F64 []=3
        Tensor publicSquare = x.mul(x); // F64 []=9, one public primal identity
        Tensor workingSquare = x.mul(x); // F64 []=9, distinct equivalent private recipe
        var registration = new VjpContext();
        registration.primal(List.of(publicSquare), List.of(workingSquare), List.of(workingSquare));
        Gradients differentiated = publicSquare.backward(); // actual derivative dx=6
        var publication = new Gradients(publicSquare,
                Map.of(publicSquare, differentiated.get(publicSquare), x, differentiated.get(x)),
                registration.primalBindings()); // retains unit seed plus actual derivative
        var imported = new VjpContext(); // a fresh request-local scope
        imported.include(publication);
        Tensor rebound = imported.bind(publicSquare);
        // rebound == workingSquare: identity changes, F64 [] descriptor and value 9 do not.
        // The shared slot is positional private working metadata, not a new input leaf.
        // @end region="primalBridge"
        if (rebound != workingSquare || imported.primalBindings().size() != 1)
            throw new AssertionError("Primal recipe identity sharing");
        return rebound;
    }

    /** Constructs local graph IDs, numerical semantics and separate publication roles explicitly. */
    public static CapturedGraph logicalGraph() {
        // @start region="logicalGraph"
        var descriptor = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        var x = new ValueId(0);
        var square = new ValueId(1);
        var derivative = new ValueId(2);
        var multiply = new GraphOperation.Primitive(new Operation.Mul());
        var twice = new GraphOperation.Primitive(
                new ElementwiseOperation.ScalarMul(ScalarValue.float32(2)));
        var graph = new Graph(List.of(new GraphValue(x, descriptor),
                new GraphValue(square, descriptor), new GraphValue(derivative, descriptor)),
                List.of(new GraphNode(new NodeId(0), multiply, List.of(x, x), List.of(square)),
                        new GraphNode(new NodeId(1), twice, List.of(x), List.of(derivative))),
                List.of(x), List.of(square, derivative));
        // Before: input FLOAT32 [2], e.g. [2,-3]. After: square [4,9], derivative [4,-6].
        // These are logical meanings only: constructing IR does not evaluate any values.
        GraphValue output = graph.value(square);
        GraphNode computation = graph.node(new NodeId(0));
        var region = new GraphRegion(graph, List.of(square), List.of(derivative));
        // Region results precede residuals; its physical boundary is [square, derivative].
        var publication = new GradientPublication(0, 0, descriptor, Optional.of(x), derivative);
        var captured = new CapturedGraph(graph, List.of(square), List.of(publication));
        // Request 0 / target 0 publishes derivative; x is naturally present as its primal.
        // @end region="logicalGraph"
        if (!output.descriptor().equals(descriptor) || computation != graph.nodes().getFirst()
                || !region.graph().outputs().equals(List.of(square, derivative)))
            throw new AssertionError("Local graph definitions and publication boundary");
        return captured;
    }

    /** Defines independently scoped IR control boundaries without frontend template identities. */
    public static void graphControlDescriptors() {
        // @start region="graphControlDescriptors"
        var id = new ValueId(0);
        var predicate = new TensorDescriptor(DataType.BOOL, Shape.scalar());
        var identity = new Graph(List.of(new GraphValue(id, predicate)), List.of(),
                List.of(id), List.of(id));
        var region = new GraphRegion(identity, List.of(id), List.of());
        // Before: each region has its own local BOOL scalar port 0; no cross-region IDs.
        var choose = new GraphOperation.If(region, region);
        choose.validateArity(2, 1); // outer [predicate, operand] -> one BOOL scalar
        var loop = new GraphOperation.While(region, region, 1);
        loop.validateArity(1, 1); // one invariant-descriptor BOOL scalar carry
        // With false initial carry this identity condition terminates before a step.
        // With true it would not terminate: validation deliberately does not execute it.
        var scan = new GraphOperation.Scan(region, 0, 1, 0, 1,
                false, false, 0, List.of(), Optional.empty());
        scan.validateArity(1, 1); // BOOL [time] sequence -> BOOL [time] identity emission
        // After: region signatures and outer arities are checked; no tensor is allocated.
        // Reusing immutable IR here shares descriptions, not frontend formal Tensor identities.
        // @end region="graphControlDescriptors"
    }

    /** Evaluates lexical presence channels independently of tensor numerical zeros. */
    public static void scanActivity() {
        // @start region="scanActivity"
        var merge = new GraphScanActivity.Merge(List.of(0), List.of(2));
        var activity = new GraphScanActivity(2, List.of(true, false),
                List.of(List.of(1), List.of(0)), true,
                Map.of(new NodeId(0), List.of(0)),
                Map.of(new NodeId(1), merge), Map.of(new NodeId(2), List.of(1)));
        boolean[] current = {true, false}; // carry roots 0/1; emission root 2 is seeded
        boolean left = activity.active(merge.left(), current); // true from carry root 0
        boolean right = activity.active(merge.right(), current); // true from emission root 2
        boolean[] next = activity.nextPresence(current); // [false,true]; current is unchanged
        // Presence controls lexical participation, not whether FLOAT tensor elements equal zero.
        // Node IDs address the eventual owning scan body, not an enclosing graph.
        // @end region="scanActivity"
        if (!left || !right || next[0] || !next[1] || !current[0] || current[1])
            throw new AssertionError("Scan presence transition");
    }

    /** Uses all pipeline phases and outcome/payload kinds through explicit diagnostic spans. */
    public static List<TraceEvent> traceLifecycle() {
        // @start region="traceLifecycle"
        var events = new ArrayList<TraceEvent>();
        TraceSink sink = events::add; // single-threaded collector for this example
        TraceContext context = TraceContext.of(sink, Set.of(TracePhase.values()));
        for (TracePhase phase : TracePhase.values()) {
            TracePayload payload = switch (phase) {
                case CAPTURE, SPECIALIZE, LOWER -> new TracePayload.Graph(1, 2, 1);
                case COMPILE -> new TracePayload.Compilation(10, 20, TraceCacheStatus.MISS, 1, 1);
                case EXECUTE -> new TracePayload.Execution(10, 20, 1, 1);
                case HOST_TO_DEVICE, DEVICE_TO_HOST, DEVICE_TO_DEVICE ->
                        new TracePayload.Transfer(10, 30, 8); // e.g. two FLOAT32 lanes
            };
            var span = context.start(phase);
            long operationId = span.id(); // correlation only, not a native resource handle
            span.success(payload); // emits exactly one SUCCESS event
            span.success(payload); // idempotent; no duplicate event
            if (operationId <= 0) throw new AssertionError("Operation correlation ID");
        }
        context.start(TracePhase.COMPILE).success(
                new TracePayload.Compilation(10, 20, TraceCacheStatus.HIT, 1, 1));
        context.start(TracePhase.EXECUTE).failure(new IllegalStateException("execution failed"));
        context.start(TracePhase.COMPILE).rejected(new TracePayload.Graph(1, 2, 1),
                new IllegalArgumentException("unsupported operation"));
        var snapshot = new TraceFailure(IllegalArgumentException.class.getName(), "unsupported operation");
        var replay = new TraceEvent(99, 1, 0, TracePhase.COMPILE, 100, 5,
                TraceOutcome.REJECTED, Optional.of(new TracePayload.Graph(1, 2, 1)),
                Optional.of(snapshot));
        sink.accept(replay); // explicit replay to the same consumer, not a real compilation
        // Before: no events. After: eight phase successes, a cache hit, failure, rejection,
        // and one replay. Event payloads contain counts/IDs only, never tensors or buffers.
        // @end region="traceLifecycle"
        if (events.size() != TracePhase.values().length + 4
                || events.get(events.size() - 3).outcome() != TraceOutcome.FAILURE
                || !events.getLast().failure().orElseThrow().equals(snapshot))
            throw new AssertionError("Diagnostic completion and replay");
        return List.copyOf(events);
    }

    /** Infers family-specific descriptors without evaluating numerical tensor values. */
    public static void descriptorInference() {
        {
            // @start region="elementwiseInference"
            var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
            var outputs = ElementwiseInference.infer(new ElementwiseOperation.IsFinite(), List.of(input));
            // Before: FLOAT32 [2,3] metadata. After: BOOL [2,3]; no finiteness tests execute.
            // @end region="elementwiseInference"
            if (!outputs.equals(List.of(new TensorDescriptor(DataType.BOOL, Shape.of(2, 3)))))
                throw new AssertionError("Elementwise inference");
        }
        {
            // @start region="neuralInference"
            var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
            var outputs = NeuralInference.infer(new NeuralOperation.Softmax(1), List.of(input));
            // Before/after: FLOAT32 [2,3]; softmax normalizes axis 1, not the batch axis.
            // Inference checks metadata only; no probabilities are computed.
            // @end region="neuralInference"
            if (!outputs.equals(List.of(input))) throw new AssertionError("Neural inference");
        }
        {
            // @start region="reductionInference"
            var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
            var mean = new ReductionOperation.Mean(List.of(1), true);
            ReductionInference.validateInput(mean, input); // dtype guard, not axis inference
            var outputs = ReductionInference.infer(mean, List.of(input));
            // Before: FLOAT32 [2,3]. After: FLOAT32 [2,1]; axis 1 remains singleton.
            // For rows [1,2,3], the described values would be [[2],[2]]; none execute here.
            // @end region="reductionInference"
            if (!outputs.equals(List.of(new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1)))))
                throw new AssertionError("Reduction inference");
        }
        {
            // @start region="indexInference"
            var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
            var outputs = IndexInference.infer(new IndexOperation.Permute(List.of(1, 0)), List.of(input));
            // Before: FLOAT32 [2,3]. After: FLOAT32 [3,2]; logical axes swap.
            // Metadata alone does not choose physical strides, copies or numerical values.
            // @end region="indexInference"
            if (!outputs.equals(List.of(new TensorDescriptor(DataType.FLOAT32, Shape.of(3, 2)))))
                throw new AssertionError("Index inference");
        }
        {
            // @start region="contractInference"
            var left = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
            var right = new TensorDescriptor(DataType.FLOAT32, Shape.of(3, 4));
            var operation = new LinearOperation.Contract(List.of(1), List.of(0));
            var outputs = LinearInference.infer(operation, List.of(left, right));
            // Before: left FLOAT32 [2,3], right FLOAT32 [3,4]; contract paired extents 3.
            // After: FLOAT32 [2,4], uncontracted left axes then right axes; no values execute.
            // @end region="contractInference"
            if (!outputs.equals(List.of(new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4)))))
                throw new AssertionError("Contraction inference");
        }
    }

    /** Validates stochastic and independently closed control templates using metadata only. */
    public static void structuredDescriptorInference() {
        {
            // @start region="stochasticInference"
            var state = StructuredInference.infer(new StructuredOperation.RngState(17, 0), List.of());
            var operation = new StructuredOperation.RandomUniform(Shape.of(2, 3), DataType.FLOAT32);
            var outputs = StructuredInference.infer(operation, state);
            // Before: INT64 [2] key/counter descriptor. After: FLOAT32 [2,3], then INT64 [2].
            Shape step = StructuredInference.sliceShape(Shape.of(5, 2, 3)); // [2,3]
            Shape history = StructuredInference.stacked(step, 5); // [5,2,3]
            // No random samples or counter values are evaluated by descriptor inference.
            // @end region="stochasticInference"
            if (!state.equals(List.of(StructuredInference.state()))
                    || !outputs.equals(List.of(new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)),
                    StructuredInference.state())) || !history.equals(Shape.of(5, 2, 3)))
                throw new AssertionError("Stochastic inference and time stacking");
        }
        {
            // @start region="ifInference"
            Tensor yes = Tensor.input(DataType.FLOAT32, Shape.of(2));
            Tensor no = Tensor.input(DataType.FLOAT32, Shape.of(2)); // separate lexical identity
            var whenTrue = new FunctionBody(List.of(yes), List.of(yes));
            var whenFalse = new FunctionBody(List.of(no), List.of(no));
            var operation = new StructuredOperation.If(whenTrue, whenFalse);
            var predicate = new TensorDescriptor(DataType.BOOL, Shape.scalar());
            var outputs = IfInference.infer(operation, List.of(predicate, yes.descriptor()));
            // Before: scalar BOOL predicate, FLOAT32 [2] actual operand.
            // After: one FLOAT32 [2] public result; identity bodies have no local residuals.
            // @end region="ifInference"
            if (!outputs.equals(List.of(yes.descriptor()))) throw new AssertionError("If inference");
        }
        {
            // @start region="whileInference"
            Tensor conditionCarry = Tensor.input(DataType.BOOL, Shape.scalar());
            Tensor bodyCarry = Tensor.input(DataType.BOOL, Shape.scalar()); // separate template
            var condition = new FunctionBody(List.of(conditionCarry), List.of(conditionCarry));
            var body = new FunctionBody(List.of(bodyCarry), List.of(bodyCarry));
            var operation = new StructuredOperation.While(condition, body, 1);
            var outputs = WhileInference.infer(operation, List.of(bodyCarry.descriptor()));
            // Before/after: one scalar BOOL carry. False would terminate immediately;
            // true would loop forever, but inference validates signatures without running it.
            // @end region="whileInference"
            if (!outputs.equals(List.of(bodyCarry.descriptor()))) throw new AssertionError("While inference");
        }
    }

    /** Applies the actual default convolution factories in one, two and three dimensions. */
    public static void convolutionDefaults() {
        // @start region="convolutionDefaults"
        var input1 = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 1, 3));
        var weight1 = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 1, 2));
        var output1 = SpatialInference.convolution1d(List.of(input1, weight1), Conv1dAttrs.defaults(), false);
        var input2 = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 1, 3, 3));
        var weight2 = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 1, 2, 2));
        var output2 = SpatialInference.infer(new SpatialOperation.Conv2d(Conv2dAttrs.defaults(), false),
                List.of(input2, weight2));
        var input3 = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 1, 3, 3, 3));
        var weight3 = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 1, 2, 2, 2));
        var output3 = SpatialInference.infer(new SpatialOperation.Conv3d(Conv3dAttrs.defaults(), false),
                List.of(input3, weight3));
        // Before: channel-first FLOAT32 inputs, unit-channel kernels; no bias.
        // Defaults: stride=dilation=groups=1, padding=0.
        // After: FLOAT32 [1,1,2], [1,1,2,2], [1,1,2,2,2], respectively; no values execute.
        // @end region="convolutionDefaults"
        if (!output1.shape().equals(Shape.of(1, 1, 2))
                || !output2.getFirst().shape().equals(Shape.of(1, 1, 2, 2))
                || !output3.getFirst().shape().equals(Shape.of(1, 1, 2, 2, 2)))
            throw new AssertionError("Default convolution geometry");
    }

    /** Describes convolution, pooling and window adjoints with their exact operand order. */
    public static void spatialAdjoints2d() {
        // @start region="spatialAdjoints2d"
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 1, 3, 3));
        var weight = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 1, 2, 2));
        var cotangent = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 1, 2, 2));
        var geometry = Conv2dAttrs.defaults();
        var dx = SpatialInference.infer(new SpatialOperation.Conv2dInputGrad(input.shape(), geometry),
                List.of(cotangent, weight)); // [output cotangent, kernel] -> FLOAT32 [1,1,3,3]
        var dw = SpatialInference.infer(new SpatialOperation.Conv2dWeightGrad(weight.shape(), geometry),
                List.of(input, cotangent)); // [primal input, output cotangent] -> FLOAT32 [1,1,2,2]
        var pool = new MaxPool2dAttrs(2, 2, 1, 1, 0, 0, 1, 1, false);
        var poolDx = SpatialInference.infer(new SpatialOperation.MaxPool2dGrad(pool),
                List.of(input, cotangent)); // [primal input, pooled cotangent] -> FLOAT32 [1,1,3,3]
        var gathered = SpatialInference.infer(new SpatialOperation.MaxPool2dGather(pool),
                List.of(input, input)); // [primal input, input-space tangent] -> FLOAT32 [1,1,2,2]
        var window = new Window2dAttrs(2, 2, 1, 1, 0, 0, 1, 1, false);
        var sums = SpatialInference.infer(new SpatialOperation.WindowSum2d(window), List.of(input));
        var transpose = SpatialInference.infer(
                new SpatialOperation.WindowSum2dTranspose(input.shape(), window), List.of(cotangent));
        // Before: FLOAT32 metadata only. After: sums [1,1,2,2], transpose [1,1,3,3].
        // With unit primal/cotangent values, sums would be 4 and transpose coverage counts
        // would be [[1,2,1],[2,4,2],[1,2,1]]. Inference does not compute these values.
        // Pool derivatives use primal winners; this metadata does not specify their positions.
        // @end region="spatialAdjoints2d"
        if (!dx.equals(List.of(input)) || !dw.equals(List.of(weight)) || !poolDx.equals(List.of(input))
                || !gathered.equals(List.of(cotangent)) || !sums.equals(List.of(cotangent))
                || !transpose.equals(List.of(input)))
            throw new AssertionError("Two-dimensional spatial adjoint domains");
    }

    /** Describes the rank-five counterparts of the spatial derivative and window rules. */
    public static void spatialAdjoints3d() {
        // @start region="spatialAdjoints3d"
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 1, 3, 3, 3));
        var weight = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 1, 2, 2, 2));
        var cotangent = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 1, 2, 2, 2));
        var geometry = Conv3dAttrs.defaults();
        var dx = SpatialInference.infer(new SpatialOperation.Conv3dInputGrad(input.shape(), geometry),
                List.of(cotangent, weight)); // [output cotangent, kernel] -> FLOAT32 [1,1,3,3,3]
        var dw = SpatialInference.infer(new SpatialOperation.Conv3dWeightGrad(weight.shape(), geometry),
                List.of(input, cotangent)); // [primal input, output cotangent] -> FLOAT32 [1,1,2,2,2]
        var pool = new MaxPool3dAttrs(2, 2, 2, 1, 1, 1, 0, 0, 0, 1, 1, 1, false);
        var poolDx = SpatialInference.infer(new SpatialOperation.MaxPool3dGrad(pool),
                List.of(input, cotangent)); // [primal input, pooled cotangent] -> FLOAT32 [1,1,3,3,3]
        var gathered = SpatialInference.infer(new SpatialOperation.MaxPool3dGather(pool),
                List.of(input, input)); // [primal input, input-space tangent] -> FLOAT32 [1,1,2,2,2]
        var window = new Window3dAttrs(2, 2, 2, 1, 1, 1, 0, 0, 0, 1, 1, 1, false);
        var sums = SpatialInference.infer(new SpatialOperation.WindowSum3d(window), List.of(input));
        var transpose = SpatialInference.infer(
                new SpatialOperation.WindowSum3dTranspose(input.shape(), window), List.of(cotangent));
        // Before: FLOAT32 metadata. After: sums [1,1,2,2,2], transpose [1,1,3,3,3].
        // With ones, sums would be 8; transpose counts are products of [1,2,1] along
        // depth/height/width. No convolution, winner selection or window arithmetic executes.
        // @end region="spatialAdjoints3d"
        if (!dx.equals(List.of(input)) || !dw.equals(List.of(weight)) || !poolDx.equals(List.of(input))
                || !gathered.equals(List.of(cotangent)) || !sums.equals(List.of(cotangent))
                || !transpose.equals(List.of(input)))
            throw new AssertionError("Three-dimensional spatial adjoint domains");
    }

    /** Exercises every member of the public operation-policy enums on initialized metadata. */
    public static void policySelections() {
        {
            // @start region="lossReductionPolicies"
            var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
            for (LossReduction policy : LossReduction.values()) {
                var outputs = NeuralInference.infer(new NeuralOperation.MeanSquaredError(policy),
                        List.of(input, input));
                // Before: prediction/target FLOAT32 [2,3]. After: NONE [2,3], SUM/MEAN [].
                // For prediction=2, target=1 everywhere: NONE all 1, SUM 6, MEAN 1.
                Shape expected = policy == LossReduction.NONE ? Shape.of(2, 3) : Shape.scalar();
                if (!outputs.getFirst().shape().equals(expected)) throw new AssertionError("Loss policy");
            }
            // @end region="lossReductionPolicies"
        }
        {
            // @start region="scatterReductionPolicies"
            var base = new TensorDescriptor(DataType.FLOAT32, Shape.of(3));
            var indices = new TensorDescriptor(DataType.INT32, Shape.of(1));
            var updates = new TensorDescriptor(DataType.FLOAT32, Shape.of(1));
            for (ScatterReduction policy : ScatterReduction.values()) {
                var operation = new IndexOperation.ScatterElements(0, policy);
                var outputs = IndexInference.infer(operation, List.of(base, indices, updates));
                // Before: base [2,2,2], index [1], update [3]. After, by policy:
                // NONE [2,3,2], ADD [2,5,2], MUL [2,6,2], MAX [2,3,2], MIN [2,2,2].
                // These are semantic values; inference validates metadata only.
                if (!outputs.equals(List.of(base))) throw new AssertionError("Scatter policy");
            }
            // @end region="scatterReductionPolicies"
        }
        {
            // @start region="argExtremaPolicies"
            var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
            for (ArgExtremaTiePolicy policy : ArgExtremaTiePolicy.values()) {
                var outputs = ReductionInference.infer(new ReductionOperation.ArgMax(0, false, policy),
                        List.of(input));
                // Before: FLOAT32 [2], e.g. [4,4]. After: INT64 scalar.
                // FIRST_INDEX would select 0, LAST_INDEX 1; inference never reads values.
                if (!outputs.equals(List.of(new TensorDescriptor(DataType.INT64, Shape.scalar()))))
                    throw new AssertionError("Arg-extrema policy");
            }
            // @end region="argExtremaPolicies"
        }
        {
            // @start region="recurrentDirections"
            var x = new TensorDescriptor(DataType.FLOAT32, Shape.of(3, 2, 4));
            var lengths = new TensorDescriptor(DataType.INT64, Shape.of(2));
            var hidden = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 5));
            var inputWeight = new TensorDescriptor(DataType.FLOAT32, Shape.of(5, 4));
            var hiddenWeight = new TensorDescriptor(DataType.FLOAT32, Shape.of(5, 5));
            for (RecurrentDirection direction : RecurrentDirection.values()) {
                var outputs = StructuredInference.infer(new StructuredOperation.Rnn(direction),
                        List.of(x, lengths, hidden, inputWeight, hiddenWeight));
                // Before: time-major x [3,2,4], row lengths [2], hidden [2,5], weights.
                // After: FLOAT32 sequence [3,2,5], final hidden [2,5].
                // Length values [2,0] mean FORWARD visits row 0 at t=0,1; REVERSE at 1,0.
                // Row 1 emits zeros and keeps its initial hidden; time coordinates never reverse.
                if (!outputs.equals(List.of(new TensorDescriptor(DataType.FLOAT32, Shape.of(3, 2, 5)), hidden)))
                    throw new AssertionError("Recurrent direction");
            }
            // @end region="recurrentDirections"
        }
    }

    private static void captureUpdates() {
        // @start region="captureUpdates"
        var buffer = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var schema = new StateSchema(List.of(new StateEntry("buffer", StateRole.BUFFER, buffer.descriptor())));
        var transition = StateCapture.captureUpdates(List.of(buffer), schema,
                Map.of("buffer", buffer), Map.of("buffer", buffer.neg()));
        if (transition.forwardOutputCount() != 0 || transition.bindings().getFirst().updateIndex().orElseThrow() != 0)
            throw new AssertionError("Only the private state update is published");
        // @end region="captureUpdates"
    }

    private static void bindAuthoredGraph() {
        // @start region="bindAuthoredGraph"
        var x = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var input = new ValueId(0);
        var left = new ValueId(1);
        var right = new ValueId(2);
        var graph = new Graph(List.of(new GraphValue(input, x.descriptor()), new GraphValue(left, x.descriptor()),
                new GraphValue(right, x.descriptor())), List.of(
                new GraphNode(new NodeId(0), new GraphOperation.Alias(), List.of(input), List.of(left)),
                new GraphNode(new NodeId(1), new GraphOperation.Alias(), List.of(left), List.of(right))),
                List.of(input), List.of(left, right));
        var authored = new StatefulGraph(new CapturedGraph(graph, List.of(left, right), List.of()),
                new StateSchema(List.of()), List.of(), 2);
        var values = GraphBinding.values(graph, List.of(x));
        if (values.get(left.value()) != x) throw new AssertionError("An alias must preserve its operand");
        var bound = GraphBinding.bind(authored, List.of(x));
        var captured = GraphCapture.capture(bound.outputs());
        if (bound.outputs().get(0) != x || bound.outputs().get(1) != x
                || captured.graph().outputs().size() != 1)
            throw new AssertionError("Two logical aliases must share one physical result");
        // @end region="bindAuthoredGraph"
    }

    /** Checks structural examples and actual native values/derivatives through the public facade. */
    public static void verify() {
        bindAuthoredGraph();
        captureUpdates();
        if (logicalGraph().gradients().size() != 1) throw new AssertionError("Explicit graph publications");
        graphControlDescriptors();
        scanActivity();
        traceLifecycle();
        descriptorInference();
        structuredDescriptorInference();
        convolutionDefaults();
        spatialAdjoints2d();
        spatialAdjoints3d();
        policySelections();
        if (capture().gradients().size() != 1) throw new AssertionError("Missing gradient publication");
        var concrete = shapeBindings();
        var descriptor = concrete.graph().value(concrete.forwardOutputs().getFirst()).descriptor();
        if (!descriptor.shape().equals(Shape.of(3))) throw new AssertionError("Shape specialization");
        var prepared = preparedGradients();
        if (prepared.gradients().size() != 3
                || prepared.gradients().get(1).requestIndex() != 1)
            throw new AssertionError("Prepared gradient requests");
        var inferred = inferShapeBindings();
        if (!Long.valueOf(3).equals(inferred.dimensions().get(new DynamicDimension("batch")))
                || !Long.valueOf(4).equals(inferred.dimensions().get(new DynamicDimension("features"))))
            throw new AssertionError("Inferred and fixed shape bindings");
        var stateful = stateCapture();
        if (stateful.forwardOutputCount() != 1 || stateful.bindings().getFirst().inputIndex() != 0
                || stateful.bindings().getFirst().updateIndex().orElseThrow() != 1)
            throw new AssertionError("State boundary roles");
        var events = traceDiagnostics();
        if (events.size() != 1 || events.getFirst().phase() != TracePhase.CAPTURE
                || events.getFirst().outcome() != TraceOutcome.SUCCESS) throw new AssertionError("Capture trace");
        try (var runtime = Runtimes.open(RuntimeConfiguration.defaults())) {
            Execution execution = Execution.on(runtime);
            require(execution.compute(primalBridge(), Map.of()), Shape.scalar(), 9);
            Tensor x = Tensor.input(DataType.FLOAT64, Shape.of(2));
            Tensor loss = x.mul(x).sum();
            Tensor dx = loss.backward().get(x);
            var values = execution.compute(List.of(loss, dx),
                    Map.of(x, HostValue.doubles(Shape.of(2), 2, -3)));
            require(values.get(0), Shape.scalar(), 13);
            require(values.get(1), Shape.of(2), 4, -6);
            Tensor second = dx.sum().backward().get(x);
            require(execution.compute(second, Map.of(x, HostValue.doubles(Shape.of(2), 2, -3))),
                    Shape.of(2), 2, 2);
            var control = execution.compute(controlFlow(), Map.of());
            require(control.get(0), Shape.scalar(), 9);
            require(control.get(1), Shape.scalar(), 3);
            require(control.get(2), Shape.scalar(), 6);
            require(control.get(3), Shape.of(3), 2, 4, 6);
        }
    }

    private static void require(HostValue actual, Shape shape, double... expected) {
        if (actual.descriptor().dataType() != DataType.FLOAT64 || !actual.descriptor().shape().equals(shape))
            throw new AssertionError("Unexpected descriptor: " + actual.descriptor());
        double[] lanes = actual.toDoubleArray();
        if (lanes.length != expected.length) throw new AssertionError("Unexpected lane count");
        for (int i = 0; i < lanes.length; i++) {
            if (Math.abs(lanes[i] - expected[i]) > 1e-12 || !Double.isFinite(lanes[i]))
                throw new AssertionError("Unexpected lane " + i + ": " + lanes[i]);
        }
    }
}
