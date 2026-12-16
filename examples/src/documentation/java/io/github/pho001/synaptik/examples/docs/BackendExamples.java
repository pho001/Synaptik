package io.github.pho001.synaptik.examples.docs;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.iree.IreeBackend;
import io.github.pho001.synaptik.runtime.DeviceBuffer;
import io.github.pho001.synaptik.runtime.DeviceState;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.stablehlo.StableHloLowering;
import io.github.pho001.synaptik.stablehlo.StableHloModule;
import io.github.pho001.synaptik.stablehlo.StableHloTarget;
import io.github.pho001.synaptik.stablehlo.StatefulProgram;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TraceEvent;
import io.github.pho001.synaptik.trace.TracePhase;
import io.github.pho001.synaptik.xla.XlaBackend;
import io.github.pho001.synaptik.xla.execution.XlaRuntimeOptions;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;
import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static java.lang.foreign.ValueLayout.JAVA_FLOAT;

/** Native-provider examples; numerical verification uses both installed CPU providers. */
public final class BackendExamples {
    private BackendExamples() {}

    /** Lists cold declarations, then explicitly opens and closes one real IREE CPU runtime. */
    public static void providerSelection() {
        // @start region="providerSelection"
        var catalog = Runtimes.catalog(); // Cold metadata, not a hardware-availability test.
        var configuration = RuntimeConfiguration.cpu("iree")
                .option("optimization-level", "2") // O2; graph dtype is unchanged.
                .option("workers", "2"); // Two workers for this runtime only.
        try (var runtime = Runtimes.open(configuration)) {
            var device = runtime.device(); // An actual admitted addressable device, ordinal 0.
            if (catalog.stream().noneMatch(provider -> provider.id().equals("iree"))
                    || device.ordinal() != 0) throw new AssertionError("IREE selection differs");
        }
        // @end region="providerSelection"
    }

    /** Produces detached textual StableHLO without loading any native runtime. */
    public static StableHloModule lowerWithoutRuntime() {
        // @start region="lowerWithoutRuntime"
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(2)); // Symbolic F32[2], no values yet.
        Tensor loss = x.mul(x).sum(); // Symbolic F32[], x[0]^2 + x[1]^2.
        var captured = GraphCapture.capture(CaptureRequest.withGradients(loss, List.of(x))
                .withInputs(List.of(x))); // Fix physical input order explicitly.
        StableHloModule module = StableHloLowering.lower(captured); // Java-only, portable lowering.
        // module.text() contains IR; it has not computed a numeric result or compiled native code.
        // @end region="lowerWithoutRuntime"
        return module;
    }

    /** Lowers for a published compilation profile without opening a native runtime. */
    public static StableHloModule lowerForCatalogTarget() {
        // @start region="lowerForCatalogTarget"
        var provider = Runtimes.catalog().stream().filter(entry -> entry.id().equals("xla"))
                .findFirst().orElseThrow();
        var cpu = provider.targets().stream().filter(entry -> entry.deviceType().equals("cpu"))
                .findFirst().orElseThrow();
        var target = cpu.profiles().getFirst().target(); // Default CPU profile, not a live device.
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(2));
        var graph = GraphCapture.capture(CaptureRequest.forward(List.of(x.mul(x))).withInputs(List.of(x)));
        var module = StableHloLowering.lower(graph, ShapeBindings.empty(), target, TraceContext.disabled());
        // Later, compile only on a device with this target. No device has been opened here.
        // @end region="lowerForCatalogTarget"
        if (!module.target().equals(target)) throw new AssertionError("Wrong lowering target");
        return module;
    }

    /** Uploads, executes, reads forward/gradient values and retains one result allocation. */
    public static void executeGradient() {
        // @start region="executeGradient"
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(2)); // F32[2], symbolic input.
        Tensor loss = x.mul(x).sum(); // F32[], expected 13 for input [2, 3].
        var captured = GraphCapture.capture(CaptureRequest.withGradients(loss, List.of(x))
                .withInputs(List.of(x)));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var module = StableHloLowering.lower(
                    captured, ShapeBindings.empty(), runtime.device().target(), TraceContext.disabled());
            try (var function = runtime.compile(module);
                 var input = runtime.upload(x.descriptor(), MemorySegment.ofArray(new float[]{2, 3}))) {
                DeviceBuffer keptGradient;
                try (var result = function.execute(List.of(input))) {
                    byte[] lossBytes = result.forwardOutputs().getFirst().toHost(); // F32[] = 13.
                    assertValues(lossBytes, 13);
                    keptGradient = result.gradient(0, 0).retain(); // F32[2] = [4, 6], own lease.
                } // Borrowed outputs close, but keptGradient still owns its allocation.
                try (keptGradient) {
                    assertValues(keptGradient.toHost(), 4, 6); // Explicit synchronous readback.
                }
            }
        } // Closing the runtime invalidates every remaining child lease.
        // @end region="executeGradient"
    }

    /** Requests two CPU devices; the count is not a thread-pool size. */
    public static void xlaOptions() {
        // @start region="xlaOptions"
        var options = XlaRuntimeOptions.cpu(2).device(1).optimizationLevel(2);
        XlaRuntimeOptions.Backend selectedRoute = options.backend(); // CPU, from the cold CPU factory.
        XlaRuntimeOptions.Backend externalRoute = XlaRuntimeOptions.Backend.PLUGIN; // Token only; no fake binary.
        try (var runtime = XlaBackend.open(options)) {
            if (runtime.device().ordinal() != 1) throw new AssertionError("Wrong default device");
        }
        // Metal configuration is cold and does not require a Metal host until it is opened:
        var metal = XlaRuntimeOptions.metal().allocator(XlaRuntimeOptions.Allocator.BFC)
                .memoryFraction(0.5).preallocate(false); // Pool fraction, not a physical-RAM cap.
        var directMetal = metal.memoryFraction(1.0).allocator(XlaRuntimeOptions.Allocator.PLATFORM);
        if (selectedRoute != XlaRuntimeOptions.Backend.CPU || metal.backend() != XlaRuntimeOptions.Backend.METAL
                || directMetal.allocator() != XlaRuntimeOptions.Allocator.PLATFORM)
            throw new AssertionError("Native route/allocation metadata");
        if (metal.memoryFraction() != 0.5) throw new AssertionError("Wrong Metal options");
        // @end region="xlaOptions"
    }

    /** Assembles named state from borrowed device values and proves independent lease ownership. */
    public static void stateLeases() {
        // @start region="stateLeases"
        var descriptor = Tensor.input(DataType.FLOAT32, Shape.of(2)).descriptor();
        var schema = new StateSchema(List.of(new StateEntry("model/weight",
                StateRole.PARAMETER, descriptor)));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("iree"))) {
            var uploaded = runtime.upload(descriptor, MemorySegment.ofArray(new float[]{2, 3}));
            try (uploaded;
                 var state = runtime.retainState(schema, Map.of("model/weight", uploaded))) {
                // state owns its own leases: it does not consume uploaded's ownership.
                try (var replacement = runtime.upload(descriptor,
                        MemorySegment.ofArray(new float[]{4, 5}));
                     var next = state.withValue("model/weight", replacement);
                     var subset = next.project(schema);
                     var oldValue = state.retain("model/weight");
                     var newValue = subset.retain("model/weight")) {
                    assertValues(oldValue.toHost(), 2, 3); // Old F32[2] state is unchanged.
                    assertValues(newValue.toHost(), 4, 5); // New F32[2] version shares replacement.
                }
            }
        }
        // @end region="stateLeases"
    }

    /** Captures and executes a pure named-state transition without mutating its previous version. */
    public static void stateTransition() {
        // @start region="stateTransition"
        Tensor weight = Tensor.input(DataType.FLOAT32, Shape.of(2)); // Symbolic F32[2].
        var schema = new StateSchema(List.of(new StateEntry("model/weight",
                StateRole.PARAMETER, weight.descriptor())));
        var request = CaptureRequest.forward(List.of(weight.sum())).withInputs(List.of(weight));
        var graph = StateCapture.capture(request, schema, Map.of("model/weight", weight),
                Map.of("model/weight", weight.add(ScalarValue.float32(1))));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("iree"));
             var input = runtime.upload(weight.descriptor(), MemorySegment.ofArray(new float[]{2, 3}));
             var previous = runtime.retainState(schema, Map.of("model/weight", input));
             var function = runtime.compile(StableHloLowering.lower(
                     graph, ShapeBindings.empty(), runtime.device().target(), TraceContext.disabled()));
             var result = function.execute(previous, List.of())) { // No transient inputs.
            assertValues(result.outputs().getFirst().toHost(), 5); // User scalar: old sum.
            try (var next = result.takeState(); // Transfer once; result no longer owns this state.
                 var oldWeight = previous.retain("model/weight");
                 var nextWeight = next.retain("model/weight")) {
                assertValues(oldWeight.toHost(), 2, 3); // Previous version is unchanged.
                assertValues(nextWeight.toHost(), 3, 4); // New F32[2] update.
            }
        }
        // @end region="stateTransition"
    }

    /** Demonstrates physical result ordering and native-endian encoding in the host convenience API. */
    public static void hostRun() {
        // @start region="hostRun"
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(2)); // F32[2], supplied below as [2,3].
        var graph = GraphCapture.capture(CaptureRequest.withGradients(x.mul(x).sum(), List.of(x))
                .withInputs(List.of(x)));
        var module = StableHloLowering.lower(graph); // F32[] loss and F32[2] gradient publications.
        byte[] argument = ByteBuffer.allocate(2 * Float.BYTES).order(ByteOrder.nativeOrder())
                .putFloat(2).putFloat(3).array(); // Exact native-endian, row-major F32[2] bytes.
        try (var runtime = XlaBackend.open(); var function = runtime.compile(module)) {
            var physical = function.run(List.of(argument)); // Upload, execute, download; no device leases escape.
            assertValues(physical.get(module.forwardResults().getFirst()), 13); // F32[] loss.
            int gradientSlot = module.gradients().getFirst().resultIndex();
            assertValues(physical.get(gradientSlot), 4, 6); // F32[2]; use maps, not assumed output ordering.
        } // Returned byte arrays are detached; compiled code/runtime were owned by this scope.
        // @end region="hostRun"
    }

    /** Inspects native XLA code rather than reprinting unoptimized StableHLO. */
    public static void inspectExecutable() {
        // @start region="inspectExecutable"
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(2)); // Symbolic F32[2]; no upload required.
        var module = StableHloLowering.lower(GraphCapture.capture(List.of(x.mul(x).sum())));
        try (var runtime = XlaBackend.open(); var function = runtime.compile(module)) {
            var inspection = function.inspect(); // Detached actual optimized code; computation is not executed.
            if (inspection.format().isBlank() || inspection.computations().isEmpty())
                throw new AssertionError("Missing native inspection");
            // inspection.memory().outputBytes() is a compiler estimate; unknown sentinels are preserved.
        } // inspection owns no native resource; IREE instead rejects inspect() explicitly.
        // @end region="inspectExecutable"
    }

    /** Downloads into caller-owned native storage with explicit exact-size allocation. */
    public static void copyToHostSegment() {
        // @start region="copyToHostSegment"
        var descriptor = Tensor.input(DataType.FLOAT32, Shape.of(2)).descriptor();
        try (var runtime = IreeBackend.open(); var arena = Arena.ofConfined();
             var value = runtime.upload(descriptor, MemorySegment.ofArray(new float[]{2, 3}))) {
            var destination = arena.allocate(JAVA_FLOAT, 2); // Owned writable 8-byte host destination.
            value.copyTo(destination); // Synchronous F32[2] device [2,3] -> native-order host [2,3].
            assertValues(destination.toArray(JAVA_BYTE), 2, 3);
        } // Device lease/runtime and host arena have independent owners; all close in this scope.
        // @end region="copyToHostSegment"
    }

    /** Copies a real immutable buffer between two addressable XLA CPU devices. */
    public static void copyBetweenDevices() {
        // @start region="copyBetweenDevices"
        var descriptor = Tensor.input(DataType.FLOAT32, Shape.of(2)).descriptor();
        try (var runtime = XlaBackend.open(XlaRuntimeOptions.cpu(2));
             var source = runtime.upload(runtime.devices().get(0), descriptor,
                     MemorySegment.ofArray(new float[]{2, 3}));
             var copied = runtime.copy(source, runtime.devices().get(1))) {
            // F32[2] [2,3] is now independently owned on ordinal 1; source on ordinal 0 is unchanged.
            if (copied.device().ordinal() != 1) throw new AssertionError("Wrong copy target");
            assertValues(source.toHost(), 2, 3);
            assertValues(copied.toHost(), 2, 3);
        } // Close both owned values. A copy to the source device would just retain an independent lease.
        // @end region="copyBetweenDevices"
    }

    /** Uploads exact named host segments without consuming their ownership. */
    public static void uploadNamedState() {
        // @start region="uploadNamedState"
        var descriptor = Tensor.input(DataType.FLOAT32, Shape.of(2)).descriptor();
        var schema = new StateSchema(List.of(new StateEntry("model/weight", StateRole.PARAMETER, descriptor)));
        var host = MemorySegment.ofArray(new float[]{2, 3}); // Borrowed native-order F32[2] host storage.
        var flags = new TensorDescriptor(DataType.BOOL, Shape.of(2));
        flags.requireCanonicalLanes(new byte[]{0, 1}); // Raw BOOL accepts only the 0 and 1 byte codes.
        flags.requireCanonicalLanes(MemorySegment.ofArray(new byte[]{1, 0})); // Same rule for segment input.
        try (var runtime = IreeBackend.open();
             var state = runtime.uploadState(schema, Map.of("model/weight", host));
             var explicitlyPlaced = runtime.uploadState(runtime.device(), schema, Map.of("model/weight", host));
             var retained = state.retain("model/weight")) {
            assertValues(retained.toHost(), 2, 3); // F32[2] [2,3] on the default device, independently owned.
            if (explicitlyPlaced.device() != runtime.device()) throw new AssertionError("Wrong state device");
        } // Host segment was borrowed only until uploadState returned; state owns its device leases.
        // @end region="uploadNamedState"
    }

    /** Uploads a detached snapshot to an explicit device and snapshots it back to immutable host bytes. */
    public static void snapshotNamedState() {
        // @start region="snapshotNamedState"
        var descriptor = Tensor.input(DataType.FLOAT32, Shape.of(2)).descriptor();
        var schema = new StateSchema(List.of(new StateEntry("model/weight", StateRole.PARAMETER, descriptor)));
        var initial = StateSnapshot.copyOf(schema,
                Map.of("model/weight", MemorySegment.ofArray(new float[]{2, 3}))); // Detached F32[2] [2,3].
        StateSnapshot downloaded;
        try (var runtime = IreeBackend.open();
             var defaultPlaced = runtime.uploadState(initial);
             var state = runtime.uploadState(runtime.device(), initial)) {
            downloaded = state.snapshot(); // Explicit cold readback; neither state nor initial is consumed.
            if (!defaultPlaced.schema().equals(state.schema())) throw new AssertionError("Wrong uploaded schema");
        }
        assertValues(downloaded.data("model/weight").toArray(JAVA_BYTE), 2, 3);
        // Snapshot's read-only F32[2] bytes survive runtime/state closure; no snapshot close is needed.
        // @end region="snapshotNamedState"
    }

    /** Specializes an ordinary symbolic input without opening a device. */
    public static void compilerWithBindings() {
        // @start region="compilerWithBindings"
        var batch = new DynamicDimension("batch");
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(batch)); // Symbolic F32[batch].
        var captured = GraphCapture.capture(CaptureRequest.forward(List.of(x.mul(x))).withInputs(List.of(x)));
        var bindings = new ShapeBindings(Map.of(batch, 2L)); // Resolve batch=2, without assigning values.
        var events = new ArrayList<TraceEvent>(); // Single-threaded, non-reentrant collector for this call.
        var trace = TraceContext.of(events::add, Set.of(TracePhase.SPECIALIZE, TracePhase.LOWER));
        var module = StableHloLowering.lower(captured, bindings, StableHloTarget.PORTABLE, trace);
        var untraced = StableHloLowering.lower(captured, bindings); // Same portable policy, no tracing.
        if (!module.equals(untraced) || !module.inputs().getFirst().shape().equals(Shape.of(2)) || events.isEmpty())
            throw new AssertionError("Bound lowering differs");
        // No numbers have executed; input [2,3] would produce [4,9] after native compile/invocation.
        // @end region="compilerWithBindings"
    }

    /** Directly lowers named state with symbolic transient input and explicit diagnostics. */
    public static void statefulLoweringWithBindings() {
        // @start region="statefulLoweringWithBindings"
        var batch = new DynamicDimension("batch");
        Tensor weight = Tensor.input(DataType.FLOAT32, Shape.scalar()); // Static F32[] state.
        Tensor data = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(batch)); // F32[batch] transient input.
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, weight.descriptor())));
        var request = CaptureRequest.forward(List.of(weight)).withInputs(List.of(weight, data));
        var captured = StateCapture.capture(request, schema, Map.of("weight", weight),
                Map.of("weight", weight.add(data.sum())));
        var bindings = new ShapeBindings(Map.of(batch, 2L)); // Only transient extent specializes.
        var events = new ArrayList<TraceEvent>();
        var trace = TraceContext.of(events::add, Set.of(TracePhase.SPECIALIZE, TracePhase.LOWER));
        StatefulProgram program = StableHloLowering.lower(captured, bindings, trace);
        if (!program.module().inputs().get(1).shape().equals(Shape.of(2))
                || program.bindings().getFirst().resultIndex().isEmpty() || events.isEmpty())
            throw new AssertionError("State lowering differs");
        // ABI inputs are F32[] and F32[2]; with state 2 and data [3,4], next state would be F32[] 9.
        // This is detached IR/binding construction, not native compilation or state mutation.
        // @end region="statefulLoweringWithBindings"
    }

    /** Exercises trace-only overloads on static graphs, for which empty bindings are sufficient. */
    public static void loweringWithTrace() {
        // @start region="loweringWithTrace"
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(2)); // Already concrete F32[2].
        var captured = GraphCapture.capture(CaptureRequest.forward(List.of(x)).withInputs(List.of(x)));
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, x.descriptor())));
        var transition = StateCapture.capture(CaptureRequest.forward(List.of(x)).withInputs(List.of(x)),
                schema, Map.of("weight", x), Map.of()); // No update: carry through the same F32[2] value.
        var events = new ArrayList<TraceEvent>();
        var trace = TraceContext.of(events::add);
        var bindings = ShapeBindings.empty(); // Static dimensions require no substitutions.
        var ordinary = StableHloLowering.lower(captured, trace);
        var stateful = StableHloLowering.lower(transition, trace);
        var defaultStateful = StableHloLowering.lower(transition);
        if (!ordinary.equals(StableHloLowering.lower(captured, bindings, trace))
                || !stateful.equals(defaultStateful)) throw new AssertionError("Static lowering differs");
        // All modules remain detached. Supplied F32[2] [2,3] would publish [2,3] unchanged.
        // @end region="loweringWithTrace"
    }

    /** Opens each direct IREE factory with explicit lifetime and initialized tracing. */
    public static void directIreeFactories() {
        // @start region="directIreeDefault"
        try (var runtime = IreeBackend.open()) { // Real CPU/local-task, ordinal 0, O2; owns native client.
            if (runtime.device().ordinal() != 0) throw new AssertionError("Unexpected IREE device");
        } // This factory disables tracing; no tensor values were uploaded or evaluated.
        // @end region="directIreeDefault"
        // @start region="directIreeTrace"
        var events = new ArrayList<TraceEvent>();
        var trace = TraceContext.of(events::add, Set.of(TracePhase.HOST_TO_DEVICE));
        var descriptor = Tensor.input(DataType.FLOAT32, Shape.of(2)).descriptor();
        try (var runtime = IreeBackend.open(trace);
             var value = runtime.upload(descriptor, MemorySegment.ofArray(new float[]{2, 3}))) {
            assertValues(value.toHost(), 2, 3); // F32[2] host [2,3] -> device [2,3], then explicit readback.
        } // Transfer event summaries remain detached; the runtime and buffer are closed.
        if (events.isEmpty()) throw new AssertionError("Upload was not traced");
        // @end region="directIreeTrace"
    }

    /** Borrows nextState only until result close, retaining a value when independent ownership is needed. */
    public static void borrowNextState() {
        // @start region="borrowNextState"
        Tensor weight = Tensor.input(DataType.FLOAT32, Shape.of(2)); // Previous F32[2] will be [2,3].
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, weight.descriptor())));
        var captured = StateCapture.capture(CaptureRequest.forward(List.of(weight)).withInputs(List.of(weight)),
                schema, Map.of("weight", weight), Map.of("weight", weight.add(ScalarValue.float32(1))));
        try (var runtime = IreeBackend.open();
             var previous = runtime.uploadState(schema, Map.of("weight", MemorySegment.ofArray(new float[]{2, 3})));
             var function = runtime.compile(StableHloLowering.lower(
                     captured, ShapeBindings.empty(), runtime.device().target(), TraceContext.disabled()))) {
            DeviceState borrowed;
            DeviceBuffer retained;
            try (var result = function.execute(previous, List.of())) {
                borrowed = result.nextState(); // Result-owned F32[2] next version [3,4]; do not close it.
                retained = borrowed.retain("weight"); // This buffer lease is independently owned.
            } // No takeState: closing result also closes borrowed nextState.
            try (retained) {
                if (!borrowed.isClosed()) throw new AssertionError("Borrowed state outlived result");
                assertValues(retained.toHost(), 3, 4); // Retained F32[2] survives until its own close.
            }
        }
        // @end region="borrowNextState"
    }

    /** Constructs cold policy values and opens the selected real provider explicitly. */
    public static void providerContracts() {
        // @start region="providerContracts"
        var defaults = RuntimeConfiguration.defaults(); // Cold XLA CPU, ordinal zero.
        var cpu = RuntimeConfiguration.cpu("xla").device(0).option("optimization-level", "2");
        var metal = RuntimeConfiguration.metal("xla"); // Cold only; does not require a Metal host.
        var explicit = new RuntimeConfiguration("xla", "cpu", 0, cpu.options());
        io.github.pho001.synaptik.runtime.spi.RuntimeProvider provider = new XlaBackend();
        var declaredCpu = provider.descriptor().targets().stream()
                .filter(entry -> entry.deviceType().equals("cpu")).findFirst().orElseThrow();
        var declaredProfile = declaredCpu.profiles().stream()
                .filter(entry -> entry.parameters().equals(cpu.options())).findFirst().orElseThrow();
        var profile = new io.github.pho001.synaptik.runtime.RuntimeDescriptor.Profile(
                "LLVM O2", cpu.options(), declaredProfile.target());
        var target = new io.github.pho001.synaptik.runtime.RuntimeDescriptor.Target("cpu", "cpu", List.of(profile));
        var version = io.github.pho001.synaptik.runtime.RuntimeDescriptor.resourceVersion(
                XlaBackend.class, "/io/github/pho001/synaptik/xla/internal/native/toolchain.properties");
        var declaration = new io.github.pho001.synaptik.runtime.RuntimeDescriptor("xla", version, List.of(target));
        if (!provider.id().equals(declaration.id())
                || target.supportsAutotuning() || !explicit.equals(cpu)
                || !defaults.equals(RuntimeConfiguration.cpu("xla")) || !metal.deviceType().equals("metal"))
            throw new AssertionError("Cold policy differs");
        try (var runtime = provider.open(cpu, TraceContext.disabled())) {
            var device = runtime.device(); // Real device, not the cold target declaration.
            if (device.ordinal() != 0 || device.platform().isBlank()
                    || device.kind().isBlank() || !device.target().equals(profile.target()))
                throw new AssertionError("Device metadata missing");
            int nativeId = device.id(); // Diagnostic native identifier; do not use as an ordinal.
        } // No tensor values were computed; the actual native client is closed.
        // @end region="providerContracts"
    }

    /** Uses the production native client directly, as a backend author rather than a consumer. */
    public static void nativeSpi() {
        // @start region="nativeSpi"
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(2)); // Symbolic F32[2].
        var graph = GraphCapture.capture(CaptureRequest.forward(List.of(x.mul(x))).withInputs(List.of(x)));
        var module = StableHloLowering.lower(graph); // Portable module, accepted by the selected device.
        // Internal production factory is intentionally shown only for SPI implementors.
        try (io.github.pho001.synaptik.runtime.spi.BackendClient client =
                     io.github.pho001.synaptik.xla.internal.PjrtClient.open(XlaRuntimeOptions.cpu(2));
             var code = client.compile(module, 0);
             var input = client.upload(x.descriptor(), MemorySegment.ofArray(new float[]{2, 3}), 0);
             var copy = client.copy(input, 1);
             var arena = Arena.ofConfined()) {
            var device = client.devices().getFirst();
            if (client.platform().isBlank() || device.kind().isBlank()
                    || code.isClosed() || input.isClosed() || code.deviceOrdinal() != 0
                    || input.deviceOrdinal() != 0 || input.byteSize() != 8
                    || !input.descriptor().equals(x.descriptor())
                    || !code.inputs().equals(module.inputs()) || !code.outputs().equals(module.outputs()))
                throw new AssertionError("SPI metadata differs");
            int nativeId = device.id(); // Native identifier, not the ordinal passed to compile.
            var outputs = client.execute(code, List.of(input)); // Owned physical F32[2] result [4,9].
            try {
                var host = arena.allocate(JAVA_FLOAT, 2); // Caller owns host storage.
                client.download(outputs.getFirst(), host);
                if (host.getAtIndex(JAVA_FLOAT, 0) != 4 || host.getAtIndex(JAVA_FLOAT, 1) != 9)
                    throw new AssertionError("SPI execution result differs");
                client.download(copy, host); // Device ordinal 1 F32[2] [2,3] -> the same host segment.
                if (host.getAtIndex(JAVA_FLOAT, 0) != 2 || host.getAtIndex(JAVA_FLOAT, 1) != 3)
                    throw new AssertionError("SPI device copy differs");
                var inspection = client.inspect(code); // Actual optimized native structure, no execution.
                if (inspection.computations().isEmpty()) throw new AssertionError("No native computations");
            } finally {
                outputs.forEach(io.github.pho001.synaptik.runtime.spi.BackendClient.Buffer::close);
            }
        } // Executable, input, copy and native client close; no allocations escape.
        // @end region="nativeSpi"
    }

    /** Reads the physical publications and constructs detached metadata without executing it. */
    public static void physicalMetadata() {
        // @start region="physicalMetadata"
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(2)); // Symbolic F32[2], no host values.
        var module = StableHloLowering.lower(GraphCapture.capture(
                CaptureRequest.withGradients(x.mul(x).sum(), List.of(x)).withInputs(List.of(x))));
        var actual = module.gradients().getFirst();
        var gradient = new StableHloModule.GradientResult(
                actual.requestIndex(), actual.targetIndex(), actual.resultIndex(), actual.targetDescriptor());
        var carry = new StatefulProgram.Binding(0, java.util.OptionalInt.empty());
        var instruction = new io.github.pho001.synaptik.runtime.ExecutableInspection.Instruction(
                7, "argument", "parameter", "f32", List.of(2L), List.of());
        var computation = new io.github.pho001.synaptik.runtime.ExecutableInspection.Computation(
                "entry", false, List.of(instruction));
        var memory = new io.github.pho001.synaptik.runtime.ExecutableInspection.MemoryStats(
                8, 8, 0, -1, -1, -1, -1); // Detached example estimates; -1 remains unknown.
        var summary = new io.github.pho001.synaptik.runtime.ExecutableInspection(
                "example-metadata", List.of(computation), memory);
        if (!gradient.equals(actual) || carry.resultIndex().isPresent()
                || summary.memory().argumentBytes() != 8) throw new AssertionError("Metadata differs");
        // These constructors describe data only, not native inspection or execution.
        // For input [2,3], the lowered loss/gradient would be F32[] 13 and F32[2] [4,6].
        // @end region="physicalMetadata"
    }

    private static void runtimeOperation() {
        // @start region="runtimeOperation"
        try (var runtime = Runtimes.open(RuntimeConfiguration.defaults())) {
            // A library doing more than one runtime call can keep the same runtime open
            // across synchronous callbacks and detached work in between.
            try (var function = runtime.withOperation(() -> {
                var value = Tensor.scalar(ScalarValue.float32(3));
                var graph = GraphCapture.capture(List.of(value.neg()));
                var module = StableHloLowering.lower(
                        graph, ShapeBindings.empty(), runtime.device().target(), TraceContext.disabled());
                return runtime.compile(module);
            }); var result = function.execute(List.of())) {
                if (result.forwardOutputs().getFirst().descriptor().dataType() != DataType.FLOAT32)
                    throw new AssertionError("Unexpected computation descriptor");
            }
        }
        // @end region="runtimeOperation"
    }

    /** Runs real CPU execution and ownership checks; no backend is silently skipped. */
    public static void verify() {
        providerSelection();
        runtimeOperation();
        executeGradient();
        xlaOptions();
        stateLeases();
        stateTransition();
        hostRun();
        inspectExecutable();
        copyToHostSegment();
        copyBetweenDevices();
        uploadNamedState();
        snapshotNamedState();
        compilerWithBindings();
        statefulLoweringWithBindings();
        loweringWithTrace();
        directIreeFactories();
        borrowNextState();
        providerContracts();
        nativeSpi();
        physicalMetadata();
        lowerForCatalogTarget();
        StableHloModule module = lowerWithoutRuntime();
        if (!module.inputs().getFirst().shape().equals(Shape.of(2))
                || module.gradients().size() != 1 || !module.text().contains("stablehlo.multiply")) {
            throw new AssertionError("Lowered signature differs");
        }
        for (String provider : List.of("xla", "iree")) {
            DeviceBuffer survivor;
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                try (var function = runtime.compile(module)) {
                    try (var input = runtime.upload(module.inputs().getFirst(),
                            MemorySegment.ofArray(new float[]{2, 3}));
                         var result = function.execute(List.of(input))) {
                        assertValues(result.forwardOutputs().getFirst().toHost(), 13);
                        var gradient = result.gradient(0, 0);
                        if (!gradient.descriptor().shape().equals(Shape.of(2))
                                || gradient.descriptor().dataType() != DataType.FLOAT32) {
                            throw new AssertionError("Gradient descriptor differs");
                        }
                        survivor = gradient.retain();
                    }
                } // Code, input and original result are closed; retained result is independent.
                assertValues(survivor.toHost(), 4, 6);
            }
            if (!survivor.isClosed()) throw new AssertionError("Runtime must invalidate children");
            boolean rejected = false;
            try { survivor.toHost(); }
            catch (IllegalStateException expected) { rejected = true; }
            finally { survivor.close(); }
            if (!rejected) throw new AssertionError("Readback after runtime close must fail");
        }
    }

    private static void assertValues(byte[] bytes, float... expected) {
        if (bytes.length != expected.length * Float.BYTES) throw new AssertionError("Byte length differs");
        var values = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder()).asFloatBuffer();
        for (float value : expected) {
            float actual = values.get();
            if (!Float.isFinite(actual) || Math.abs(actual - value) > 1e-5f) {
                throw new AssertionError("Expected " + value + ", got " + actual);
            }
        }
    }
}
