package io.github.pho001.synaptik.xla.execution;

import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.DeviceBuffer;
import io.github.pho001.synaptik.runtime.CompiledFunction;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.RuntimeDescriptor;
import io.github.pho001.synaptik.xla.XlaBackend;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.LinearOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.trace.*;
import io.github.pho001.synaptik.stablehlo.StableHloLowering;
import io.github.pho001.synaptik.stablehlo.StableHloModule;
import io.github.pho001.synaptik.stablehlo.StableHloTarget;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.api.parallel.ResourceLock;
import org.junit.jupiter.api.parallel.Resources;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

class XlaDevicesTest {
    private static final String METALJAX_LIBRARY = "synaptik.xla.metaljax.library";
    private static final String METALJAX_SHA256 = "synaptik.xla.metaljax.sha256";

    @TempDir Path directory;

    @Test
    void pinnedCpuDefaultAndImmutableOptionsRemainExplicit() {
        var two = XlaRuntimeOptions.cpu(2);
        var second = two.device(1);
        assertEquals(0, two.defaultOrdinal());
        assertEquals(1, second.defaultOrdinal());
        assertThrows(IllegalArgumentException.class, () -> XlaRuntimeOptions.cpu(0));
        assertThrows(IllegalArgumentException.class, () -> two.device(2));
        assertThrows(IllegalArgumentException.class, () -> two.device(-1));
        assertThrows(IllegalArgumentException.class, () -> XlaRuntimeOptions.plugin(Path.of("plugin"), "bad"));
        try (var runtime = XlaBackend.open()) {
            assertEquals(1, runtime.devices().size());
            assertEquals("cpu", runtime.device().platform().toLowerCase(java.util.Locale.ROOT));
            assertSame(runtime.devices().getFirst(), runtime.device());
            assertThrows(UnsupportedOperationException.class, () -> runtime.devices().clear());
        }
    }

    @Test
    @ResourceLock(Resources.SYSTEM_PROPERTIES)
    void detachedCpuFftUsesItsDeclaredProfileAndRejectsCompilationOnAnotherProfile() {
        var backend = new XlaBackend();
        var descriptor = backend.descriptor();
        assertEquals(List.of("cpu", "metal"), descriptor.targets().stream().map(RuntimeDescriptor.Target::deviceType).toList());
        var profiles = descriptor.targets().getFirst().profiles();
        var o3 = new StableHloTarget("xla", "cpu", "o3", true);
        var o2 = new StableHloTarget("xla", "cpu", "o2", true);
        assertEquals(List.of(new RuntimeDescriptor.Profile("LLVM O3", Map.of("optimization-level", "3"), o3),
                new RuntimeDescriptor.Profile("LLVM O2", Map.of("optimization-level", "2"), o2)), profiles);

        Tensor x = Tensor.input(DataType.FLOAT64, Shape.of(4, 1));
        Tensor spectrum = new TensorProducer(new LinearOperation.Fourier(4, false, true), List.of(x)).output(0);
        var graph = GraphCapture.capture(CaptureRequest.forward(List.of(spectrum)).withInputs(List.of(x)));
        var module = StableHloLowering.lower(graph, ShapeBindings.empty(), profiles.getLast().target(), TraceContext.disabled());
        assertTrue(module.text().contains("stablehlo.fft"));
        try (var runtime = XlaBackend.open(XlaRuntimeOptions.cpu(1).optimizationLevel(2));
             var function = runtime.compile(module)) {
            assertEquals(o2, runtime.device().target());
            var impulse = ByteBuffer.allocate(4 * Double.BYTES).order(ByteOrder.nativeOrder()).putDouble(1).array();
            var result = ByteBuffer.wrap(function.run(List.of(impulse)).getFirst()).order(ByteOrder.nativeOrder());
            for (int i = 0; i < 3; i++) {
                assertEquals(1.0, result.getDouble(), 1e-12);
                assertEquals(0.0, result.getDouble(), 1e-12);
            }
        }
        try (var runtime = backend.open(new RuntimeConfiguration("xla", "cpu", 0, profiles.getFirst().parameters()),
                TraceContext.disabled())) {
            assertEquals(o3, runtime.device().target());
            var rejected = assertThrows(IllegalArgumentException.class, () -> runtime.compile(module));
            assertTrue(rejected.getMessage().contains("o2"), rejected::getMessage);
            assertTrue(rejected.getMessage().contains("o3"), rejected::getMessage);
        }
    }

    @Test
    void physicalCpuPlacementCopyCacheAndUndonatedOwnership() {
        var events = new ArrayList<TraceEvent>();
        DeviceBuffer survivor;
        CompiledFunction invalidated;
        try (var runtime = XlaBackend.open(XlaRuntimeOptions.cpu(2).device(1), TraceContext.of(events::add))) {
            assertEquals(2, runtime.devices().size());
            var zero = runtime.devices().get(0);
            var one = runtime.devices().get(1);
            assertNotEquals(zero.id(), one.id());
            assertSame(one, runtime.device());
            assertEquals(zero.target(), one.target());
            var module = square(one.target());
            try (var first = runtime.compile(module, zero);
                 var second = runtime.compile(module);
                 var shared = runtime.compile(module, one);
                 var input = runtime.upload(module.inputs().getFirst(), floats(2, -3));
                 var copied = runtime.copy(input, zero)) {
                assertSame(one, input.device());
                assertSame(zero, copied.device());
                assertSame(one, second.device());
                assertSame(zero, first.device());
                assertArrayEquals(floats(2, -3), copied.toHost());
                assertThrows(IllegalArgumentException.class, () -> first.execute(List.of(input)));
                assertThrows(IllegalArgumentException.class, () -> second.execute(List.of(copied)));
                try (var retained = runtime.copy(input, one)) {
                    assertSame(one, retained.device());
                    assertArrayEquals(floats(2, -3), retained.toHost());
                }
                try (var a = first.execute(List.of(copied)); var b = second.execute(List.of(input))) {
                    assertSame(zero, a.outputs().getFirst().device());
                    assertSame(one, b.outputs().getFirst().device());
                    assertArrayEquals(floats(4, 9), a.outputs().getFirst().toHost());
                    assertArrayEquals(floats(4, 9), b.outputs().getFirst().toHost());
                    survivor = a.outputs().getFirst().retain();
                }
                // Host convenience must upload onto the function's device, not runtime default.
                assertArrayEquals(floats(16, 25), first.run(List.of(floats(4, 5))).getFirst());
                assertArrayEquals(floats(2, -3), input.toHost());
                assertArrayEquals(floats(2, -3), copied.toHost());
            }
            assertArrayEquals(floats(4, 9), survivor.toHost());
            invalidated = runtime.compile(module, zero);
        }
        assertTrue(survivor.isClosed());
        assertTrue(invalidated.isClosed());
        survivor.close();
        invalidated.close();
        var compilations = events.stream().filter(e -> e.phase() == TracePhase.COMPILE)
                .map(e -> (TracePayload.Compilation) e.payload().orElseThrow()).toList();
        assertEquals(List.of(TraceCacheStatus.MISS, TraceCacheStatus.MISS, TraceCacheStatus.HIT, TraceCacheStatus.MISS),
                compilations.stream().map(TracePayload.Compilation::cacheStatus).toList());
        assertNotEquals(compilations.get(0).executableId(), compilations.get(1).executableId());
        assertEquals(compilations.get(1).executableId(), compilations.get(2).executableId());
        var transfers = events.stream().filter(e -> e.phase() == TracePhase.DEVICE_TO_DEVICE).toList();
        assertEquals(1, transfers.size());
        assertEquals(TraceOutcome.SUCCESS, transfers.getFirst().outcome());
    }

    @Test
    void devicesAndBuffersCannotCrossClientBoundaries() {
        try (var a = XlaBackend.open(XlaRuntimeOptions.cpu(2)); var b = XlaBackend.open(XlaRuntimeOptions.cpu(2));
             var function = a.compile(square(a.device().target()));
             var input = b.upload(function.module().inputs().getFirst(), floats(2, 3))) {
            var module = function.module();
            assertThrows(IllegalArgumentException.class, () -> a.compile(module, b.device()));
            assertThrows(IllegalArgumentException.class, () -> a.upload(b.device(), module.inputs().getFirst(), floats(2, 3)));
            assertThrows(IllegalArgumentException.class, () -> a.copy(input, a.devices().get(1)));
            assertThrows(IllegalArgumentException.class, () -> b.copy(input, a.devices().get(1)));
            assertThrows(IllegalArgumentException.class, () -> function.execute(List.of(input)));
        }
    }

    @Test
    void statePlacementUpdatesProjectionAndReplacementRemainOnSelectedDevice() {
        try (var runtime = XlaBackend.open(XlaRuntimeOptions.cpu(2).device(1))) {
            stateScenario(runtime);
        }
    }

    @Test
    void pluginHashMustMatchBeforeNativeLoading() throws Exception {
        var path = directory.resolve("not-a-plugin.dylib");
        Files.writeString(path, "not executable");
        var failure = assertThrows(IllegalArgumentException.class,
                () -> XlaBackend.open(XlaRuntimeOptions.plugin(path, "0".repeat(64))));
        assertTrue(failure.getMessage().contains("SHA-256"));
    }

    @Test
    @ResourceLock(Resources.SYSTEM_PROPERTIES)
    void metaljaxProfileIsColdCanonicalAndCannotAuthorizeACheckpointLibrary() throws Exception {
        var backend = new XlaBackend();
        var library = directory.resolve("not-a-plugin.dylib");
        var digest = "AB".repeat(32);
        var previousLibrary = System.clearProperty(METALJAX_LIBRARY);
        var previousDigest = System.clearProperty(METALJAX_SHA256);
        try {
            var descriptor = backend.descriptor();
            assertTrue(descriptor.version().endsWith("/" + RuntimeDescriptor.resourceVersion(XlaBackend.class,
                    "/io/github/pho001/synaptik/xla/internal/native/toolchain.properties",
                    "/io/github/pho001/synaptik/xla/internal/native/graft-metal.properties")));
            var graftTarget = new StableHloTarget("xla", "metal", "graft", false);
            var metaljaxTarget = new StableHloTarget("xla", "metal", "metaljax-" + digest.toLowerCase(Locale.ROOT), false);
            assertEquals(List.of(new RuntimeDescriptor.Profile("Default", Map.of(), graftTarget)), metalProfiles(descriptor));

            System.setProperty(METALJAX_LIBRARY, directory.resolve("missing/../not-a-plugin.dylib").toString());
            System.setProperty(METALJAX_SHA256, digest);
            assertFalse(Files.exists(library));
            var configured = backend.descriptor();
            var metal = configured.targets().getLast();
            assertTrue(metal.pinned(Map.of("library", "explicit")));
            assertTrue(metal.pinned(Map.of("sha256", digest)));
            assertFalse(metal.pinned(Map.of()));
            assertEquals(new RuntimeConfiguration("xla", "cpu", 0, configured.targets().getFirst().profiles().getFirst().parameters()),
                    metal.tuningReference().orElseThrow());
            var profiles = metalProfiles(configured);
            assertEquals(List.of(new RuntimeDescriptor.Profile("Graft", Map.of(), graftTarget),
                    new RuntimeDescriptor.Profile("metaljax",
                            Map.of("library", library.toString(), "sha256", digest.toLowerCase(Locale.ROOT)), metaljaxTarget)), profiles);
            var saved = new RuntimeConfiguration("xla", "metal", 0, profiles.getLast().parameters());

            System.clearProperty(METALJAX_LIBRARY);
            System.clearProperty(METALJAX_SHA256);
            assertEquals(descriptor, backend.descriptor());
            assertMetalRejection(backend, saved, "do not match the process opt-in");
            System.setProperty(METALJAX_LIBRARY, library.toString());
            System.setProperty(METALJAX_SHA256, "0".repeat(64));
            var changedTarget = metalProfiles(backend.descriptor()).getLast().target();
            assertFalse(changedTarget.accepts(square(profiles.getLast().target()).target()),
                    "Changing the admitted plugin digest must invalidate the previous module's target");
            assertMetalRejection(backend, saved, "do not match the process opt-in");
            System.setProperty(METALJAX_SHA256, digest);
            Files.writeString(library, "not executable");
            assertMetalRejection(backend, saved, "SHA-256 mismatch");
        } finally {
            restoreProperty(METALJAX_LIBRARY, previousLibrary);
            restoreProperty(METALJAX_SHA256, previousDigest);
        }
    }

    @Test
    @ResourceLock(Resources.SYSTEM_PROPERTIES)
    void malformedMetaljaxPropertiesFailDuringColdDiscovery() {
        var backend = new XlaBackend();
        var previousLibrary = System.clearProperty(METALJAX_LIBRARY);
        var previousDigest = System.clearProperty(METALJAX_SHA256);
        try {
            System.setProperty(METALJAX_LIBRARY, directory.resolve("missing.dylib").toString());
            assertTrue(assertThrows(IllegalArgumentException.class, backend::descriptor)
                    .getMessage().contains(METALJAX_SHA256));
            System.clearProperty(METALJAX_LIBRARY);
            System.setProperty(METALJAX_SHA256, "0".repeat(64));
            assertTrue(assertThrows(IllegalArgumentException.class, backend::descriptor)
                    .getMessage().contains(METALJAX_LIBRARY));

            System.setProperty(METALJAX_LIBRARY, "relative.dylib");
            assertTrue(assertThrows(IllegalArgumentException.class, backend::descriptor)
                    .getMessage().contains("absolute library path"));
            System.setProperty(METALJAX_LIBRARY, directory.resolve("bad") + "\0path");
            assertThrows(IllegalArgumentException.class, backend::descriptor);
            System.setProperty(METALJAX_LIBRARY, directory.getRoot().toString());
            assertTrue(assertThrows(IllegalArgumentException.class, backend::descriptor)
                    .getMessage().contains("filesystem root"));
            System.setProperty(METALJAX_LIBRARY, directory.resolve("missing.dylib").toString());
            System.setProperty(METALJAX_SHA256, "g".repeat(64));
            assertTrue(assertThrows(IllegalArgumentException.class, backend::descriptor)
                    .getMessage().contains("SHA-256 hex digest"));
        } finally {
            restoreProperty(METALJAX_LIBRARY, previousLibrary);
            restoreProperty(METALJAX_SHA256, previousDigest);
        }
    }

    @Test
    void metaljaxRejectsGraftOptionsAndInvalidSelectionsBeforeTouchingLibrary() {
        var backend = new XlaBackend();
        var libraryOnly = RuntimeConfiguration.metal("xla").option("library", directory.resolve("missing.dylib").toString());
        var candidate = libraryOnly.option("sha256", "0".repeat(64));
        assertMetalRejection(backend, libraryOnly, "requires library and sha256");
        assertMetalRejection(backend, RuntimeConfiguration.metal("xla").option("sha256", "0".repeat(64)),
                "requires library and sha256");
        assertMetalRejection(backend, candidate.device(1), "requires device ordinal zero");
        assertMetalRejection(backend, candidate.option("unrelated", "ignored"), "Unsupported XLA runtime option");
        for (String allocatorOption : List.of("allocator", "memory-fraction", "preallocate")) {
            assertMetalRejection(backend, candidate.option(allocatorOption, "invalid"), "Graft allocator options");
        }
        assertMetalRejection(backend, libraryOnly.device(1).option("allocator", "invalid"), "Graft allocator options");
    }

    @Test
    @ResourceLock(Resources.SYSTEM_PROPERTIES)
    void metaljaxRejectsRealNonMetalPlugin() {
        String library = System.getenv("SYNAPTIK_PJRT_PLUGIN");
        String digest = System.getenv("SYNAPTIK_PJRT_SHA256");
        String platform = System.getenv("SYNAPTIK_PJRT_PLATFORM");
        assumeTrue(library != null && digest != null && platform != null && !platform.equalsIgnoreCase("metal"),
                "No real non-Metal PJRT plugin supplied");
        var candidate = RuntimeConfiguration.metal("xla")
                .option("library", Path.of(library).toAbsolutePath().toString()).option("sha256", digest);
        var previousLibrary = System.setProperty(METALJAX_LIBRARY, candidate.options().get("library"));
        var previousDigest = System.setProperty(METALJAX_SHA256, digest);
        try {
            assertMetalRejection(new XlaBackend(), candidate, "requires PJRT platform metal, got ");
        } finally {
            restoreProperty(METALJAX_LIBRARY, previousLibrary);
            restoreProperty(METALJAX_SHA256, previousDigest);
        }
    }

    private static List<RuntimeDescriptor.Profile> metalProfiles(RuntimeDescriptor descriptor) {
        return descriptor.targets().stream().filter(target -> target.deviceType().equals("metal"))
                .findFirst().orElseThrow().profiles();
    }

    private static void restoreProperty(String name, String previous) {
        if (previous == null) System.clearProperty(name);
        else System.setProperty(name, previous);
    }

    private static void assertMetalRejection(XlaBackend backend, RuntimeConfiguration candidate, String message) {
        var rejection = assertThrows(IllegalArgumentException.class, () -> {
            try (var runtime = backend.open(candidate, TraceContext.disabled())) {
                fail("Unexpected admitted platform: " + runtime.device().platform());
            }
        });
        assertTrue(rejection.getMessage().contains(message), rejection::getMessage);
    }

    /**
     * Opt-in actual plugin integration, including GPU math, gradients and a state transition.
     * Set SYNAPTIK_PJRT_PLUGIN, SYNAPTIK_PJRT_SHA256 and SYNAPTIK_PJRT_PLATFORM to the real inputs.
     * For Apple's older Metal plugin also export ENABLE_PJRT_COMPATIBILITY=1 before JVM startup.
     * A CPU plugin is allowed only when the expected platform explicitly says CPU, never GPU proof.
     */
    @Test
    void externalPluginExecutesOnItsDeclaredRealPlatform() {
        String library = System.getenv("SYNAPTIK_PJRT_PLUGIN");
        String digest = System.getenv("SYNAPTIK_PJRT_SHA256");
        String platform = System.getenv("SYNAPTIK_PJRT_PLATFORM");
        assumeTrue(library != null && digest != null && platform != null, "No real PJRT plugin supplied");
        try (var runtime = XlaBackend.open(XlaRuntimeOptions.plugin(Path.of(library), digest))) {
            assertFalse(runtime.devices().isEmpty());
            var platformId = platform.toLowerCase(Locale.ROOT);
            assertEquals(platformId, runtime.device().platform().toLowerCase(Locale.ROOT));
            assertEquals(new StableHloTarget("xla", platformId, "plugin-" + digest.toLowerCase(Locale.ROOT), false),
                    runtime.device().target());
            Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(2));
            Tensor y = x.mul(x);
            var module = StableHloLowering.lower(GraphCapture.capture(
                    CaptureRequest.withGradients(List.of(y), y.sum(), List.of(x)).withInputs(List.of(x))),
                    ShapeBindings.empty(), runtime.device().target(), TraceContext.disabled());
            try (var function = runtime.compile(module);
                 var input = runtime.upload(x.descriptor(), floats(2, -3));
                 var result = function.execute(List.of(input))) {
                assertSame(runtime.device(), result.outputs().getFirst().device());
                assertArrayEquals(floats(4, 9), result.forwardOutputs().getFirst().toHost());
                assertArrayEquals(floats(4, -6), result.gradient(0, 0).toHost());
                assertArrayEquals(floats(2, -3), input.toHost());
            }
            stateScenario(runtime);
            nativeExtremaScenario(runtime);
        }
    }

    private static void nativeExtremaScenario(DeviceRuntime runtime) {
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(6));
        Tensor relu = x.relu();
        var zero = ScalarValue.float32(0);
        List<Tensor> outputs = List.of(x.minimum(zero), x.maximum(zero),
                x.clamp(ScalarValue.float32(-1), ScalarValue.float32(1)), relu, x.min(), x.max(),
                relu.sum().backward().get(x), x.isNaN(), x.isInf(), x.isFinite());
        var module = StableHloLowering.lower(GraphCapture.capture(CaptureRequest.forward(outputs).withInputs(List.of(x))),
                ShapeBindings.empty(), runtime.device().target(), TraceContext.disabled());
        float n = Float.NaN, negative = Float.NEGATIVE_INFINITY, positive = Float.POSITIVE_INFINITY;
        float[][] expected = {{n, negative, 0, 0, 0, 0}, {n, 0, 0, 0, 2, positive},
                {n, -1, 0, 0, 1, 1}, {n, 0, 0, 0, 2, positive}, {n}, {n}, {0, 0, 0, 0, 1, 1}};
        try (var function = runtime.compile(module)) {
            var actual = function.run(List.of(floats(n, negative, -0.0f, 0, 2, positive)));
            for (int output = 0; output < expected.length; output++) {
                var values = ByteBuffer.wrap(actual.get(module.forwardResults().get(output))).order(ByteOrder.nativeOrder());
                for (float value : expected[output]) {
                    float observed = values.getFloat();
                    if (Float.isNaN(value)) assertTrue(Float.isNaN(observed), "NaN output " + output);
                    else if (value == 0) assertTrue(observed == 0, "Zero output " + output);
                    else assertEquals(value, observed, 0, "Output " + output);
                }
            }
            assertArrayEquals(new byte[]{1, 0, 0, 0, 0, 0}, actual.get(module.forwardResults().get(7)));
            assertArrayEquals(new byte[]{0, 1, 0, 0, 0, 1}, actual.get(module.forwardResults().get(8)));
            assertArrayEquals(new byte[]{0, 0, 1, 1, 1, 0}, actual.get(module.forwardResults().get(9)));
        }
    }

    private static void stateScenario(DeviceRuntime runtime) {
        Tensor state = Tensor.input(DataType.FLOAT32, Shape.of(2));
        Tensor x = Tensor.input(state.descriptor());
        Tensor next = state.add(x);
        var schema = new StateSchema(List.of(new StateEntry("value", StateRole.BUFFER, state.descriptor())));
        var module = StableHloLowering.lower(StateCapture.capture(CaptureRequest.forward(List.of(next))
                        .withInputs(List.of(state, x)), schema, Map.of("value", state), Map.of("value", next)),
                ShapeBindings.empty(), runtime.device().target(), TraceContext.disabled());
        var snapshot = StateSnapshot.of(schema, Map.of("value", floats(1, 2)));
        try (var function = runtime.compile(module); var previous = runtime.uploadState(snapshot);
             var input = runtime.upload(x.descriptor(), floats(3, 4));
             var result = function.execute(previous, List.of(input));
             var empty = result.nextState().project(new StateSchema(List.of()))) {
            assertSame(runtime.device(), function.device());
            assertSame(runtime.device(), previous.device());
            assertSame(runtime.device(), result.nextState().device());
            assertSame(runtime.device(), empty.device());
            assertArrayEquals(floats(4, 6), result.outputs().getFirst().toHost());
            try (var old = previous.retain("value"); var updated = result.nextState().retain("value")) {
                assertArrayEquals(floats(1, 2), old.toHost());
                assertArrayEquals(floats(4, 6), updated.toHost());
            }
            if (runtime.devices().size() > 1) {
                var other = runtime.devices().stream().filter(d -> d != runtime.device()).findFirst().orElseThrow();
                try (var foreignInput = runtime.copy(input, other);
                     var otherState = runtime.uploadState(other, snapshot);
                     var otherFunction = runtime.compile(module, other)) {
                    assertThrows(IllegalArgumentException.class, () -> previous.withValue("value", foreignInput));
                    assertThrows(IllegalArgumentException.class, () -> function.execute(otherState, List.of(input)));
                    assertThrows(IllegalArgumentException.class, () -> function.execute(previous, List.of(foreignInput)));
                    try (var output = otherFunction.execute(otherState, List.of(foreignInput))) {
                        assertSame(other, output.nextState().device());
                        assertArrayEquals(floats(4, 6), output.outputs().getFirst().toHost());
                    }
                }
            }
        }
    }

    private static StableHloModule square(StableHloTarget target) {
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(2));
        return StableHloLowering.lower(GraphCapture.capture(CaptureRequest.forward(List.of(x.mul(x))).withInputs(List.of(x))),
                ShapeBindings.empty(), target, TraceContext.disabled());
    }

    private static byte[] floats(float... values) {
        var bytes = ByteBuffer.allocate(values.length * Float.BYTES).order(ByteOrder.nativeOrder());
        for (float value : values) bytes.putFloat(value);
        return bytes.array();
    }
}
