package io.github.pho001.synaptik.runtime;

import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.runtime.spi.BackendClient;
import io.github.pho001.synaptik.stablehlo.StableHloLowering;
import io.github.pho001.synaptik.stablehlo.StableHloModule;
import io.github.pho001.synaptik.stablehlo.StableHloTarget;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TraceEvent;
import io.github.pho001.synaptik.trace.TraceOutcome;
import io.github.pho001.synaptik.trace.TracePhase;
import org.junit.jupiter.api.Test;

import java.lang.reflect.Proxy;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class DeviceRuntimeTargetTest {
    private static final StableHloTarget BASE = new StableHloTarget("test", "cpu", "base", false);
    private static final StableHloTarget ALTERNATE = new StableHloTarget("test", "cpu", "alternate", false);

    @Test void refusesIncompatibleProfileBeforeNativeCompile() {
        var ordinals = new ArrayList<Integer>();
        var events = new ArrayList<TraceEvent>();
        var trace = TraceContext.of(events::add, Set.of(TracePhase.COMPILE));
        var graph = GraphCapture.capture(List.of(Tensor.scalar(ScalarValue.float32(3))));
        try (var runtime = runtime(ordinals, 1, trace)) {
            var selected = runtime.device();
            var module = StableHloLowering.lower(graph, ShapeBindings.empty(), selected.target(), TraceContext.disabled());
            var other = runtime.devices().getFirst();
            assertEquals(ALTERNATE, selected.target());
            assertEquals(BASE, other.target());

            var failure = assertThrows(IllegalArgumentException.class, () -> runtime.compile(module, other));
            assertTrue(failure.getMessage().contains(ALTERNATE.toString()));
            assertTrue(failure.getMessage().contains(BASE.toString()));
            assertEquals(List.of(), ordinals);
            assertEquals(List.of(TraceOutcome.FAILURE), events.stream().map(TraceEvent::outcome).toList());
            assertEquals(failure.getMessage(), events.getFirst().failure().orElseThrow().message());

            try (var function = runtime.compile(module)) {
                assertSame(selected, function.device());
                assertEquals(List.of(1), ordinals);
            }
        }
    }

    @Test void compilesForExplicitDeviceAndSharesOnlyLiveCodeOnThatDevice() {
        var ordinals = new ArrayList<Integer>();
        var graph = GraphCapture.capture(List.of(Tensor.scalar(ScalarValue.float32(3))));
        try (var runtime = runtime(ordinals, 0, TraceContext.disabled())) {
            var other = runtime.devices().getLast();
            var targeted = StableHloLowering.lower(graph, ShapeBindings.empty(), other.target(), TraceContext.disabled());
            assertThrows(IllegalArgumentException.class, () -> runtime.compile(targeted));
            try (var function = runtime.compile(targeted, other);
                 var shared = runtime.compile(targeted, other)) {
                assertSame(other, function.device());
                assertSame(other, shared.device());
                assertEquals(List.of(1), ordinals);
            }

            var portable = StableHloLowering.lower(graph);
            try (var first = runtime.compile(portable); var second = runtime.compile(portable, other)) {
                assertSame(runtime.device(), first.device());
                assertSame(other, second.device());
                assertEquals(List.of(1, 0, 1), ordinals);
            }
            try (var recompiled = runtime.compile(targeted, other)) {
                assertSame(other, recompiled.device());
                assertEquals(List.of(1, 0, 1, 1), ordinals);
            }
        }
    }

    private static DeviceRuntime runtime(List<Integer> ordinals, int defaultOrdinal, TraceContext trace) {
        var devices = List.of(new TestDevice(4, BASE), new TestDevice(7, ALTERNATE));
        var client = (BackendClient) Proxy.newProxyInstance(BackendClient.class.getClassLoader(),
                new Class<?>[]{BackendClient.class}, (proxy, method, args) -> switch (method.getName()) {
                    case "devices" -> devices;
                    case "platform" -> "test";
                    case "compile" -> {
                        int ordinal = (int) args[1];
                        ordinals.add(ordinal);
                        yield executable((StableHloModule) args[0], ordinal);
                    }
                    case "close" -> null;
                    default -> throw new AssertionError(method);
                });
        return new DeviceRuntime(client, defaultOrdinal, trace);
    }

    private record TestDevice(int id, StableHloTarget target) implements BackendClient.Device {
        @Override public String kind() { return "CPU"; }
    }

    private static BackendClient.Executable executable(StableHloModule module, int ordinal) {
        return new BackendClient.Executable() {
            private boolean closed;

            @Override public List<TensorDescriptor> inputs() { return module.inputs(); }
            @Override public List<TensorDescriptor> outputs() { return module.outputs(); }
            @Override public int deviceOrdinal() { return ordinal; }
            @Override public boolean isClosed() { return closed; }
            @Override public void close() { closed = true; }
        };
    }
}
