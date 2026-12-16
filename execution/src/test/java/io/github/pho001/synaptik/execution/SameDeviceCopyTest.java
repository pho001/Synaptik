package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.runtime.DeviceBuffer;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TraceEvent;
import io.github.pho001.synaptik.trace.TracePhase;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.ArrayList;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

class SameDeviceCopyTest {
    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void sameDeviceCopyKeepsBytesAfterSourceClosesAndDoesNotTransfer(String provider) {
        var events = new ArrayList<TraceEvent>();
        var trace = TraceContext.of(events::add, Set.of(TracePhase.DEVICE_TO_DEVICE));
        var cpu = RuntimeConfiguration.cpu(provider);
        var value = HostValue.longs(Shape.of(2), Long.MIN_VALUE, 9_007_199_254_740_993L);
        try (var runtime = Runtimes.open(cpu, trace); var foreign = Runtimes.open(cpu)) {
            var source = runtime.upload(value.descriptor(), value.data());
            DeviceBuffer copy;
            try (source) {
                assertThrows(IllegalArgumentException.class, () -> runtime.copy(source, foreign.device()));
                assertThrows(IllegalArgumentException.class, () -> foreign.copy(source, foreign.device()));
                copy = runtime.copy(source, source.device());
            }
            try (copy) {
                assertThrows(IllegalStateException.class, () -> runtime.copy(source, runtime.device()));
                assertSame(runtime.device(), copy.device());
                assertArrayEquals(value.toByteArray(), copy.toHost());
            }
            assertTrue(events.isEmpty(), () -> "Unexpected transfers: " + events);
        }
    }
}
