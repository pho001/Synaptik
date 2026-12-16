package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TraceEvent;
import io.github.pho001.synaptik.trace.TraceOutcome;
import io.github.pho001.synaptik.trace.TracePayload;
import io.github.pho001.synaptik.trace.TracePhase;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.ArrayList;
import java.util.List;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static org.junit.jupiter.api.Assertions.*;

class DeviceReadbackTest {
    @ParameterizedTest
    @CsvSource({"xla, 0", "xla, 2", "iree, 0", "iree, 2"})
    void readsExactBytesThroughOneTransferPerCall(String backend, int length) {
        var descriptor = new TensorDescriptor(DataType.INT64, Shape.of(length));
        var data = MemorySegment.ofArray(length == 0 ? new long[0] : new long[]{(1L << 53) + 1, Long.MIN_VALUE + 3});
        byte[] expected = data.toArray(JAVA_BYTE);
        var events = new ArrayList<TraceEvent>();
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend), TraceContext.of(events::add));
             var buffer = runtime.upload(descriptor, data);
             var arena = Arena.ofConfined()) {
            byte[] readback = buffer.toHost();
            assertArrayEquals(expected, readback);
            assertTransfers(events, expected.length, 1);
            if (readback.length != 0) readback[0] ^= (byte) 0xff;

            var backing = arena.allocate(expected.length + 2L * Long.BYTES, Long.BYTES).fill((byte) 0x5a);
            var destination = backing.asSlice(Long.BYTES, expected.length);
            buffer.copyTo(destination);
            assertArrayEquals(expected, destination.toArray(JAVA_BYTE));
            assertEquals((byte) 0x5a, backing.get(JAVA_BYTE, Long.BYTES - 1));
            assertEquals((byte) 0x5a, backing.get(JAVA_BYTE, Long.BYTES + expected.length));
            assertTransfers(events, expected.length, 2);
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void rejectsWrongSizeAndReadOnlyDestinationsWithoutChangingHostOrDevice(String backend) {
        var descriptor = new TensorDescriptor(DataType.INT64, Shape.scalar());
        var data = MemorySegment.ofArray(new long[]{(1L << 53) + 1});
        var events = new ArrayList<TraceEvent>();
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend), TraceContext.of(events::add));
             var buffer = runtime.upload(descriptor, data)) {
            var destination = MemorySegment.ofArray(new long[]{-1});
            byte[] initial = destination.toArray(JAVA_BYTE);
            assertThrows(IllegalArgumentException.class, () -> buffer.copyTo(destination.asSlice(0, 7)));
            assertThrows(IllegalArgumentException.class, () -> buffer.copyTo(destination.asReadOnly()));
            assertArrayEquals(initial, destination.toArray(JAVA_BYTE));
            buffer.copyTo(destination);
            assertArrayEquals(data.toArray(JAVA_BYTE), destination.toArray(JAVA_BYTE));
            assertEquals(List.of(TraceOutcome.FAILURE, TraceOutcome.FAILURE, TraceOutcome.SUCCESS),
                    events.stream().filter(event -> event.phase() == TracePhase.DEVICE_TO_HOST).map(TraceEvent::outcome).toList());
        }
    }

    private static void assertTransfers(List<TraceEvent> events, int bytes, int count) {
        var transfers = events.stream().filter(event -> event.phase() == TracePhase.DEVICE_TO_HOST).toList();
        assertEquals(count, transfers.size());
        var last = transfers.getLast();
        assertEquals(TraceOutcome.SUCCESS, last.outcome());
        assertEquals(bytes, ((TracePayload.Transfer) last.payload().orElseThrow()).byteCount());
    }
}
