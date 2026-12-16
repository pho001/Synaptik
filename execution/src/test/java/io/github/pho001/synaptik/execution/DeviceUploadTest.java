package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TracePhase;
import java.lang.foreign.MemorySegment;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class DeviceUploadTest {
    @ParameterizedTest @ValueSource(strings = {"xla", "iree"})
    void deviceBuffersAndNamedStateUseExactlyTheCanonicalSnapshotLanes(String provider) {
        var integer = new TensorDescriptor(NarrowInteger.INT4, Shape.of(2));
        var bool = new TensorDescriptor(DataType.BOOL, Shape.of(2));
        var encoded = new TensorDescriptor(EncodedDataType.FLOAT4E2M1, Shape.of(2));
        var schema = new StateSchema(List.of(
                new StateEntry("integer", StateRole.BUFFER, integer), new StateEntry("bool", StateRole.BUFFER, bool),
                new StateEntry("encoded", StateRole.BUFFER, encoded)));
        var ints = MemorySegment.ofArray(new int[]{-8, 7});
        var bools = MemorySegment.ofArray(new byte[]{0, 1});
        var codes = MemorySegment.ofArray(new int[]{8, 15});
        var values = Map.of("integer", ints, "bool", bools, "encoded", codes);
        var snapshot = StateSnapshot.copyOf(schema, values);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
             var intBuffer = runtime.upload(integer, ints);
             var boolBuffer = runtime.upload(bool, bools);
             var codeBuffer = runtime.upload(encoded, codes);
             var state = runtime.uploadState(schema, values);
             var imported = runtime.uploadState(snapshot)) {
            assertArrayEquals(ints.toArray(JAVA_BYTE), intBuffer.toHost());
            assertArrayEquals(bools.toArray(JAVA_BYTE), boolBuffer.toHost());
            assertArrayEquals(codes.toArray(JAVA_BYTE), codeBuffer.toHost());
            for (var actual : List.of(state.snapshot(), imported.snapshot())) {
                for (var entry : schema.entries())
                    assertArrayEquals(values.get(entry.name()).toArray(JAVA_BYTE), actual.data(entry.name()).toArray(JAVA_BYTE));
            }

            var overflow = MemorySegment.ofArray(new int[]{-8, 8});
            var nonBool = MemorySegment.ofArray(new byte[]{0, 2});
            var nonCode = MemorySegment.ofArray(new int[]{8, 16});
            var invalid = Map.of("integer", overflow, "bool", nonBool, "encoded", nonCode);
            for (var entry : schema.entries()) {
                var source = invalid.get(entry.name());
                var singleInvalid = new HashMap<>(values);
                singleInvalid.put(entry.name(), source);
                assertThrows(IllegalArgumentException.class, () -> HostValue.copyOf(entry.descriptor(), source));
                assertThrows(IllegalArgumentException.class, () -> StateSnapshot.copyOf(schema, singleInvalid));
                assertThrows(IllegalArgumentException.class, () -> runtime.upload(entry.descriptor(), source));
                assertThrows(IllegalArgumentException.class, () -> runtime.uploadState(schema, singleInvalid));
            }
        }
    }

    @ParameterizedTest @ValueSource(strings = {"xla", "iree"})
    void snapshotKeepsRawFloatBytesAndEmptyStateAfterRuntimeCloses(String provider) {
        var schema = new StateSchema(List.of(
                new StateEntry("stats", StateRole.BUFFER, new TensorDescriptor(DataType.FLOAT32, Shape.of(2))),
                new StateEntry("empty", StateRole.BUFFER, new TensorDescriptor(DataType.FLOAT32, Shape.of(0))),
                new StateEntry("count", StateRole.BUFFER, new TensorDescriptor(DataType.INT64, Shape.scalar()))));
        var values = Map.of(
                "stats", MemorySegment.ofArray(new int[]{0x7fc01234, 0x80000000}),
                "empty", MemorySegment.ofArray(new byte[0]),
                "count", MemorySegment.ofArray(new long[]{(1L << 53) + 1}));
        StateSnapshot detached;
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
             var state = runtime.uploadState(schema, values)) {
            detached = state.snapshot();
        }

        assertEquals(schema, detached.schema());
        for (var entry : schema.entries()) {
            assertArrayEquals(values.get(entry.name()).toArray(JAVA_BYTE), detached.data(entry.name()).toArray(JAVA_BYTE),
                    entry.name());
        }
    }

    @ParameterizedTest @ValueSource(strings = {"xla", "iree"})
    void stateUsesTheAdmittedSegmentsEvenIfATraceCallbackReplacesAMapValue(String provider) {
        var first = new StateEntry("first", StateRole.BUFFER, new TensorDescriptor(DataType.FLOAT32, Shape.scalar()));
        var second = new StateEntry("second", StateRole.BUFFER, new TensorDescriptor(EncodedDataType.FLOAT4E2M1, Shape.scalar()));
        var schema = new StateSchema(List.of(first, second));
        var admitted = MemorySegment.ofArray(new int[]{15});
        var invalid = MemorySegment.ofArray(new int[]{16});
        var sources = new HashMap<>(Map.of("first", MemorySegment.ofArray(new float[]{3}), "second", admitted));
        var trace = TraceContext.of(event -> {
            if (event.phase() == TracePhase.HOST_TO_DEVICE) sources.put("second", invalid);
        });
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider), trace);
             var state = runtime.uploadState(schema, sources)) {
            assertArrayEquals(invalid.toArray(JAVA_BYTE), sources.get("second").toArray(JAVA_BYTE));
            assertArrayEquals(admitted.toArray(JAVA_BYTE), state.snapshot().data("second").toArray(JAVA_BYTE));
        }
    }
}
