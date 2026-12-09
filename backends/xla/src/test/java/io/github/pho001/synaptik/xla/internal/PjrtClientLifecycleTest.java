package io.github.pho001.synaptik.xla.internal;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;
import java.util.concurrent.Executors;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static java.lang.foreign.ValueLayout.JAVA_INT_UNALIGNED;
import static java.lang.foreign.ValueLayout.JAVA_LONG;
import static org.junit.jupiter.api.Assertions.*;

class PjrtClientLifecycleTest {
    @Test
    void reusesUndonatedAliasesAcrossThreadsAndExecutableLifetime() throws Exception {
        String module = """
                module {
                  func.func public @main(%a: tensor<i64>, %b: tensor<i64>) -> (tensor<i64>, tensor<i64>, tensor<i64>) {
                    %sum = stablehlo.add %a, %b : tensor<i64>
                    return %sum, %a, %a : tensor<i64>, tensor<i64>, tensor<i64>
                  }
                }
                """;
        var scalar = new TensorDescriptor(DataType.INT64, Shape.scalar());
        try (var client = PjrtClient.open(); var worker = Executors.newSingleThreadExecutor()) {
            var executable = client.compile(module, List.of(scalar, scalar), List.of(scalar, scalar, scalar));
            PjrtClient.Buffer input;
            try (var source = Arena.ofConfined()) {
                var data = source.allocate(JAVA_LONG);
                data.set(JAVA_LONG, 0, 21);
                input = client.upload(scalar, data);
            }
            var first = worker.submit(() -> client.execute(executable, List.of(input, input))).get();
            var second = client.execute(executable, List.of(first.getFirst(), first.getFirst()));
            first.get(1).close();
            first.get(1).close();
            assertEquals(21, scalar(client.download(first.get(2))));
            assertEquals(21, scalar(client.download(input)), "Repeated arguments and aliased outputs cannot donate inputs");
            executable.close();
            assertEquals(42, scalar(client.download(first.getFirst())));
            assertEquals(84, scalar(client.download(second.getFirst())));
            assertEquals(42, scalar(client.download(second.get(1))));
            assertThrows(IllegalStateException.class, () -> client.execute(executable, List.of(input, input)));
            client.close();
            assertTrue(client.isClosed());
            assertTrue(input.isClosed());
            assertTrue(executable.isClosed());
            for (var buffer : first) assertTrue(buffer.isClosed());
            for (var buffer : second) assertTrue(buffer.isClosed());
            input.close();
            executable.close();
            assertThrows(IllegalStateException.class, () -> client.download(second.getFirst()));
        }
    }

    @Test
    void transfersTypedHeapAndUnalignedNativeSegmentsInRowMajorOrder() throws Exception {
        String module = """
                module {
                  func.func public @main(%a: tensor<2x3xi32>) -> tensor<3x2xi32> {
                    %t = stablehlo.transpose %a, dims = [1, 0] : (tensor<2x3xi32>) -> tensor<3x2xi32>
                    %sum = stablehlo.add %t, %t : tensor<3x2xi32>
                    return %sum : tensor<3x2xi32>
                  }
                }
                """;
        var inputDescriptor = new TensorDescriptor(DataType.INT32, Shape.of(2, 3));
        var outputDescriptor = new TensorDescriptor(DataType.INT32, Shape.of(3, 2));
        try (var client = PjrtClient.open(); var arena = Arena.ofConfined(); var worker = Executors.newSingleThreadExecutor();
             var executable = client.compile(module, List.of(inputDescriptor), List.of(outputDescriptor));
             var input = client.upload(inputDescriptor, MemorySegment.ofArray(new int[]{1, 2, 3, 4, 5, 6}))) {
            var result = client.execute(executable, List.of(input)).getFirst();
            var storage = arena.allocate(26, 1);
            storage.fill((byte) 0x5a);
            var nativeDestination = storage.asSlice(1, 24);
            client.download(result, nativeDestination);
            int[] expected = {2, 8, 4, 10, 6, 12};
            for (int i = 0; i < expected.length; i++) {
                assertEquals(expected[i], storage.get(JAVA_INT_UNALIGNED, 1L + i * 4L));
            }
            assertEquals((byte) 0x5a, storage.get(JAVA_BYTE, 0));
            assertEquals((byte) 0x5a, storage.get(JAVA_BYTE, 25));
            var heap = new int[6];
            client.download(result, MemorySegment.ofArray(heap));
            assertArrayEquals(expected, heap);
            assertThrows(IllegalArgumentException.class,
                    () -> client.download(result, MemorySegment.ofArray(new int[6]).asReadOnly()));
            assertThrows(IllegalArgumentException.class,
                    () -> client.download(result, nativeDestination.asReadOnly()));
            worker.submit(() -> {
                assertThrows(WrongThreadException.class, () -> client.download(result, nativeDestination));
                assertThrows(WrongThreadException.class, () -> client.upload(inputDescriptor, nativeDestination));
            }).get();
            assertThrows(IllegalArgumentException.class,
                    () -> client.download(result, MemorySegment.ofArray(new byte[23])));
            assertThrows(IllegalArgumentException.class,
                    () -> client.upload(inputDescriptor, MemorySegment.ofArray(new byte[23])));
            var closedArena = Arena.ofConfined();
            var closedSegment = closedArena.allocate(24);
            closedArena.close();
            assertThrows(IllegalStateException.class, () -> client.download(result, closedSegment));
            assertThrows(IllegalStateException.class, () -> client.upload(inputDescriptor, closedSegment));
            assertArrayEquals(expected, heap, "Rejected transfers cannot mutate a previous destination");
        }
    }

    @Test
    void rejectsForeignOwnersAndInvalidOutputMetadataWithoutPoisoningClient() {
        String module = """
                module {
                  func.func public @main(%a: tensor<i64>) -> tensor<i64> {
                    %negative = stablehlo.negate %a : tensor<i64>
                    return %negative : tensor<i64>
                  }
                }
                """;
        var scalar = new TensorDescriptor(DataType.INT64, Shape.scalar());
        var wrongType = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());
        var wrongShape = new TensorDescriptor(DataType.INT64, Shape.of(1));
        try (var first = PjrtClient.open(); var second = PjrtClient.open()) {
            assertThrows(IllegalArgumentException.class, () -> first.compile(module, List.of(scalar), List.of()));
            assertThrows(IllegalArgumentException.class, () -> first.compile(module, List.of(scalar), List.of(wrongType)));
            assertThrows(IllegalArgumentException.class, () -> first.compile(module, List.of(scalar), List.of(wrongShape)));
            try (var executable = first.compile(module, List.of(scalar), List.of(scalar));
                 var input = first.upload(scalar, MemorySegment.ofArray(new long[]{7}));
                 var foreign = second.upload(scalar, MemorySegment.ofArray(new long[]{9}))) {
                assertThrows(IllegalArgumentException.class, () -> first.execute(executable, List.of(foreign)));
                assertThrows(IllegalArgumentException.class, () -> second.execute(executable, List.of(input)));
                assertThrows(IllegalArgumentException.class, () -> first.download(foreign));
                var result = first.execute(executable, List.of(input)).getFirst();
                assertEquals(-7, scalar(first.download(result)));
                input.close();
                assertThrows(IllegalStateException.class, () -> first.execute(executable, List.of(input)));
                assertEquals(-7, scalar(first.download(result)));
                assertEquals(9, scalar(second.download(foreign)));
            }
        }
    }

    @Test
    void supportsZeroByteNativeSegments() {
        String module = """
                module {
                  func.func public @main(%a: tensor<0xi64>) -> tensor<0xi64> {
                    %negative = stablehlo.negate %a : tensor<0xi64>
                    return %negative : tensor<0xi64>
                  }
                }
                """;
        var empty = new TensorDescriptor(DataType.INT64, Shape.of(0));
        try (var client = PjrtClient.open();
             var executable = client.compile(module, List.of(empty), List.of(empty));
             var input = client.upload(empty, MemorySegment.NULL)) {
            var result = client.execute(executable, List.of(input)).getFirst();
            client.download(result, MemorySegment.NULL);
            assertEquals(0L, result.byteSize());
            assertArrayEquals(new byte[0], client.download(result));
        }
    }

    @Test
    void repeatedNullaryExecutionsPublishIndependentResults() {
        String module = """
                module {
                  func.func public @main() -> tensor<i64> {
                    %value = stablehlo.constant dense<7> : tensor<i64>
                    return %value : tensor<i64>
                  }
                }
                """;
        var scalar = new TensorDescriptor(DataType.INT64, Shape.scalar());
        try (var client = PjrtClient.open()) {
            PjrtClient.Buffer second;
            try (var executable = client.compile(module, List.of(), List.of(scalar));
                 var first = client.execute(executable, List.of()).getFirst()) {
                second = client.execute(executable, List.of()).getFirst();
                assertEquals(7, scalar(client.download(first)));
            }
            try (second) {
                assertEquals(7, scalar(client.download(second)));
            }
        }
    }

    private static long scalar(byte[] bytes) {
        return ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder()).getLong();
    }
}
