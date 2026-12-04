package io.github.pho001.synaptik.tensor.precision;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;

import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.function.Supplier;

import static org.junit.jupiter.api.Assertions.*;

class AutocastTest {
    @Test
    void nestedScopesAndExceptionalExitRestoreTheOuterOperationPrecision() {
        Tensor input = Tensor.input(DataType.FLOAT32, Shape.of(2, 2));
        Tensor output = Autocast.to(DataType.BFLOAT16).call(() -> {
            assertType(DataType.BFLOAT16, input.matmul(input));
            Autocast.to(DataType.FLOAT16).run(() -> assertType(DataType.FLOAT16, input.matmul(input)));
            Autocast.disabled().run(() -> assertType(DataType.FLOAT32, input.matmul(input)));
            var expected = new IllegalStateException("construction failed");
            var actual = assertThrows(IllegalStateException.class, () -> Autocast.to(DataType.FLOAT16).run(() -> {
                assertType(DataType.FLOAT16, input.matmul(input));
                throw expected;
            }));
            assertSame(expected, actual);
            return input.matmul(input);
        });
        assertType(DataType.BFLOAT16, output);
        assertType(DataType.FLOAT32, input);
        assertType(DataType.FLOAT32, input.matmul(input));
    }

    @Test
    void returnedCallbacksDoNotRetainAScopeOrRewriteExistingExpressions() {
        Tensor input = Tensor.input(DataType.FLOAT32, Shape.of(2, 2));
        Tensor earlier = input.matmul(input);
        Supplier<Tensor> later = Autocast.to(DataType.FLOAT16).call(() -> {
            assertType(DataType.FLOAT32, earlier);
            assertType(DataType.FLOAT16, earlier.matmul(input));
            return () -> earlier.matmul(input);
        });
        assertType(DataType.FLOAT32, later.get());
        assertType(DataType.FLOAT32, earlier);
    }

    @Test
    void concurrentScopesDoNotChangeOtherThreadsOrLeaveWorkerBindingsBehind() throws Exception {
        Tensor input = Tensor.input(DataType.FLOAT32, Shape.of(2, 2));
        var entered = new CountDownLatch(2);
        try (var workers = Executors.newFixedThreadPool(2)) {
            var half = workers.submit(() -> scopedProduct(DataType.FLOAT16, input, entered));
            var brain = workers.submit(() -> scopedProduct(DataType.BFLOAT16, input, entered));
            assertType(DataType.FLOAT32, input.matmul(input));
            assertType(DataType.FLOAT16, half.get(30, TimeUnit.SECONDS));
            assertType(DataType.BFLOAT16, brain.get(30, TimeUnit.SECONDS));
            var after = workers.submit(() -> input.matmul(input));
            assertType(DataType.FLOAT32, after.get(30, TimeUnit.SECONDS));
        }
    }

    private static Tensor scopedProduct(DataType type, Tensor input, CountDownLatch entered) {
        assertType(DataType.FLOAT32, input.matmul(input));
        Tensor result = Autocast.to(type).call(() -> {
            entered.countDown();
            try {
                assertTrue(entered.await(30, TimeUnit.SECONDS), "Both construction scopes must overlap");
            } catch (InterruptedException failure) {
                Thread.currentThread().interrupt();
                throw new AssertionError(failure);
            }
            return input.matmul(input);
        });
        assertType(DataType.FLOAT32, input.matmul(input));
        return result;
    }

    private static void assertType(DataType expected, Tensor value) {
        assertEquals(expected, value.descriptor().dataType());
    }
}
