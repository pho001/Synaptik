package io.github.pho001.synaptik.execution.run.data;

import io.github.pho001.synaptik.data.Datasets;
import io.github.pho001.synaptik.data.sampling.LastBatch;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.*;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import java.io.IOException;
import java.util.*;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import static org.junit.jupiter.api.Assertions.*;

@Timeout(20)
class BucketBatchSourceTest {
    @Test void globalGeometryInterleaveAndEverySamplerResumeAcrossOpenerPolicies() throws Exception {
        var reads = new AtomicInteger();
        BatchSourceState saved;
        List<String> expected;
        try (var source = source(31, 47, 59, 0, reads)) {
            assertEquals(2, source.inputSignatures().size());
            assertEquals(8, source.batchesPerEpoch()); assertEquals(8, source.examplesPerEpoch());
            assertEquals(0, reads.get());
            var representative = source.inputDescriptors();
            for (int i = 0; i < 3; i++) { assertSame(source.peek(), source.peek()); source.advance(); }
            assertEquals(representative, source.inputDescriptors());
            saved = source.snapshot();
            expected = drain(source);
            source.nextEpoch();
            assertEquals(1, source.snapshot().epoch());
            expected.addAll(drain(source));
        }
        try (var source = source(-7, -11, -13, 2, reads)) {
            assertNotEquals(saved, source.snapshot());
            source.restore(saved);
            assertEquals(saved, source.snapshot());
            var actual = drain(source); source.nextEpoch(); actual.addAll(drain(source));
            assertEquals(expected, actual);
            assertEquals(1, source.snapshot().epoch()); assertEquals(8, source.snapshot().position());
        }
    }

    @Test void malformedChildPayloadRejectsBeforeDiscardingAnyLivePeek() throws Exception {
        try (var source = source(1, 2, 3, 2, new AtomicInteger())) {
            var current = source.peek();
            var before = source.snapshot();
            byte[] damaged = before.payload(); damaged[damaged.length - 1] = 2;
            var invalid = new BatchSourceState(before.kind(), before.identity(), before.epoch(), before.position(), damaged);
            assertThrows(IllegalArgumentException.class, () -> source.restore(invalid));
            assertEquals(before, source.snapshot()); assertSame(current, source.peek());
            assertThrows(IllegalArgumentException.class, () -> source.restore(new BatchSourceState(
                    before.kind(), before.identity(), 0, 1, before.payload())));
            assertEquals(before, source.snapshot()); assertSame(current, source.peek());
        }
    }

    @Test void failedChildRestoreRollsBackAllAttemptedChildrenAndPoisonsIfRollbackFails() throws Exception {
        var first = child(1, 5, 0, new AtomicInteger());
        var second = new FailingRestore(child(2, 7, 0, new AtomicInteger()));
        try (var source = BatchSources.bucketed(List.of(first, second)).ordered().build()) {
            var start = source.snapshot();
            source.peek(); source.advance();
            var before = source.snapshot();
            second.failures = 1;
            assertThrows(IllegalStateException.class, () -> source.restore(start));
            assertEquals(before, source.snapshot());
            second.failures = 2;
            var failure = assertThrows(IllegalStateException.class, () -> source.restore(start));
            assertTrue(failure.getSuppressed().length > 0);
            assertThrows(IllegalStateException.class, source::snapshot);
        }
    }

    @Test void failedBuildLeavesChildrenCallerOwnedAndDuplicateReferencesReject() throws Exception {
        try (var child = child(1, 5, 0, new AtomicInteger())) {
            assertThrows(IllegalArgumentException.class, () -> BatchSources.bucketed(List.of(child, child)).build());
            assertNotNull(child.peek());
            assertThrows(IllegalArgumentException.class, () -> BatchSources.bucketed(List.of()).build());
        }
    }

    @Test void validGlobalAcknowledgementNeverWaitsForBlockedChildPrefetchAndCloseJoins() throws Exception {
        var entered = new CountDownLatch(1); var cancelled = new CountDownLatch(1);
        var dataset = Datasets.indexed(4, "blocked-bucket", (index, context) -> {
            if (index == 1) {
                entered.countDown();
                try { new CountDownLatch(1).await(); }
                catch (InterruptedException expected) { cancelled.countDown(); throw new IOException("cancelled", expected); }
            }
            return List.of(HostValue.longs(Shape.of(1), index));
        });
        var blocked = BatchSources.lazy(dataset).sampleDescriptors(List.of(new TensorDescriptor(DataType.INT64, Shape.of(1))))
                .batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).prefetch(1).build();
        var other = child(2, 7, 0, new AtomicInteger());
        var source = BatchSources.bucketed(List.of(blocked, other)).ordered().build();
        try {
            source.peek(); assertTrue(entered.await(5, TimeUnit.SECONDS));
            source.advance();
            assertEquals(1, source.snapshot().position());
            assertEquals(1, cancelled.getCount());
        } finally { source.close(); }
        assertEquals(0, cancelled.getCount());
        assertThrows(IllegalStateException.class, other::snapshot);
    }

    private static BucketBatchSource source(long interleave, long firstSeed, long secondSeed, int ahead, AtomicInteger reads) throws IOException {
        return BatchSources.bucketed(List.of(child(1, firstSeed, ahead, reads), child(2, secondSeed, ahead, reads)))
                .shuffle(interleave).build();
    }
    private static LazyBatchSource child(int width, long seed, int ahead, AtomicInteger reads) throws IOException {
        var dataset = Datasets.indexed(4, "width=" + width, (index, context) -> {
            reads.incrementAndGet();
            long[] values = new long[width]; Arrays.fill(values, context.random(0).nextLong()); values[0] = width * 100L + index;
            return List.of(HostValue.longs(Shape.of(width), values));
        });
        return BatchSources.lazy(dataset).sampleDescriptors(List.of(new TensorDescriptor(DataType.INT64, Shape.of(width))))
                .batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).shuffle(seed).prefetch(ahead).build();
    }
    private static List<String> drain(BatchSource source) throws IOException {
        var result = new ArrayList<String>();
        for (TrainingBatch batch; (batch = source.peek()) != null; source.advance()) {
            result.add(batch.inputs().getFirst().descriptor() + ":" + Arrays.toString(batch.inputs().getFirst().toLongArray()));
        }
        return result;
    }
    private static final class FailingRestore implements BatchSource {
        private final BatchSource delegate;
        int failures;
        FailingRestore(BatchSource delegate) { this.delegate = delegate; }
        @Override public List<TensorDescriptor> inputDescriptors() { return delegate.inputDescriptors(); }
        @Override public long batchesPerEpoch() { return delegate.batchesPerEpoch(); }
        @Override public long examplesPerEpoch() { return delegate.examplesPerEpoch(); }
        @Override public TrainingBatch peek() throws IOException { return delegate.peek(); }
        @Override public void advance() { delegate.advance(); }
        @Override public void nextEpoch() { delegate.nextEpoch(); }
        @Override public BatchSourceState snapshot() { return delegate.snapshot(); }
        @Override public void validateRestore(BatchSourceState state) { delegate.validateRestore(state); }
        @Override public void restore(BatchSourceState state) {
            delegate.restore(state);
            if (failures > 0) { failures--; throw new IllegalStateException("restore failed after mutation"); }
        }
        @Override public void close() throws IOException { delegate.close(); }
    }
}
