package io.github.pho001.synaptik.execution.run.data;

import io.github.pho001.synaptik.data.Dataset;
import io.github.pho001.synaptik.data.Datasets;
import io.github.pho001.synaptik.data.sampling.LastBatch;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.*;
import io.github.pho001.synaptik.execution.run.internal.BucketCursor;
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
            var representative = source.inputSignatures().getFirst();
            for (int i = 0; i < 3; i++) { assertSame(source.peek(), source.peek()); source.advance(); }
            assertEquals(representative, source.inputSignatures().getFirst());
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

    @Test void malformedLaterChildPayloadPreservesLivePrefetchAndAllowsRestoreAtBucketSwitch() throws Exception {
        var entered = new CountDownLatch(1);
        var release = new CountDownLatch(1);
        var aheadReads = new AtomicInteger();
        var interrupts = new AtomicInteger();
        var dataset = Datasets.indexed(4, "blocked-restore-bucket", (index, context) -> {
            if (context.epoch() == 1 && index == 1) {
                aheadReads.incrementAndGet();
                entered.countDown();
                try { release.await(); }
                catch (InterruptedException interrupted) {
                    interrupts.incrementAndGet();
                    throw new IOException("Ahead read interrupted", interrupted);
                }
            }
            return List.of(HostValue.longs(Shape.of(1), index));
        });
        var first = lazyChild(1, dataset).prefetch(1).build();
        var second = child(2, 3, 0, new AtomicInteger());
        try (var source = BatchSources.bucketed(List.of(first, second), false, 17)) {
            for (long i = 0; i < first.batchesPerEpoch(); i++) {
                source.peek();
                source.advance();
            }
            var saved = source.snapshot();
            var expected = source.peek();
            do { source.advance(); } while (source.peek() != null);
            source.nextEpoch();

            var cursor = BucketCursor.decode(saved.payload(), 2);
            assertEquals(17, cursor.seed());
            assertFalse(cursor.shuffle());
            var later = cursor.children().getLast();
            byte[] damaged = later.payload();
            damaged[damaged.length - 1] = 2;
            var badChild = new BatchSourceState(later.kind(), later.identity(), later.epoch(), later.position(), damaged);
            var invalid = new BatchSourceState(saved.kind(), saved.identity(), saved.epoch(), saved.position(),
                    new BucketCursor(cursor.seed(), cursor.shuffle(), List.of(cursor.children().getFirst(), badChild)).encode());

            try {
                var current = source.peek();
                assertTrue(entered.await(5, TimeUnit.SECONDS));
                var before = source.snapshot();
                var firstBefore = first.snapshot();
                var secondBefore = second.snapshot();

                assertThrows(IllegalArgumentException.class, () -> source.restore(invalid));
                assertEquals(before, source.snapshot());
                assertEquals(firstBefore, first.snapshot());
                assertEquals(secondBefore, second.snapshot());
                assertSame(current, source.peek());
                assertSame(current, first.peek());

                assertThrows(IllegalArgumentException.class, () -> source.restore(new BatchSourceState(
                        before.kind(), before.identity(), before.epoch(), before.position() + 1, before.payload())));
                assertEquals(before, source.snapshot());
                assertSame(current, source.peek());
            } finally {
                release.countDown();
            }

            source.advance();
            var ahead = source.peek().inputs().getFirst();
            assertArrayEquals(new long[] {1}, ahead.toLongArray());
            assertEquals(1, aheadReads.get(), "The blocked ahead read must be reused, not retried");
            assertEquals(0, interrupts.get(), "Rejection must not cancel the ahead read");

            source.restore(saved);
            assertEquals(saved, source.snapshot());
            var actual = source.peek();
            var expectedInput = expected.inputs().getFirst();
            var actualInput = actual.inputs().getFirst();
            assertNotEquals(ahead.descriptor(), actualInput.descriptor());
            assertEquals(expected.examples(), actual.examples());
            assertEquals(expectedInput.descriptor(), actualInput.descriptor());
            assertArrayEquals(expectedInput.toLongArray(), actualInput.toLongArray());
        }
    }

    @Test void failedChildPreparationLeavesEarlierChildrenAndCachedPeekUntouched() throws Exception {
        var first = child(1, 5, 0, new AtomicInteger());
        var second = new FailingRestore(child(2, 7, 0, new AtomicInteger()));
        try (var source = BatchSources.bucketed(List.of(first, second), false, 17)) {
            var start = source.snapshot();
            source.peek(); source.advance();
            var current = source.peek();
            var before = source.snapshot();
            second.failures = 1;
            assertThrows(IllegalStateException.class, () -> source.restore(start));
            assertEquals(before, source.snapshot());
            assertSame(current, source.peek());
            assertEquals(1, first.snapshot().position());
            source.restore(start);
            assertEquals(start, source.snapshot());
        }
    }

    @Test void validationCannotChangeWhichChildrenAreAdopted() throws Exception {
        var children = new ArrayList<BatchSource>();
        try (var first = child(1, 5, 0, new AtomicInteger());
             var replacement = child(2, 6, 0, new AtomicInteger())) {
            children.add(new FailingRestore(first) {
                @Override public BatchSourceState snapshot() {
                    children.set(0, replacement);
                    return super.snapshot();
                }
            });
            try (var source = BatchSources.bucketed(children, false, 0)) {
                assertSame(first.peek(), source.peek());
            }
            assertThrows(IllegalStateException.class, first::peek);
            assertNotNull(replacement.peek());
        }
    }

    @Test void failedBuildLeavesChildrenCallerOwnedAndDuplicateReferencesReject() throws Exception {
        try (var child = child(1, 5, 0, new AtomicInteger())) {
            assertThrows(IllegalArgumentException.class, () -> BatchSources.bucketed(List.of(child, child), false, 0));
            var missing = new FailingRestore(child) {
                @Override public List<List<TensorDescriptor>> inputSignatures() { return List.of(); }
            };
            assertThrows(IllegalArgumentException.class, () -> BatchSources.bucketed(List.of(missing), false, 0));
            assertNotNull(child.peek());
            assertThrows(IllegalArgumentException.class, () -> BatchSources.bucketed(List.of(), false, 0));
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
        var blocked = lazyChild(1, dataset).prefetch(1).build();
        var other = child(2, 7, 0, new AtomicInteger());
        var source = BatchSources.bucketed(List.of(blocked, other), false, 0);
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
        return BatchSources.bucketed(List.of(child(1, firstSeed, ahead, reads), child(2, secondSeed, ahead, reads)),
                true, interleave);
    }
    private static LazyBatchSource child(int width, long seed, int ahead, AtomicInteger reads) throws IOException {
        var dataset = Datasets.indexed(4, "width=" + width, (index, context) -> {
            reads.incrementAndGet();
            long[] values = new long[width]; Arrays.fill(values, context.random(0).nextLong()); values[0] = width * 100L + index;
            return List.of(HostValue.longs(Shape.of(width), values));
        });
        return lazyChild(width, dataset).shuffle(seed).prefetch(ahead).build();
    }
    private static BatchSources.LazyBuilder lazyChild(int width, Dataset<? extends List<HostValue>> dataset) {
        return BatchSources.lazy(dataset).sampleDescriptors(List.of(new TensorDescriptor(DataType.INT64, Shape.of(width))))
                .batchSize(1).lastBatch(LastBatch.REQUIRE_FULL);
    }
    private static List<String> drain(BatchSource source) throws IOException {
        var result = new ArrayList<String>();
        for (TrainingBatch batch; (batch = source.peek()) != null; source.advance()) {
            result.add(batch.inputs().getFirst().descriptor() + ":" + Arrays.toString(batch.inputs().getFirst().toLongArray()));
        }
        return result;
    }
    private static class FailingRestore implements BatchSource {
        private final BatchSource delegate;
        int failures;
        FailingRestore(BatchSource delegate) { this.delegate = delegate; }
        @Override public List<List<TensorDescriptor>> inputSignatures() { return delegate.inputSignatures(); }
        @Override public long batchesPerEpoch() { return delegate.batchesPerEpoch(); }
        @Override public long examplesPerEpoch() { return delegate.examplesPerEpoch(); }
        @Override public TrainingBatch peek() throws IOException { return delegate.peek(); }
        @Override public void advance() { delegate.advance(); }
        @Override public void nextEpoch() { delegate.nextEpoch(); }
        @Override public BatchSourceState snapshot() { return delegate.snapshot(); }
        @Override public Runnable prepareRestore(BatchSourceState state) {
            if (failures > 0) { failures--; throw new IllegalStateException("restore preparation failed"); }
            return delegate.prepareRestore(state);
        }
        @Override public void close() throws IOException { delegate.close(); }
    }
}
