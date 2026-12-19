package io.github.pho001.synaptik.execution.run.data;

import io.github.pho001.synaptik.data.Dataset;
import io.github.pho001.synaptik.data.Datasets;
import io.github.pho001.synaptik.data.sampling.LastBatch;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.BatchSourceState;
import io.github.pho001.synaptik.execution.run.TrainingBatch;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Optional;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.FutureTask;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Function;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

import static org.junit.jupiter.api.Assertions.*;

@Timeout(15)
class LazyBatchSourceTest {
    private static final TensorDescriptor SCALAR = new TensorDescriptor(DataType.INT64, Shape.scalar());
    private static final TensorDescriptor TRIPLE = new TensorDescriptor(DataType.INT64, Shape.of(3));

    @Test void constructionMetadataSnapshotAndColdCloseNeverDecode() throws Exception {
        var reads = new AtomicInteger();
        var dataset = Datasets.indexed(6, "cold", (index, context) -> {
            reads.incrementAndGet();
            return row(index);
        });
        var source = scalarSource(dataset, 2);
        assertEquals(List.of(new TensorDescriptor(DataType.INT64, Shape.of(1))), source.inputSignatures().getFirst());
        assertEquals(6, source.batchesPerEpoch());
        assertEquals(6, source.examplesPerEpoch());
        assertEquals(0, source.snapshot().position());
        try (var other = scalarSource(dataset, 0)) {
            assertEquals(source.snapshot(), other.snapshot());
        }
        source.close();
        source.close();
        assertEquals(0, reads.get());
        assertThrows(IllegalStateException.class, source::peek);
        assertThrows(IllegalStateException.class, source::snapshot);
        assertThrows(IllegalStateException.class, source::inputSignatures);
    }

    @Test void declaresAllFixedSlotsAndCopiesRowsBeforeTheNextDecode() throws Exception {
        var calls = new AtomicInteger();
        var mutable = new ArrayList<HostValue>();
        mutable.add(null);
        mutable.add(null);
        var dataset = Datasets.indexed(2, "two-slots", (index, context) -> {
            calls.incrementAndGet();
            mutable.set(0, HostValue.longs(Shape.scalar(), 9_007_199_254_740_993L + index));
            mutable.set(1, HostValue.floats(Shape.of(2), index, -index));
            return mutable;
        });
        var owner = Thread.currentThread();
        var callbackThread = new AtomicReference<Thread>();
        var observed = dataset.map("observe-thread", (value, context) -> {
            callbackThread.set(Thread.currentThread());
            return value;
        });
        try (var source = BatchSources.lazy(observed).sampleDescriptors(List.of(SCALAR,
                new TensorDescriptor(DataType.FLOAT32, Shape.of(2)))).batchSize(2)
                .lastBatch(LastBatch.REQUIRE_FULL).build()) {
            assertThrows(IllegalStateException.class, source::advance);
            var current = source.peek();
            assertSame(owner, callbackThread.get());
            assertSame(current, source.peek());
            assertEquals(2, calls.get(), "Decode once per sample, not once per input slot");
            assertArrayEquals(new long[]{9_007_199_254_740_993L, 9_007_199_254_740_994L},
                    current.inputs().get(0).toLongArray());
            assertArrayEquals(new float[]{0, 0, 1, -1}, current.inputs().get(1).toFloatArray());
            source.advance();
            assertEquals(2, calls.get());
            assertNull(source.peek());
            assertThrows(IllegalStateException.class, source::advance);
        }
    }

    @Test void overlapsAheadWorkAndAcknowledgesWithoutWaitingOrReplenishing() throws Exception {
        var secondEntered = new CountDownLatch(1);
        var releaseSecond = new CountDownLatch(1);
        var thirdEntered = new CountDownLatch(1);
        var releaseThird = new CountDownLatch(1);
        var calls = new AtomicInteger();
        var callbackThread = new AtomicReference<Thread>();
        var dataset = Datasets.indexed(20, "bounded-overlap", (index, context) -> {
            callbackThread.compareAndSet(null, Thread.currentThread());
            assertSame(callbackThread.get(), Thread.currentThread(), "Only one producer may decode");
            calls.incrementAndGet();
            if (index == 1) {
                secondEntered.countDown();
                awaitCallback(releaseSecond);
            }
            if (index == 2) {
                thirdEntered.countDown();
                awaitCallback(releaseThird);
            }
            return row(index);
        });
        try (var source = scalarSource(dataset, 2)) {
            var first = source.peek();
            await(secondEntered);
            assertNotSame(Thread.currentThread(), callbackThread.get());
            assertSame(first, source.peek());
            assertEquals(0, source.snapshot().position());
            assertEquals(2, calls.get());
            // The future callback is blocked. Acknowledge must not wait for it or submit a replacement.
            source.advance();
            assertEquals(1, source.snapshot().position());
            assertEquals(2, calls.get());
            releaseSecond.countDown();
            await(thirdEntered);
            assertEquals(3, calls.get(), "Current plus two future batches is the complete initial window");
            // No peek follows the advance, so there must be no replenishment beyond the initial window.
        } finally {
            releaseSecond.countDown();
            releaseThird.countDown();
        }
        assertEquals(3, calls.get());
        assertFalse(callbackThread.get().isAlive());
    }

    @Test void futureFailuresAppearOnlyAtTheirAcknowledgedCursorAndStayCached() throws Exception {
        var preparedFailure = new CountDownLatch(1);
        var failure = new IOException("broken sample");
        var failedReads = new AtomicInteger();
        var dataset = Datasets.indexed(8, "future-failure", (index, context) -> {
            if (index == 2) {
                failedReads.incrementAndGet();
                preparedFailure.countDown();
                throw failure;
            }
            return row(index);
        });
        try (var source = scalarSource(dataset, 3)) {
            var first = source.peek();
            await(preparedFailure);
            assertSame(first, source.peek());
            assertEquals(0, source.snapshot().position());
            source.advance();
            assertArrayEquals(new long[]{1}, source.peek().inputs().getFirst().toLongArray());
            source.advance();
            var before = source.snapshot();
            assertSame(failure, assertThrows(IOException.class, source::peek));
            assertSame(failure, assertThrows(IOException.class, source::peek));
            assertThrows(IllegalStateException.class, source::advance);
            assertEquals(before, source.snapshot());
            assertEquals(1, failedReads.get());
        }
    }

    @Test void validatesEveryDecodedSlotBeforePublishingTheBatch() throws Exception {
        for (int badCase = 0; badCase < 3; badCase++) {
            int selected = badCase;
            var dataset = Datasets.indexed(3, "invalid-row-" + badCase, (index, context) -> {
                if (index != 1) return row(index);
                return switch (selected) {
                    case 0 -> List.<HostValue>of();
                    case 1 -> List.of(HostValue.floats(Shape.scalar(), 1));
                    default -> List.of(HostValue.longs(Shape.of(1), 1));
                };
            });
            try (var source = scalarSource(dataset, 2)) {
                assertArrayEquals(new long[]{0}, source.peek().inputs().getFirst().toLongArray());
                source.advance();
                assertThrows(IllegalArgumentException.class, source::peek);
                assertEquals(1, source.snapshot().position());
                assertThrows(IllegalStateException.class, source::advance);
            }
        }
    }

    @Test void malformedRestoreLeavesTheCachedCurrentAndBlockedFutureUntouched() throws Exception {
        var entered = new CountDownLatch(1);
        var release = new CountDownLatch(1);
        var interrupts = new AtomicInteger();
        var calls = new AtomicInteger();
        var dataset = Datasets.indexed(5, "atomic-restore", (index, context) -> {
            calls.incrementAndGet();
            if (index == 1) {
                entered.countDown();
                try {
                    awaitCallback(release);
                } catch (IOException failure) {
                    interrupts.incrementAndGet();
                    throw failure;
                }
            }
            return row(index);
        });
        try (var source = scalarSource(dataset, 2)) {
            var current = source.peek();
            await(entered);
            var saved = source.snapshot();
            byte[] version = saved.payload();
            ByteBuffer.wrap(version).putInt(2);
            byte[] bool = saved.payload();
            bool[bool.length - 1] = 2;
            var invalid = List.of(
                    new BatchSourceState("another-provider", saved.identity(), 0, 0, saved.payload()),
                    new BatchSourceState(saved.kind(), "another-dataset", 0, 0, saved.payload()),
                    new BatchSourceState(saved.kind(), saved.identity(), 0, 0, new byte[12]),
                    new BatchSourceState(saved.kind(), saved.identity(), 0, 0, new byte[14]),
                    new BatchSourceState(saved.kind(), saved.identity(), 0, 0, version),
                    new BatchSourceState(saved.kind(), saved.identity(), 0, 0, bool),
                    new BatchSourceState(saved.kind(), saved.identity(), 0, 6, saved.payload()));
            assertThrows(NullPointerException.class, () -> source.restore(null));
            assertThrows(IllegalStateException.class, source::nextEpoch);
            for (var bad : invalid) {
                assertThrows(IllegalArgumentException.class, () -> source.restore(bad));
                assertEquals(saved, source.snapshot());
                assertSame(current, source.peek());
                assertEquals(0, interrupts.get());
                assertEquals(2, calls.get());
            }
            source.advance();
            release.countDown();
            assertArrayEquals(new long[]{1}, source.peek().inputs().getFirst().toLongArray());
        } finally {
            release.countDown();
        }
    }

    @Test void validRestoreJoinsTheOldCallbackBeforeAdmittingANewGeneration() throws Exception {
        var entered = new CountDownLatch(1);
        var interrupted = new CountDownLatch(1);
        var release = new CountDownLatch(1);
        var oldThread = new AtomicReference<Thread>();
        var firstBlockedRead = new AtomicBoolean(true);
        var active = new AtomicInteger();
        var dataset = Datasets.indexed(6, "joined-restore", (index, context) -> {
            assertEquals(1, active.incrementAndGet(), "Generations must never overlap callbacks");
            try {
                if (index == 1 && firstBlockedRead.getAndSet(false)) {
                    oldThread.set(Thread.currentThread());
                    entered.countDown();
                    boolean done = false;
                    while (!done) {
                        try {
                            release.await();
                            done = true;
                        } catch (InterruptedException ignored) {
                            interrupted.countDown();
                        }
                    }
                    throw new IOException("discard this stale generation's failure");
                }
                return row(index);
            } finally {
                active.decrementAndGet();
            }
        });
        try (var source = scalarSource(dataset, 2)) {
            var first = source.peek();
            await(entered);
            var saved = source.snapshot();
            var restore = new FutureTask<Void>(() -> { source.restore(saved); return null; });
            var restorer = new Thread(restore, "test-lazy-restore-owner");
            restorer.start();
            try {
                await(interrupted);
                assertFalse(restore.isDone(), "Interruption alone must not finish restore");
                assertEquals(1, active.get());
            } finally {
                release.countDown();
            }
            restore.get(5, TimeUnit.SECONDS);
            restorer.join();
            assertFalse(oldThread.get().isAlive());
            assertEquals(0, active.get(), "Restore must stay cold after joining old work");
            assertEquals(saved, source.snapshot());
            assertArrayEquals(first.inputs().getFirst().toLongArray(), source.peek().inputs().getFirst().toLongArray());
            source.advance();
            assertArrayEquals(new long[]{1}, source.peek().inputs().getFirst().toLongArray());
        } finally {
            release.countDown();
        }
    }

    @Test void closeInterruptsAndJoinsBlockedWorkAndPreservesTheOwnersInterrupt() throws Exception {
        var entered = new CountDownLatch(1);
        var exited = new CountDownLatch(1);
        var worker = new AtomicReference<Thread>();
        var dataset = Datasets.indexed(4, "close-blocked", (index, context) -> {
            if (index == 1) {
                worker.set(Thread.currentThread());
                entered.countDown();
                try {
                    awaitCallback(new CountDownLatch(1));
                } finally {
                    exited.countDown();
                }
            }
            return row(index);
        });
        var source = scalarSource(dataset, 2);
        try {
            source.peek();
            await(entered);
            Thread.currentThread().interrupt();
            try {
                source.close();
                assertTrue(Thread.currentThread().isInterrupted());
            } finally {
                Thread.interrupted();
            }
            assertEquals(0, exited.getCount());
            assertFalse(worker.get().isAlive());
            source.close();
            assertThrows(IllegalStateException.class, source::advance);
        } finally {
            source.close();
        }
    }

    @Test void restoresExactSeedOrderingRngUnconsumedDataAndDropTailsAcrossEpochs() throws Exception {
        for (var last : LastBatch.values()) {
            for (boolean shuffled : new boolean[]{false, true}) {
                int count = last == LastBatch.DROP ? 13 : 12;
                var dataset = Datasets.indexed(count, "context-rng", (index, context) -> {
                    assertEquals(index, context.index());
                    return List.of(HostValue.longs(Shape.of(3), index, context.epoch(), context.random(71).nextLong()));
                });
                try (var original = rngSource(dataset, last, 2, -991, shuffled);
                     var synchronous = rngSource(dataset, last, 0, -991, shuffled);
                     var reopened = rngSource(dataset, last, 1, 882, !shuffled)) {
                    assertEquals(original.snapshot().identity(), reopened.snapshot().identity());
                    assertNotEquals(original.snapshot(), reopened.snapshot());
                    for (int epoch = 0; epoch < 3; epoch++) {
                        reopened.restore(original.snapshot());
                        var seen = new HashSet<Long>();
                        for (long position = 0; position < original.batchesPerEpoch(); position++) {
                            var batch = original.peek();
                            assertEquals(position, original.snapshot().position());
                            if (position == 2) {
                                // Both providers have a cached, unacknowledged batch; restore must replay it.
                                reopened.peek();
                                var saved = original.snapshot();
                                reopened.restore(saved);
                                assertEquals(saved, reopened.snapshot());
                            }
                            assertBatchEquals(batch, synchronous.peek());
                            assertBatchEquals(batch, reopened.peek());
                            long[] values = batch.inputs().getFirst().toLongArray();
                            for (int offset = 0; offset < values.length; offset += 3) {
                                assertTrue(seen.add(values[offset]));
                                assertEquals(epoch, values[offset + 1]);
                            }
                            original.advance();
                            synchronous.advance();
                            reopened.advance();
                        }
                        assertEquals(12, seen.size());
                        assertNull(original.peek());
                        assertNull(synchronous.peek());
                        assertNull(reopened.peek());
                        var eof = original.snapshot();
                        reopened.nextEpoch();
                        reopened.restore(eof);
                        assertEquals(eof, reopened.snapshot());
                        assertNull(reopened.peek());
                        original.nextEpoch();
                        synchronous.nextEpoch();
                        reopened.nextEpoch();
                    }
                }
            }
        }
    }

    @Test void neverDecodesDroppedTailsOrCrossesEpochAndJoinsAtTheBoundary() throws Exception {
        var firstWorker = new AtomicReference<Thread>();
        var secondBatchLoaded = new CountDownLatch(1);
        var calls = new AtomicInteger();
        var dataset = Datasets.indexed(5, "epoch-bounds", (index, context) -> {
            assertTrue(index < 4, "The dropped ordered tail must never be decoded");
            calls.incrementAndGet();
            if (context.epoch() == 0) firstWorker.compareAndSet(null, Thread.currentThread());
            if (context.epoch() == 0 && index == 3) secondBatchLoaded.countDown();
            return List.of(HostValue.longs(Shape.scalar(), index + context.epoch() * 10));
        });
        try (var source = BatchSources.lazy(dataset).sampleDescriptors(List.of(SCALAR)).batchSize(2)
                .lastBatch(LastBatch.DROP).prefetch(Integer.MAX_VALUE).build()) {
            source.peek();
            await(secondBatchLoaded);
            source.advance();
            assertArrayEquals(new long[]{2, 3}, source.peek().inputs().getFirst().toLongArray());
            source.advance();
            assertNull(source.peek());
            assertEquals(4, calls.get());
            source.nextEpoch();
            assertFalse(firstWorker.get().isAlive());
            assertEquals(4, calls.get(), "nextEpoch must not start decoding");
            assertArrayEquals(new long[]{10, 11}, source.peek().inputs().getFirst().toLongArray());
        }
    }

    @Test void rejectsChangedAddressCountDescriptorsAndBatchPlanButAllowsDifferentPrefetch() throws Exception {
        var dataset = Datasets.indexed(6, "stable-address", (index, context) -> row(index));
        try (var source = scalarSource(dataset, 2);
             var changedAddress = scalarSource(Datasets.indexed(6, "changed-address", (i, c) -> row(i)), 2);
             var changedCount = scalarSource(Datasets.indexed(7, "stable-address", (i, c) -> row(i)), 2);
             var changedDescriptors = BatchSources.lazy(dataset).sampleDescriptors(List.of(TRIPLE)).batchSize(1)
                     .lastBatch(LastBatch.REQUIRE_FULL).build();
             var changedBatch = BatchSources.lazy(dataset).sampleDescriptors(List.of(SCALAR)).batchSize(2)
                     .lastBatch(LastBatch.REQUIRE_FULL).build();
             var changedLast = BatchSources.lazy(dataset).sampleDescriptors(List.of(SCALAR)).batchSize(1)
                     .lastBatch(LastBatch.DROP).build();
             var compatible = scalarSource(dataset, 0)) {
            source.peek();
            source.advance();
            var saved = source.snapshot();
            for (var changed : List.of(changedAddress, changedCount, changedDescriptors, changedBatch, changedLast)) {
                var before = changed.snapshot();
                assertThrows(IllegalArgumentException.class, () -> changed.restore(saved));
                assertEquals(before, changed.snapshot());
            }
            compatible.restore(saved);
            assertBatchEquals(source.peek(), compatible.peek());
        }
    }

    @Test void customProviderWithAnUnpairedSurrogateCannotBeOpenedOrWrappedInAView() {
        for (String id : List.of("v\uD800", "v\uDC00")) {
            var dataset = new CustomDataset(id);
            assertThrows(IllegalArgumentException.class, () -> scalarSource(dataset, 0));
            assertThrows(IllegalArgumentException.class, () -> dataset.map("copy", (value, context) -> value));
            assertThrows(IllegalArgumentException.class, () -> dataset.select(new int[]{0}));
        }
    }

    @Test void validUnicodeIdentitiesResumeAtTheNextBatchForIndexedAndCustomDatasets() throws Exception {
        // Frozen v1 fingerprints for three ordered scalar INT64 samples and a batch size of one.
        assertUnicodeResume(id -> Datasets.indexed(3, id, (i, context) -> row(i)),
                "b61222af004c1b527fdf52139cd4986fd817e9fd25257b353dcada9d0b0f0f38");
        assertUnicodeResume(CustomDataset::new,
                "397573599724a5683bcce4c161ce7a554e127a755954740fc2863f87799cac9a");
    }

    private static void assertUnicodeResume(Function<String, Dataset<List<HostValue>>> provider,
                                            String expectedIdentity) throws IOException {
        String id = "v?🐾";
        BatchSourceState saved;
        try (var source = scalarSource(provider.apply(id), 0)) {
            assertArrayEquals(new long[]{0}, source.peek().inputs().getFirst().toLongArray());
            source.advance();
            saved = source.snapshot();
            assertEquals(expectedIdentity, saved.identity());
        }
        try (var reopened = scalarSource(provider.apply(id), 0);
             var different = scalarSource(provider.apply("v?"), 0)) {
            reopened.restore(saved);
            assertArrayEquals(new long[]{1}, reopened.peek().inputs().getFirst().toLongArray());
            assertThrows(IllegalArgumentException.class, () -> different.restore(saved));
        }
    }

    private record CustomDataset(String id) implements Dataset<List<HostValue>> {
        @Override public int size() { return 3; }
        @Override public List<HostValue> get(int index) { return row(index); }
        @Override public Optional<String> identity() { return Optional.of(id); }
    }

    @Test void validatesPlansAndAddressingWithoutReadingASample() throws Exception {
        var reads = new AtomicInteger();
        var addressed = Datasets.indexed(5, "plan-validation", (index, context) -> {
            reads.incrementAndGet();
            return row(index);
        });
        assertThrows(IllegalStateException.class, () -> BatchSources.lazy(addressed).build());
        assertThrows(IllegalStateException.class, () -> BatchSources.lazy(addressed).batchSize(1)
                .lastBatch(LastBatch.REQUIRE_FULL).build());
        assertThrows(IllegalArgumentException.class, () -> BatchSources.lazy(Datasets.memory(List.of(row(0))))
                .sampleDescriptors(List.of(SCALAR)).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build());
        assertThrows(IllegalArgumentException.class, () -> BatchSources.lazy(addressed).sampleDescriptors(List.of()));
        assertThrows(IllegalArgumentException.class, () -> BatchSources.lazy(addressed).prefetch(-1));
        assertThrows(IllegalArgumentException.class, () -> BatchSources.lazy(addressed).batchSize(0));
        assertThrows(IllegalArgumentException.class, () -> BatchSources.lazy(addressed).sampleDescriptors(List.of(
                new TensorDescriptor(DataType.INT64, Shape.ofDimensions(new DynamicDimension("length"))))));
        assertThrows(IllegalArgumentException.class, () -> BatchSources.lazy(addressed).sampleDescriptors(List.of(SCALAR))
                .batchSize(2).lastBatch(LastBatch.REQUIRE_FULL).build());
        assertThrows(IllegalArgumentException.class, () -> BatchSources.lazy(addressed).sampleDescriptors(List.of(SCALAR))
                .batchSize(6).lastBatch(LastBatch.DROP).build());
        assertEquals(0, reads.get());
    }

    @Test void failedCurrentStillCleansItsWorkerAndMaximumEpochRolloverIsAtomic() throws Exception {
        var worker = new AtomicReference<Thread>();
        var failure = new IOException("first sample fails");
        var dataset = Datasets.<List<HostValue>>indexed(2, "failure-cleanup", (index, context) -> {
            worker.set(Thread.currentThread());
            throw failure;
        });
        var source = scalarSource(dataset, 1);
        try {
            assertSame(failure, assertThrows(IOException.class, source::peek));
            assertEquals(0, source.snapshot().position());
            assertThrows(IllegalStateException.class, source::advance);
        } finally {
            source.close();
        }
        assertFalse(worker.get().isAlive());
        source.close();

        var reads = new AtomicInteger();
        var successful = Datasets.indexed(2, "maximum-epoch", (index, context) -> {
            reads.incrementAndGet();
            return row(index);
        });
        try (var boundary = scalarSource(successful, 2)) {
            var initial = boundary.snapshot();
            var eof = new BatchSourceState(initial.kind(), initial.identity(), Long.MAX_VALUE,
                    boundary.batchesPerEpoch(), initial.payload());
            boundary.restore(eof);
            assertNull(boundary.peek());
            assertEquals(0, reads.get());
            assertThrows(ArithmeticException.class, boundary::nextEpoch);
            assertEquals(eof, boundary.snapshot());
            assertNull(boundary.peek());
        }
    }

    @Test void invalidCandidatePermutationLeavesLiveConfigurationAndCurrentIntact() throws Exception {
        var dataset = Datasets.indexed(Integer.MAX_VALUE, "huge-ordered-plan", (index, context) -> row(index));
        try (var source = scalarSource(dataset, 0)) {
            var current = source.peek();
            var saved = source.snapshot();
            byte[] shuffled = saved.payload();
            shuffled[shuffled.length - 1] = 1;
            var impossible = new BatchSourceState(saved.kind(), saved.identity(), 7, 0, shuffled);
            assertThrows(IllegalArgumentException.class, () -> source.restore(impossible));
            assertEquals(saved, source.snapshot());
            assertSame(current, source.peek());
            source.advance();
            assertArrayEquals(new long[]{1}, source.peek().inputs().getFirst().toLongArray());
        }
    }

    private static LazyBatchSource scalarSource(Dataset<? extends List<HostValue>> dataset, int ahead) throws IOException {
        return BatchSources.lazy(dataset).sampleDescriptors(List.of(SCALAR)).batchSize(1)
                .lastBatch(LastBatch.REQUIRE_FULL).prefetch(ahead).build();
    }

    private static LazyBatchSource rngSource(Dataset<? extends List<HostValue>> dataset, LastBatch last,
                                             int ahead, long seed, boolean shuffled) throws IOException {
        var builder = BatchSources.lazy(dataset).sampleDescriptors(List.of(TRIPLE)).batchSize(3)
                .lastBatch(last).prefetch(ahead).seed(seed);
        if (shuffled) builder.shuffle(seed);
        else builder.ordered();
        return builder.build();
    }

    private static List<HostValue> row(long index) {
        return List.of(HostValue.longs(Shape.scalar(), index));
    }

    private static void assertBatchEquals(TrainingBatch expected, TrainingBatch actual) {
        assertEquals(expected.examples(), actual.examples());
        assertEquals(expected.inputs().size(), actual.inputs().size());
        for (int slot = 0; slot < expected.inputs().size(); slot++) {
            assertEquals(expected.inputs().get(slot).descriptor(), actual.inputs().get(slot).descriptor());
            assertArrayEquals(expected.inputs().get(slot).toByteArray(), actual.inputs().get(slot).toByteArray());
        }
    }

    private static void await(CountDownLatch latch) throws InterruptedException {
        assertTrue(latch.await(5, TimeUnit.SECONDS), "Timed out waiting for a callback barrier");
    }

    private static void awaitCallback(CountDownLatch latch) throws IOException {
        try {
            if (!latch.await(5, TimeUnit.SECONDS)) throw new IOException("Timed out waiting for the test owner");
        } catch (InterruptedException interrupted) {
            Thread.currentThread().interrupt();
            throw new IOException("Callback interrupted", interrupted);
        }
    }
}
