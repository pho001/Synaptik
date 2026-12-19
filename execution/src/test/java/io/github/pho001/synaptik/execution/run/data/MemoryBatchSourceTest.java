package io.github.pho001.synaptik.execution.run.data;

import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.data.Datasets;
import io.github.pho001.synaptik.data.sampling.LastBatch;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.BatchSourceState;
import io.github.pho001.synaptik.execution.run.RunOptions;
import io.github.pho001.synaptik.execution.run.RunPhase;
import io.github.pho001.synaptik.execution.run.TrainingRunner;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class MemoryBatchSourceTest {
    @Test void capturesMutableSlotListsAndStacksEveryRawDtypeWithoutConversion() throws Exception {
        var first = new ArrayList<HostValue>();
        var second = new ArrayList<HostValue>();
        var expected = new ArrayList<byte[]>();
        for (var type : DataType.values()) {
            int bytes = type.bitWidth() / Byte.SIZE * 2;
            byte[] left = raw(type, bytes, 0);
            byte[] right = raw(type, bytes, 9);
            var descriptor = new TensorDescriptor(type, Shape.of(2));
            first.add(HostValue.copyOf(descriptor, left));
            second.add(HostValue.copyOf(descriptor, right));
            byte[] joined = Arrays.copyOf(left, bytes * 2);
            System.arraycopy(right, 0, joined, bytes, bytes);
            expected.add(joined);
        }
        var rows = new ArrayList<List<HostValue>>(); rows.add(first); rows.add(second);
        var dataset = Datasets.memory(rows);
        try (var source = BatchSources.from(dataset).batchSize(2).lastBatch(LastBatch.REQUIRE_FULL).build()) {
            first.clear(); second.clear(); rows.clear();
            var before = source.snapshot();
            var batch = source.peek();
            assertEquals(2, batch.examples());
            for (int slot = 0; slot < DataType.values().length; slot++) {
                assertEquals(new TensorDescriptor(DataType.values()[slot], Shape.of(2, 2)), batch.inputs().get(slot).descriptor());
                assertArrayEquals(expected.get(slot), batch.inputs().get(slot).toByteArray());
            }
            assertEquals(before, source.snapshot(), "Peek must not consume any sample");
            source.advance();
            assertNull(source.peek());
            source.nextEpoch();
            for (int slot = 0; slot < expected.size(); slot++) {
                assertArrayEquals(expected.get(slot), source.peek().inputs().get(slot).toByteArray());
                assertArrayEquals(expected.get(slot), batch.inputs().get(slot).toByteArray(), "Old batches stay detached");
            }
        }
    }

    @Test void stacksExactInt64TokensAndRequiresSuccessfulPeekBeforeCommit() throws Exception {
        var rows = List.of(List.of(HostValue.longs(Shape.scalar(), Long.MIN_VALUE)),
                List.of(HostValue.longs(Shape.scalar(), 9_007_199_254_740_993L)),
                List.of(HostValue.longs(Shape.scalar(), Long.MAX_VALUE)));
        try (var source = BatchSources.from(Datasets.memory(rows)).batchSize(3).lastBatch(LastBatch.REQUIRE_FULL).build()) {
            assertThrows(IllegalStateException.class, source::advance);
            assertEquals(0, source.snapshot().position());
            assertArrayEquals(new long[]{Long.MIN_VALUE, 9_007_199_254_740_993L, Long.MAX_VALUE}, source.peek().inputs().getFirst().toLongArray());
            source.advance();
            assertThrows(IllegalStateException.class, source::advance);
            assertEquals(1, source.snapshot().position());
        }
    }

    @Test void shuffleIsPerSampleAndReplaysMidEpochAndEofAuthoritatively() throws Exception {
        var dataset = Datasets.memory(ids(10));
        try (var first = BatchSources.from(dataset).batchSize(2).lastBatch(LastBatch.REQUIRE_FULL).shuffle(42).build();
             var restored = BatchSources.from(dataset).batchSize(2).lastBatch(LastBatch.REQUIRE_FULL).ordered().build()) {
            var all = new ArrayList<Long>();
            long[] head = first.peek().inputs().getFirst().toLongArray();
            for (long id : head) all.add(id);
            first.advance();
            var saved = first.snapshot();
            first.peek(); // A prefetched next batch is not part of the committed cursor.
            restored.restore(saved);
            while (first.peek() != null) {
                long[] a = first.peek().inputs().getFirst().toLongArray();
                assertArrayEquals(a, restored.peek().inputs().getFirst().toLongArray());
                for (long id : a) all.add(id);
                first.advance(); restored.advance();
            }
            assertNull(restored.peek());
            assertEquals(List.of(0L,1L,2L,3L,4L,5L,6L,7L,8L,9L), all.stream().sorted().toList());
            boolean mixedPair = false;
            for (int i = 0; i < all.size(); i += 2) if (all.get(i) / 2 != all.get(i + 1) / 2) mixedPair = true;
            assertTrue(mixedPair, "Shuffling prebuilt batches would retain every original pair");
            restored.restore(first.snapshot());
            assertNull(restored.peek());
            first.nextEpoch(); restored.nextEpoch();
            assertArrayEquals(first.peek().inputs().getFirst().toLongArray(), restored.peek().inputs().getFirst().toLongArray());
        }
    }

    @Test void explicitLastBatchPolicyNeverSilentlyPadsOrDrops() throws Exception {
        var builder = BatchSources.from(Datasets.memory(ids(5)));
        assertThrows(IllegalStateException.class, builder::build);
        builder.batchSize(2);
        assertThrows(IllegalStateException.class, builder::build);
        builder.lastBatch(LastBatch.REQUIRE_FULL);
        assertThrows(IllegalArgumentException.class, builder::build);
        try (var source = builder.lastBatch(LastBatch.DROP).build()) {
            assertEquals(2, source.batchesPerEpoch());
            assertEquals(4, source.examplesPerEpoch());
            assertArrayEquals(new long[]{0,1}, source.peek().inputs().getFirst().toLongArray()); source.advance();
            assertArrayEquals(new long[]{2,3}, source.peek().inputs().getFirst().toLongArray()); source.advance();
            assertNull(source.peek());
        }
        assertThrows(IllegalArgumentException.class, () -> BatchSources.from(Datasets.memory(ids(1)))
                .batchSize(2).lastBatch(LastBatch.DROP).build());
    }

    @Test void restoreRejectsChangedDataDroppedTailPlanAndMalformedStateAtomically() throws Exception {
        var rows = ids(5);
        try (var source = BatchSources.from(Datasets.memory(rows)).batchSize(2).lastBatch(LastBatch.DROP).shuffle(19).build()) {
            source.peek(); source.advance();
            var saved = source.snapshot();
            byte[] malformed = saved.payload(); malformed[malformed.length - 1] = 2;
            assertThrows(IllegalArgumentException.class, () -> source.restore(new BatchSourceState(saved.kind(), saved.identity(), 0, 0, malformed)));
            assertEquals(saved, source.snapshot());
            assertThrows(IllegalArgumentException.class, () -> source.restore(new BatchSourceState(saved.kind(), saved.identity(), 0, 99, saved.payload())));
            assertEquals(saved, source.snapshot());
            var changed = new ArrayList<>(rows);
            changed.set(4, List.of(HostValue.longs(Shape.scalar(), 99)));
            try (var different = BatchSources.from(Datasets.memory(changed)).batchSize(2).lastBatch(LastBatch.DROP).build();
                 var otherPlan = BatchSources.from(Datasets.memory(rows)).batchSize(1).lastBatch(LastBatch.REQUIRE_FULL).build()) {
                var initial = different.snapshot();
                assertThrows(IllegalArgumentException.class, () -> different.restore(saved));
                assertEquals(initial, different.snapshot());
                assertThrows(IllegalArgumentException.class, () -> otherPlan.restore(saved));
                assertArrayEquals(new long[]{0}, otherPlan.peek().inputs().getFirst().toLongArray());
            }
        }
    }

    @Test void rejectsNonuniformSamplesBeforePublishingASource() {
        var rows = List.of(List.of(HostValue.floats(Shape.of(1), 1)), List.of(HostValue.floats(Shape.of(2), 2, 3)));
        assertThrows(IllegalArgumentException.class, () -> BatchSources.from(Datasets.memory(rows))
                .batchSize(2).lastBatch(LastBatch.REQUIRE_FULL).build());
    }

    @Test void checkedNativeRejectionLeavesDataAtLastCommittedBatch() throws Exception {
        var rows = new ArrayList<List<HostValue>>();
        for (long id : new long[]{0,1,99,2}) rows.add(List.of(HostValue.longs(Shape.scalar(), id), HostValue.floats(Shape.of(1), 0)));
        Model model = Model.builder().input(DataType.INT64, 2).embedding(4, 1).seed(17).build();
        try (var source = BatchSources.from(Datasets.memory(rows)).batchSize(2).lastBatch(LastBatch.REQUIRE_FULL).build();
             var runtime = XlaBackend.open()) {
            StateSnapshot expected;
            try (var session = Execution.on(runtime).training(model)
                    .objective(model.outputDescriptor(), (prediction, target) -> prediction.sub(target).sum())
                    .optimizer(new Sgd(.125)).compile()) {
                session.run(source.peek().inputs());
                expected = session.snapshot();
            }
            try (var runner = TrainingRunner.create(Execution.on(runtime).training(model)
                    .objective(model.outputDescriptor(), (prediction, target) -> prediction.sub(target).sum())
                    .optimizer(new Sgd(.125)), source, null, RunOptions.epochs(1))) {
                assertThrows(RuntimeException.class, runner::run);
                assertEquals(RunPhase.FAILED, runner.snapshot().phase());
                assertEquals(1, runner.snapshot().progress().completedBatches());
                assertEquals(1, source.snapshot().position());
                assertArrayEquals(new long[]{99,2}, source.peek().inputs().getFirst().toLongArray());
                var actual = runner.checkpoint().model().state();
                assertEquals(expected.schema(), actual.schema());
                for (var entry : expected.schema().entries()) assertArrayEquals(
                        expected.data(entry.name()).toArray(ValueLayout.JAVA_BYTE), actual.data(entry.name()).toArray(ValueLayout.JAVA_BYTE), entry.name());
            }
        }
    }

    private static List<List<HostValue>> ids(int size) {
        var rows = new ArrayList<List<HostValue>>();
        for (int i = 0; i < size; i++) rows.add(List.of(HostValue.longs(Shape.scalar(), i)));
        return rows;
    }
    private static byte[] raw(DataType type, int size, int seed) {
        byte[] bytes = new byte[size];
        for (int i = 0; i < size; i++) bytes[i] = type == DataType.BOOL ? (byte) ((i + seed) & 1) : (byte) (0x91 + seed + i);
        return bytes;
    }
}
