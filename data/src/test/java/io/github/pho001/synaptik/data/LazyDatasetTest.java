package io.github.pho001.synaptik.data;

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.SplittableRandom;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class LazyDatasetTest {
    @Test void indexedAndTransformsAreLazyUncachedAndUseDefaultContext() throws Exception {
        var reads = new AtomicInteger();
        var transforms = new AtomicInteger();
        Dataset<String> source = Datasets.indexed(5, "numbers.v1", (index, context) -> {
            reads.incrementAndGet();
            assertEquals(index, context.index());
            assertEquals(0, context.seed());
            assertEquals(0, context.epoch());
            return "sample" + index;
        });
        var dataset = source.map("uppercase.v1", (sample, context) -> {
            transforms.incrementAndGet();
            return sample.toUpperCase(java.util.Locale.ROOT);
        }).select(new int[]{4, 1, 4});
        assertEquals(3, dataset.size());
        assertTrue(dataset.identity().isPresent());
        assertEquals(0, reads.get());
        assertEquals(0, transforms.get());
        assertEquals("SAMPLE4", dataset.get(0));
        assertEquals("SAMPLE4", dataset.get(2));
        assertEquals(2, reads.get());
        assertEquals(2, transforms.get());
        assertThrows(IndexOutOfBoundsException.class, () -> dataset.get(-1));
        assertThrows(IndexOutOfBoundsException.class, () -> dataset.get(3));
        assertThrows(IndexOutOfBoundsException.class, () -> source.get(5));
        assertEquals(2, reads.get());
    }

    @Test void selectionRemapsOnlyInnerStageCoordinatesAndOwnsIndices() throws Exception {
        var seen = new ArrayList<String>();
        var source = Datasets.indexed(8, "coordinates.v1", (index, context) -> {
            seen.add("read:" + index + ":" + context.index());
            return context.random(91).nextLong();
        });
        int[] indices = {6, 2};
        var selected = source.map("inner.v1", (sample, context) -> {
            seen.add("inner:" + context.index());
            return sample ^ context.random(17).nextLong();
        }).select(indices).map("outer.v1", (sample, context) -> {
            seen.add("outer:" + context.index());
            return sample ^ context.random(17).nextLong();
        });
        indices[0] = 0;
        var context = new SampleContext(123, 4, 0);
        long expected = new SampleContext(123, 4, 6).random(91).nextLong()
                ^ new SampleContext(123, 4, 6).random(17).nextLong()
                ^ context.random(17).nextLong();
        assertEquals(expected, selected.get(0, context).longValue());
        assertEquals(List.of("read:6:6", "inner:6", "outer:0"), seen);
        seen.clear();
        assertEquals(expected, selected.get(0, context).longValue());
        // A second selection adds another stage-local remap, rather than retaining root coordinates.
        var nested = selected.select(new int[]{1});
        long nestedExpected = new SampleContext(123, 4, 2).random(91).nextLong()
                ^ new SampleContext(123, 4, 2).random(17).nextLong()
                ^ new SampleContext(123, 4, 1).random(17).nextLong();
        assertEquals(nestedExpected, nested.get(0, context).longValue());
    }

    @Test void contextStreamsHaveFrozenMixingAndDoNotShareMutableState() {
        var context = new SampleContext(-123, 5, 27);
        long seed = mix(mix(mix(mix(-123L + 0x9e3779b97f4a7c15L) ^ 5) ^ 27) ^ -9L);
        var expected = new SplittableRandom(seed);
        var actual = context.random(-9);
        for (int i = 0; i < 32; i++) assertEquals(expected.nextLong(), actual.nextLong());
        assertEquals(context.random(-9).nextLong(), context.random(-9).nextLong());
        assertNotEquals(context.random(1).nextLong(), context.random(2).nextLong());
        assertNotEquals(context.random(1).nextLong(), new SampleContext(-122, 5, 27).random(1).nextLong());
        assertNotEquals(context.random(1).nextLong(), new SampleContext(-123, 6, 27).random(1).nextLong());
        assertNotEquals(context.random(1).nextLong(), new SampleContext(-123, 5, 28).random(1).nextLong());
        assertThrows(IllegalArgumentException.class, () -> new SampleContext(0, -1, 0));
        assertThrows(IllegalArgumentException.class, () -> new SampleContext(0, 0, -1));
    }

    @Test void identityIncludesCountCallerConfigurationAndOrderedSelectionButNotCallbackObject() {
        var a = Datasets.indexed(3, "source.v1", (i, c) -> i);
        var b = Datasets.indexed(3, "source.v1", (i, c) -> i);
        assertEquals(a.identity(), b.identity());
        assertNotEquals(a.identity(), Datasets.indexed(4, "source.v1", (i, c) -> i).identity());
        assertNotEquals(a.identity(), Datasets.indexed(3, "source.v2", (i, c) -> i).identity());
        assertEquals(a.map("gain=2.v1", (s, c) -> s * 2).identity(),
                b.map("gain=2.v1", (s, c) -> s * 2).identity());
        assertNotEquals(a.map("gain=2.v1", (s, c) -> s * 2).identity(),
                a.map("gain=3.v1", (s, c) -> s * 3).identity());
        assertNotEquals(a.select(new int[]{0, 1}).identity(), a.select(new int[]{1, 0}).identity());
        assertNotEquals(a.select(new int[]{0}).identity(), a.select(new int[]{0, 0}).identity());
        assertTrue(Datasets.memory(List.of(1)).identity().isEmpty());
        assertTrue(Datasets.memory(List.of(1)).map("map.v1", (s, c) -> s).select(new int[]{0})
                .identity().isEmpty());
        // IDs explicitly declare compatibility, not purity or equivalence of arbitrary callbacks.
        assertEquals(a.map("declared.v1", (s, c) -> 1).identity(),
                a.map("declared.v1", (s, c) -> 2).identity());
    }

    @Test void validatesPlansWithoutReadingAndPropagatesIoFailures() {
        var calls = new AtomicInteger();
        var source = Datasets.indexed(2, "failing.v1", (i, c) -> {
            calls.incrementAndGet();
            throw new IOException("decode failed");
        });
        assertThrows(IllegalArgumentException.class, () -> Datasets.indexed(-1, "id", (i, c) -> i));
        assertThrows(IllegalArgumentException.class, () -> Datasets.indexed(0, "  ", (i, c) -> i));
        assertThrows(IllegalArgumentException.class, () -> Datasets.indexed(2, "v\uD800", (i, c) -> i));
        assertThrows(NullPointerException.class, () -> Datasets.indexed(0, "id", null));
        assertThrows(IllegalArgumentException.class, () -> source.map(" ", (s, c) -> s));
        assertThrows(IllegalArgumentException.class, () -> Datasets.memory(List.of(1)).map("v\uDC00", (s, c) -> s));
        assertThrows(NullPointerException.class, () -> source.map("id", null));
        assertThrows(NullPointerException.class, () -> source.select(null));
        assertThrows(IndexOutOfBoundsException.class, () -> source.select(new int[]{0, 2}));
        assertThrows(IndexOutOfBoundsException.class, () -> source.select(new int[]{-1}));
        assertEquals(0, calls.get());
        assertEquals(0, source.select(new int[0]).size());
        assertThrows(IOException.class, () -> source.map("identity.v1", (s, c) -> s).get(0));
        assertEquals(1, calls.get());
        assertEquals(0, Datasets.indexed(0, "empty", (i, c) -> i).size());
    }

    private static long mix(long z) {
        z = (z ^ (z >>> 30)) * 0xbf58476d1ce4e5b9L;
        z = (z ^ (z >>> 27)) * 0x94d049bb133111ebL;
        return z ^ (z >>> 31);
    }
}
