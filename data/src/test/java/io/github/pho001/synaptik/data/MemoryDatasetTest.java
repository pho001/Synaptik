package io.github.pho001.synaptik.data;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class MemoryDatasetTest {
    @Test void snapshotsOuterListAndPreservesSampleIdentityAndOrder() throws Exception {
        var first = new StringBuilder("first");
        var second = new StringBuilder("second");
        var values = new ArrayList<>(List.of(first, second));
        Dataset<CharSequence> dataset = Datasets.memory(values);
        values.set(0, new StringBuilder("replacement"));
        values.clear();
        assertEquals(2, dataset.size());
        assertSame(first, dataset.get(0));
        assertSame(second, dataset.get(1));
        first.append(" changed");
        assertEquals("first changed", dataset.get(0).toString());
        assertThrows(IndexOutOfBoundsException.class, () -> dataset.get(-1));
        assertThrows(IndexOutOfBoundsException.class, () -> dataset.get(2));
    }

    @Test void permitsEmptyDatasetsAndRejectsNullListsAndSamples() {
        var empty = Datasets.memory(List.of());
        assertEquals(0, empty.size());
        assertThrows(IndexOutOfBoundsException.class, () -> empty.get(0));
        assertThrows(NullPointerException.class, () -> Datasets.memory(null));
        assertThrows(NullPointerException.class, () -> Datasets.memory(Arrays.asList("first", null)));
    }
}
