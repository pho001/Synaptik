package io.github.pho001.synaptik.execution;

import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class SpecializationCacheTest {
    @Test void capacityOneReleasesEveryEvictedLeaseExactlyOnce() {
        var released = new ArrayList<String>();
        var cache = new SpecializationCache<String, String>(1, released::add);
        try (cache) {
            assertNull(cache.get("a"));
            cache.retain("a", "first a");
            assertNull(cache.get("b"));
            cache.retain("b", "b");
            assertEquals(List.of("first a"), released);
            assertNull(cache.get("a"));
            cache.retain("a", "second a");
            assertEquals(List.of("first a", "b"), released);
            assertEquals("second a", cache.get("a"));
        }
        cache.close();
        assertEquals(List.of("first a", "b", "second a"), released);
    }

    @Test void selectingAnOlderLeasePromotesItButAdmissionDoesNot() {
        var released = new ArrayList<String>();
        try (var cache = new SpecializationCache<String, String>(2, released::add)) {
            cache.retain("a", "a");
            cache.retain("b", "b");
            assertEquals("a", cache.get("a"));
            assertTrue(cache.containsKey("b"));
            cache.retain("c", "c");
            assertEquals(List.of("b"), released);
            assertNull(cache.get("b"));
            assertEquals("a", cache.get("a"));
        }
    }

    @Test void aFailedReleaseDoesNotLeaveAnEvictedLeaseSelectable() {
        var released = new ArrayList<String>();
        var failure = new IllegalStateException("cannot release a");
        try (var cache = new SpecializationCache<String, String>(1, lease -> {
            released.add(lease);
            if (lease.equals("a")) throw failure;
        })) {
            cache.retain("a", "a");
            assertSame(failure, assertThrows(IllegalStateException.class, () -> cache.retain("b", "b")));
            assertNull(cache.get("a"));
            assertEquals("b", cache.get("b"));
        }
        assertEquals(List.of("a", "b"), released);
    }
}
