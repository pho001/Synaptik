package io.github.pho001.synaptik.xla.execution;

import org.junit.jupiter.api.Test;

import java.nio.file.Path;
import java.util.List;

import static io.github.pho001.synaptik.xla.execution.XlaRuntimeOptions.Allocator.*;
import static org.junit.jupiter.api.Assertions.*;

class XlaMetalOptionsTest {
    @Test
    void rejectsFractionsThatAreInvalidOrBecomeZeroInThePjrtFloatUnion() {
        var bfc = XlaRuntimeOptions.metal().allocator(BFC);
        for (double fraction : new double[]{Double.NaN, Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY,
                -0.1, -0.0, 0.0, 1.000001, Double.MIN_VALUE, (double) Float.MIN_VALUE / 4}) {
            assertThrows(IllegalArgumentException.class, () -> bfc.memoryFraction(fraction), "fraction=" + fraction);
        }
        assertEquals((double) Float.MIN_VALUE, bfc.memoryFraction(Float.MIN_VALUE).memoryFraction());
        assertEquals(1.0, bfc.memoryFraction(1.0).memoryFraction());
    }

    @Test
    void enforcesAllocatorTransitionsWithoutChangingExistingOptions() {
        var platform = XlaRuntimeOptions.metal();
        assertThrows(IllegalArgumentException.class, () -> platform.memoryFraction(0.25));
        assertThrows(IllegalArgumentException.class, () -> platform.preallocate(true));
        var bfc = platform.allocator(BFC);
        var configured = bfc.memoryFraction(0.25).preallocate(true).device(0);
        assertEquals(1.0, bfc.memoryFraction());
        assertFalse(bfc.preallocate());
        assertEquals(PLATFORM, platform.allocator());
        assertEquals(BFC, configured.allocator());
        assertEquals(0.25, configured.memoryFraction());
        assertTrue(configured.preallocate());
        assertThrows(IllegalArgumentException.class, () -> configured.allocator(PLATFORM));
        assertThrows(IllegalArgumentException.class, () -> configured.preallocate(false).allocator(PLATFORM));
        assertThrows(IllegalArgumentException.class, () -> configured.memoryFraction(1.0).allocator(PLATFORM));
        assertEquals(PLATFORM, configured.preallocate(false).memoryFraction(1.0).allocator(PLATFORM).allocator());
    }

    @Test
    void rejectsExplicitAllocatorControlsOnCpuAndExternalPluginsEvenForDefaultValues() {
        for (var options : List.of(XlaRuntimeOptions.cpu(1), XlaRuntimeOptions.plugin(Path.of("not-loaded.dylib"), "a".repeat(64)))) {
            assertThrows(IllegalArgumentException.class, () -> options.allocator(PLATFORM));
            assertThrows(IllegalArgumentException.class, () -> options.memoryFraction(1.0));
            assertThrows(IllegalArgumentException.class, () -> options.preallocate(false));
        }
    }

    @Test
    void rejectsMetalOrdinalsOtherThanTheExplicitlyVisibleDevice() {
        assertThrows(IllegalArgumentException.class, () -> XlaRuntimeOptions.metal().device(-1));
        assertThrows(IllegalArgumentException.class, () -> XlaRuntimeOptions.metal().device(1));
    }
}
