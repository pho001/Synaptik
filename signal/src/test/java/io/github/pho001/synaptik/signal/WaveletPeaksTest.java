package io.github.pho001.synaptik.signal;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;

class WaveletPeaksTest {
    @Test void twoMaximaAtOneScaleCannotSupplyTwoLevelsOfPersistence() {
        double[] rows = {
                1, 1, 1, 1, 1, 1, 1,
                0, 1, 0, 0, 0, 1, 0,
                0, 0, 0, 1, 0, 0, 0
        };
        var distances = new double[]{2, 2, 2};
        assertArrayEquals(new int[0], WaveletPeaks.find(rows, 7, distances, 1, 3, .5, 50, 3));
        assertArrayEquals(new int[]{1}, WaveletPeaks.find(rows, 7, distances, 1, 2, .5, 50, 3));
        assertArrayEquals(new int[]{1, 5}, WaveletPeaks.find(rows, 7, distances, 1, 1, .5, 50, 3));
    }

    @Test void closerBranchContinuesTheRidgeAcrossOneMissingScale() {
        double[] rows = {
                1, 2, 1, 1, 2, 1, 1,
                1, 1, 1, 1, 1, 1, 1,
                1, 2, 1, 1, 2, 1, 1,
                1, 1, 1, 2, 1, 1, 1
        };
        var distances = new double[]{0, 0, 2, 0};
        assertArrayEquals(new int[]{4}, WaveletPeaks.find(rows, 7, distances, 1, 3, 1, 50, 3));
        assertArrayEquals(new int[]{1, 4}, WaveletPeaks.find(rows, 7, distances, 1, 2, 1, 50, 3));
        assertArrayEquals(new int[0], WaveletPeaks.find(rows, 7, distances, 0, 3, 1, 50, 3));
    }

    @Test void competingRidgeCanUseTheNextAvailableMaximumWithinItsLimit() {
        double[] rows = {
                1, 1, 1, 1, 2, 1, 1, 2, 1,
                1, 1, 2, 1, 1, 2, 1, 1, 1
        };
        assertArrayEquals(new int[]{4, 7}, WaveletPeaks.find(rows, 9, new double[]{5, 0}, 0, 2, 1, 50, 3));
        assertArrayEquals(new int[]{4}, WaveletPeaks.find(rows, 9, new double[]{4.5, 0}, 0, 2, 1, 50, 3));
    }
}
