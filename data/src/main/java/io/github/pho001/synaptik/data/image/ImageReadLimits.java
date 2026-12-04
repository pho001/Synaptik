package io.github.pho001.synaptik.data.image;

/**
 * Complete encoded-content and first-frame pixel limits; not a codec/plugin sandbox.
 * For example, {@code new ImageReadLimits(1_000_000, 640L * 480)} bounds bytes and decoded area.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="resourcePolicies"}
 * @param maxBytes nonnegative total encoded byte ceiling, including unread trailers
 * @param maxPixels nonnegative first-frame width-times-height ceiling, also bounded by Java storage
 */
public record ImageReadLimits(long maxBytes, long maxPixels) {
    /**
     * Sets independent encoded-byte and first-frame area ceilings.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="resourcePolicies"}
     * @param maxBytes nonnegative complete encoded-byte allowance, including trailers
     * @param maxPixels nonnegative decoded area; zero cannot admit a positive-size image
     * @throws IllegalArgumentException if either ceiling is negative
     */
    public ImageReadLimits {
        if (maxBytes < 0 || maxPixels < 0) {
            throw new IllegalArgumentException("Image limits must be nonnegative");
        }
    }

    /**
     * {@return 64 MiB encoded bytes and 16,000,000 first-frame pixels}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="resourcePolicies"}
     */
    public static ImageReadLimits defaults() {
        return new ImageReadLimits(64L * 1024 * 1024, 16_000_000L);
    }
}
