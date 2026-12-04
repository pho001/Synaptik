/**
 * Indexed CPU samples, lazy identified views and deterministic stage-local augmentation.
 * No dataset owns Tensor storage or a native runtime. Per-read resources must be closed before
 * publishing fully materialized samples; file manifests verify actual bytes independently of paths.
 * <p>Start with {@link io.github.pho001.synaptik.data.Datasets}; use explicit versioned callback IDs
 * when lazy execution sources must resume. CPU augmentation coordinates are distinct from graph RNG state.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="deterministicTransforms"}
 * @see io.github.pho001.synaptik.data.sampling.BatchSampler
 */
package io.github.pho001.synaptik.data;
