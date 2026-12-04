/**
 * Strict declarative numeric, image and whitespace-text input pipelines.
 *
 * <p>Configuration is closed-schema UTF-8 properties with explicit dtypes/shapes, batching/tail behavior and bounded previews. Saved properties preserve their original path-resolution base but do not embed external corpus or vocabulary files. A preview shows manifest order, never claims current shuffled-batch membership.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
 *
 * @see io.github.pho001.synaptik.execution.run.data.pipeline.PipelineConfig
 */
package io.github.pho001.synaptik.execution.run.data.pipeline;
