/**
 * Cold adapters from typed samples and fixed-batch files to explicit resumable sources.
 *
 * <p>Sources declare ordered concrete signatures and exact epoch geometry. Peek is idempotent; advance alone acknowledges a consumed batch. Lazy CPU prefetch is reconstructed from deterministic source identity and consumed position rather than serializing workers or queues. Bucket composites own distinct pristine children and preserve one global cursor while sharing one training session.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
 *
 * @see io.github.pho001.synaptik.execution.run.data.BatchSources
 */
package io.github.pho001.synaptik.execution.run.data;
