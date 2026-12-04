/**
 * Frozen native learning-rate factor policies and detached runtime schedule state.
 *
 * <p>The schedule advances only on accepted optimizer applications. Its F64 base/factor values and INT64 accepted count are explicit persisted state. Changing the runtime base does not recompile the graph or alter the factor horizon; source batches and microbatch accumulation are different counters.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="optimizerPolicies"}
 *
 * @see io.github.pho001.synaptik.training.schedule.LearningRateSchedule
 */
package io.github.pho001.synaptik.training.schedule;
