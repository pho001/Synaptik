/**
 * Explicit training-graph construction and frozen optimizer configuration.
 *
 * <p>A request names its scalar objective, ordered transient leaves, complete model state and exact selected parameter paths. Step factories differentiate and freeze updates outside ambient autocast. Loss scaling guards optimizer acceptance, not explicit model updates; accumulation stores SUM gradients, never an implicit mean. Raw-state continuation requires the same frozen configuration, not merely equal shape.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="optimizerPolicies"}
 *
 * @see io.github.pho001.synaptik.training.TrainingStep
 */
package io.github.pho001.synaptik.training;
