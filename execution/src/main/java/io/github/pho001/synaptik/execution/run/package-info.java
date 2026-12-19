/**
 * Synchronous training ownership, safe-boundary controls, weighted metrics and exact run continuation.
 *
 * <p>The run caller alone owns numerical/source work. Observers sample detached snapshots and queue control/export/read requests; a paused loop still services bounded commands. A model document with a run continuation retains the acknowledged cursors and controller history. Saving only the model omits the data position. A failed operation can follow a committed numerical state transition.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
 *
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
package io.github.pho001.synaptik.execution.run;
