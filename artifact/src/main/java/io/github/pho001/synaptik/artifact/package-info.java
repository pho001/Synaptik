/**
 * Detached logical model/training/evaluation programs plus exact current state and bounded SYNMODEL I/O.
 * Artifacts preserve allowlisted logical graphs, explicit ABI/specialization metadata, defaulted
 * inference input declarations, optional detached NN structure and source descriptions, not frontend
 * lambdas, live layers or native executables.
 * Loading validates semantics/state before publication; compiling for a supported installed backend
 * is a separate operation. Model artifacts omit dataset callbacks/cursors, which belong to coherent
 * execution-layer run checkpoints.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="artifactRoundTrip"}
 * @see io.github.pho001.synaptik.artifact.Artifacts
 */
package io.github.pho001.synaptik.artifact;
