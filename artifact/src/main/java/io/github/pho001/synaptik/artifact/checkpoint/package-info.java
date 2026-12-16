/**
 * Bounded SYNSTATE V1 exact named-value persistence, independent of graphs and native execution.
 * Raw big-endian wire lanes preserve floating bits, including NaN payloads. Complete exact schema,
 * resource ceilings, canonical BOOL, SHA-256 and file EOF are checked before publication. Checksums
 * detect corruption, not authenticity. File saves force a sibling temporary and require atomic replacement;
 * stream overloads borrow ownership/framing and do not provide atomic publication.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="stateRoundTrip"}
 * @see io.github.pho001.synaptik.artifact.checkpoint.Checkpoint
 */
package io.github.pho001.synaptik.artifact.checkpoint;
