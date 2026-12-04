/**
 * Exact named static state declarations and detached immutable native-order raw snapshots.
 * Roles are semantic, not storage policies. Schema equality includes names, roles, dtypes and extents;
 * projections require exact declaration subsets and share only internally owned immutable bytes.
 * Snapshot factories retain no caller array, arena, Tensor or device allocation.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="stateRoundTrip"}
 * @see io.github.pho001.synaptik.state.StateSchema
 */
package io.github.pho001.synaptik.state;
