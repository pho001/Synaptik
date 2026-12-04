/**
 * Borrowing execution facade, detached host values and owned compiled stateful sessions.
 *
 * <p>Tensor expressions carry no storage. HostValue owns independent immutable native-order bytes; DeviceBuffer and compiled results are closeable runtime leases. A session borrows its runtime and argument buffers while owning code and successive named-state versions. State commits before later publication download, so post-commit materialization failures do not roll back training.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
 *
 * @see io.github.pho001.synaptik.execution.Execution
 */
package io.github.pho001.synaptik.execution;
