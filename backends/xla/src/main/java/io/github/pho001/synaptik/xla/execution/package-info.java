/**
 * Immutable XLA-specific native client and compiler policy selection. CPU device count is the number
 * of addressable PJRT devices, not a thread count. Metal allocator controls are vendor-specific;
 * BFC memory fraction is not a universal process/physical-RAM cap. These values acquire no native
 * resources until passed to XlaBackend.open; use RuntimeConfiguration for neutral selection.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="xlaOptions"}
 *
 * @see io.github.pho001.synaptik.xla.XlaBackend
 * @see io.github.pho001.synaptik.runtime.RuntimeConfiguration
 */
package io.github.pho001.synaptik.xla.execution;
