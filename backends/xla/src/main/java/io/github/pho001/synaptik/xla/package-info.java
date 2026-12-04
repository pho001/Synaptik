/**
 * Explicit XLA/PJRT provider with pinned packaged CPU, optional experimental Graft Metal and an
 * explicit checksum-verified external-plugin route. Discovery and configuration remain cold;
 * opening performs actual native host/ABI/device admission. Failure never substitutes another
 * provider/device or silently changes graph precision.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="xlaOptions"}
 *
 * @see io.github.pho001.synaptik.runtime.Runtimes
 * @see io.github.pho001.synaptik.xla.execution.XlaRuntimeOptions
 */
package io.github.pho001.synaptik.xla;
