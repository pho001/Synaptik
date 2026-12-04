/**
 * Bundled IREE compiler and synchronous HAL/VM provider. CPU uses local-task; Metal is explicit and
 * available only in supporting host packages. The compiler/linker/runtime are verified packaged
 * resources; runtime invocation needs neither Python nor PATH tools. Ordinal zero and O1/O2/O3 are
 * admitted explicitly. Unsupported dtypes/operations reject without demotion or CPU fallback.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="providerSelection"}
 *
 * @see io.github.pho001.synaptik.iree.IreeBackend
 * @see io.github.pho001.synaptik.runtime.Runtimes
 */
package io.github.pho001.synaptik.iree;
