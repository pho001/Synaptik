/**
 * Compiler/native integration contracts, not a second application execution facade.
 *
 * <p>A RuntimeProvider pairs a ProgramCompiler with a BackendClient and transfers the opened client
 * to DeviceRuntime. The compiler lowers captured logical graphs; the client performs actual native
 * compilation and synchronized transfers/invocation. Every returned executable/buffer is owned and
 * must expose the exact physical descriptor and selected device ordinal. Inputs are borrowed and
 * never donated. Native children must be released before their client-owned context/resources.
 * Native libraries/installations may instead have documented process scope: XLA caches global PJRT
 * libraries and deletes extracted files on process exit, while IREE closes a per-client installation.</p>
 *
 * <p>The existing XLA PjrtClient and IREE IreeClient implementations are production walkthroughs.
 * Shared semantic lowering can be observed without native opening:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="lowerWithoutRuntime"}
 *
 * @see io.github.pho001.synaptik.runtime.RuntimeProvider
 * @see io.github.pho001.synaptik.runtime.Program
 * @see io.github.pho001.synaptik.runtime.DeviceRuntime
 */
package io.github.pho001.synaptik.runtime.spi;
