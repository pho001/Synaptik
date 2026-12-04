/**
 * Backend-neutral device execution, explicit resource ownership and checked physical program ABI.
 *
 * <p>Start with {@link io.github.pho001.synaptik.runtime.Runtimes#catalog()} for cold provider
 * declarations and {@link io.github.pho001.synaptik.runtime.Runtimes#open} for real native admission.
 * A runtime owns its code and immutable device values. Functions, results, buffers and states must
 * be closed; independent retained leases do not outlive their owning runtime. Calls complete before
 * return, never donate inputs and publish no replacement state after checked rejection.</p>
 *
 * <p>Lowering constructs a static program; compiling creates native code; executing produces device
 * values. Numerical host materialization is explicit except for the private four-byte checked status.
 * Forward and gradient publications may alias a physical result. Program metadata does not require
 * StableHLO: a provider can pair another representation with its own ProgramCompiler.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="executeGradient"}
 *
 * @see io.github.pho001.synaptik.runtime.spi.BackendClient
 * @see io.github.pho001.synaptik.runtime.spi.ProgramCompiler
 */
package io.github.pho001.synaptik.runtime;
