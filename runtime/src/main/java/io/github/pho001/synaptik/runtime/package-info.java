/**
 * Device execution and explicit ownership of compiled StableHLO code and device values.
 *
 * <p>Start with {@link io.github.pho001.synaptik.runtime.Runtimes#catalog()} for cold provider
 * declarations and {@link io.github.pho001.synaptik.runtime.Runtimes#open} for real native admission.
 * A runtime owns its code and immutable device values. Functions, results, buffers and states must
 * be closed; independent retained leases do not outlive their owning runtime. Calls complete before
 * return, never donate inputs and publish no replacement state after checked rejection.</p>
 *
 * <p>{@link io.github.pho001.synaptik.stablehlo.StableHloLowering} constructs a static module.
 * Compiling creates native code for a device compatible with the module's lowering target.
 * Executing produces device values; numerical host materialization is explicit except for the
 * private four-byte checked status. Forward and gradient publications may alias a physical result.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="executeGradient"}
 *
 * @see io.github.pho001.synaptik.runtime.spi.BackendClient
 * @see io.github.pho001.synaptik.stablehlo.StableHloModule
 */
package io.github.pho001.synaptik.runtime;
