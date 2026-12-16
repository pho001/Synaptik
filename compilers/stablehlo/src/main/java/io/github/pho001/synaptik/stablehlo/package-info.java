/**
 * Shared static specialization and semantic StableHLO emission, without opening a native runtime.
 *
 * <p>StableHloLowering handles ordinary graphs and resolves schema-ordered physical state bindings
 * for state transitions. StableHloModule contains detached text plus target policy, exact
 * argument/result descriptors, aliased publication mappings and optional private first-error status.
 * Backend native compilation is a later operation.
 * Prepared gradient expressions are lowered as ordinary values, not differentiated again.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="lowerWithoutRuntime"}
 *
 * @see io.github.pho001.synaptik.stablehlo.StableHloTarget
 * @see io.github.pho001.synaptik.stablehlo.StatefulProgram
 */
package io.github.pho001.synaptik.stablehlo;
