/**
 * Shared static specialization and semantic StableHLO emission, without opening a native runtime.
 *
 * <p>StableHloLowering handles ordinary captured graphs; StatefulLowering additionally resolves
 * schema-ordered physical state bindings. StableHloCompiler adapts both to the neutral compiler SPI.
 * StableHloModule contains detached text plus exact argument/result descriptors, aliased publication
 * mappings and optional private first-error status. Backend native compilation is a later operation.
 * Prepared gradient expressions are lowered as ordinary values, not differentiated again.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="lowerWithoutRuntime"}
 *
 * @see io.github.pho001.synaptik.runtime.Program
 * @see io.github.pho001.synaptik.runtime.spi.ProgramCompiler
 */
package io.github.pho001.synaptik.stablehlo;
