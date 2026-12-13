/**
 * Composition of named models with branches, repetition and loops.
 * {@link io.github.pho001.synaptik.nn.layers.control.ControlFlow} threads buffer and RNG updates through
 * the selected branch or successive iterations. {@link io.github.pho001.synaptik.nn.layers.control.Merging}
 * runs branches in declaration order so a later branch can read an earlier branch's state update.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BranchCompositionExamples" region="mergingStack"}
 * @see io.github.pho001.synaptik.nn.model.BranchBuilder
 */
package io.github.pho001.synaptik.nn.layers.control;
