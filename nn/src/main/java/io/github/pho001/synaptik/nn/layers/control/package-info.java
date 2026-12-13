/**
 * Composition of named model branches over a common input tuple.
 * Branches run in declaration order, so a later branch can read an earlier branch's state update.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BranchCompositionExamples" region="mergingStack"}
 * @see io.github.pho001.synaptik.nn.model.BranchBuilder
 */
package io.github.pho001.synaptik.nn.layers.control;
