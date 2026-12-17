/**
 * Reusable symbolic layer factories over public tensor operations. Factories declare canonical named state and cold recipes; forwards construct expressions and explicit mode-dependent updates, never eager parameter storage.
 * <p>Initialized consumer example:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="attentionBlock"}
 * @see io.github.pho001.synaptik.nn.model.Model
 * @see io.github.pho001.synaptik.nn.model.ModelBuilder
 * @see io.github.pho001.synaptik.nn.layers.EmbeddingBuilder
 * @see io.github.pho001.synaptik.nn.layers.Selection
 * @see io.github.pho001.synaptik.nn.layers.control.ControlFlow
 * @see io.github.pho001.synaptik.nn.layers.control.Merging
 */
package io.github.pho001.synaptik.nn.layers;
