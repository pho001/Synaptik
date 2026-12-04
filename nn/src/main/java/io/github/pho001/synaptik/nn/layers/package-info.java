/**
 * Reusable symbolic layer factories over public tensor operations. Factories declare canonical named state and cold recipes; forwards construct expressions and explicit mode-dependent updates, never eager parameter storage.
 * <p>Initialized consumer example:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="attentionBlock"}
 * @see io.github.pho001.synaptik.nn.model.Model
 * @see io.github.pho001.synaptik.nn.layers.Layers
 * @see io.github.pho001.synaptik.nn.layers.Activations
 * @see io.github.pho001.synaptik.nn.layers.Transforms
 * @see io.github.pho001.synaptik.nn.layers.Reductions
 * @see io.github.pho001.synaptik.nn.layers.Pooling
 * @see io.github.pho001.synaptik.nn.layers.Selection
 * @see io.github.pho001.synaptik.nn.layers.Constants
 * @see io.github.pho001.synaptik.nn.layers.Merging
 */
package io.github.pho001.synaptik.nn.layers;
