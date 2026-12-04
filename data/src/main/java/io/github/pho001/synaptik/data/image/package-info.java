/**
 * Bounded content-detected ImageIO frame-zero decoding to detached nonpremultiplied ARGB8/sRGB pixels.
 * Explicit encoded-byte/pixel ceilings are not a codec sandbox. No resize, EXIF orientation correction,
 * channel normalization or alpha compositing is implied; RGB access simply discards alpha.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="tinyReaders"}
 * @see io.github.pho001.synaptik.data.image.ImageReaders
 */
package io.github.pho001.synaptik.data.image;
