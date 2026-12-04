/**
 * Strict bounded text decoding, frozen exact whitespace vocabularies and explicit sequence collation.
 * Path readers open/close their streams; InputStream readers borrow even on failure. Decoding never
 * performs an extra trimming/BOM-removal pass or tokenization. Default UTF-8 preserves a BOM as U+FEFF;
 * explicit charsets retain decoder semantics (UTF_16 consumes its initial BOM as byte-order metadata).
 * Tokenization never fits or normalizes a vocabulary.
 * <p>Persist ordinary-token order and preprocessing policy as application assets for compatible resume.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="tokenPadding"}
 * @see io.github.pho001.synaptik.data.sequence.LongSequenceBatcher
 */
package io.github.pho001.synaptik.data.text;
