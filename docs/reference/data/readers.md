<!-- docusaurus
title: Text, image and embedding readers
sidebar_position: 3
-->

# Text, image and embedding readers

Choose `TextReaders` for decoded text or lines, `ImageReaders` for pixels from frame zero, and `GloveReader` for requested embedding vectors. All return detached CPU values: they neither infer a model input signature nor upload a [device buffer](../../appendix/glossary.md#buffer). Use a path overload to let the reader open and close the file; stream overloads borrow streams. See [dataset ownership](datasets.md) and the [data guide](../../guides/data.md) to compose readers into a pipeline.

<ApiExample file="DataPersistenceExamples.java" region="tinyReaders" />

## Text: all overloads

`TextReaders` exposes two operations, `read` and `lines`, each in four forms:

| Form | Explicit arguments | Result |
|---|---|---|
| `read(Path)` / `lines(Path)` | File to open and close; UTF-8 and default limits | Exact string / immutable line list |
| `read(Path,Charset,TextReadLimits)` / matching `lines` | File, nonnull charset, nonnegative byte/UTF-16 limits | Strict explicitly encoded content |
| `read(InputStream)` / `lines(InputStream)` | Caller-owned borrowed stream; UTF-8/default limits | Same decoding without closing the stream |
| `read(InputStream,Charset,TextReadLimits)` / matching `lines` | Borrowed stream, charset, limits | Same strict explicit policy |

All variants reject malformed/unmappable input rather than insert replacement characters. They read complete bounded content; they are not lazy line iterators. `read` performs no extra trimming, BOM removal or line-ending normalization after decoding. Default UTF-8 preserves a BOM as U+FEFF; explicit charsets follow their decoder's BOM semantics (`UTF_16` consumes an initial BOM as byte-order metadata). `lines` then uses JDK `String.lines`: CR/LF/CRLF recognized, terminators omitted, no synthetic trailing empty line. Limits apply before splitting: encoded BOM bytes always count toward `maxBytes`, while only decoder-emitted characters—including a preserved BOM, if any—count toward `maxChars`.

`new TextReadLimits(maxBytes,maxChars)` requires both fields nonnegative. `maxBytes()` counts all encoded source bytes; `maxChars()` counts decoded UTF-16 code units, not code points or tokens. `defaults()` is `(64*1024*1024,16*1024*1024)`. Both allocation and source I/O can still fail below a ceiling.

```java
byte[] encoded = "A\r\nB\n".getBytes(StandardCharsets.UTF_8);
try (var input = new ByteArrayInputStream(encoded)) {
    var limits = new TextReadLimits(32, 8);
    var lines = TextReaders.lines(input, StandardCharsets.UTF_8, limits);
    // lines=["A","B"]; bytes/characters include the removed terminators.
}
```

Imports: `java.io.ByteArrayInputStream`, `java.nio.charset.StandardCharsets`, `...data.text.TextReaders` and `TextReadLimits`. The caller closes `input`; the reader would leave it open even on decoding failure.

## Images: all overloads and channels

`ImageReaders.read(Path)`, `read(Path,ImageReadLimits)`, `read(InputStream)` and `read(InputStream,ImageReadLimits)` differ only in source ownership and default versus explicit limits. Path forms open/close; stream forms borrow without closing on success or failure.

ImageIO selects a reader from content, not filename suffix. The implementation bounds/caches all encoded bytes in memory before reading frame zero. `ImageReadLimits(maxBytes,maxPixels)` requires nonnegative values; defaults are 64 MiB and 16,000,000 pixels. Pixels must additionally fit both the packed ARGB and three-component RGB Java-array representations. Positive width/height and their product are checked before reading pixels. ImageIO plugins can have their own CPU/memory behavior; these bounds are not a hostile-codec sandbox.

`ImageData` is immutable and reader-created:

| Call | Coordinates/ownership | Result |
|---|---|---|
| `width()`, `height()` | No arguments | Positive decoded frame-zero dimensions |
| `argb(x,y)` | Zero-based x in width, y in height | Packed `0xAARRGGBB`; bounds checked |
| `argbPixels()` | Allocates a defensive copy | Row-major `int[height*width]` |
| `rgb()` | Allocates a defensive copy and discards alpha | HWC packed `int[height*width*3]`, channels 0–255 |

Pixels are nonpremultiplied ARGB8 in sRGB. Higher-depth/color-model source content is converted to those eight-bit channels. EXIF orientation is not applied; frames beyond zero are ignored. No resize, RGB-to-grayscale, alpha compositing, axis transpose or `[0,1]` normalization happens automatically. For pixel $(x,y)$ and channel $c\in\{0,1,2\}$, the HWC flattened index is $3(yW+x)+c$, with $W$ image width and channel order R,G,B.

## Requested GloVe vectors

`GloveReader.read(path,requestedTokens)` takes a file and ordered tokens. Tokens must be nonempty and contain no `Character.isWhitespace` code points; no case folding or normalization occurs. Repeated requests are allowed and produce repeated output rows. It opens/closes the file, decodes strict UTF-8 one bounded line at a time, accepts CR/LF/CRLF and enforces `MAX_LINE_BYTES = 1,048,576` excluding line terminators.

Every source row needs a positive equal component count, including unrequested rows. Only requested components are numerically parsed and must be finite float values. Duplicate occurrences of a selected token in the source reject. An empty source rejects. Errors identify source path and line where applicable. The implementation retains only requested numerical vectors rather than an entire pretrained vocabulary, but still scans the complete source for width/duplicate validation.

`EmbeddingVectors.dimension()` returns the positive row width; `size()` is requested row count, including duplicates/missing rows. `contains(requestedRow)` bounds-checks and distinguishes actual source presence. `copyRowTo(requestedRow,destination,offset)` requires a valid row, enough caller-owned `float[]` capacity from offset and a present source row. It copies `dimension()` floats and throws `IllegalStateException` for a missing row; missing does not mean a zero embedding. Choose an explicit missing-row initialization policy in the application/embedding setup, not in the decoder.

## Explicit aligned GloVe loading

<ApiExample file="TrainingExamples.java" region="embeddingRows" />

`GloveSource` reads the file only when you call `load()`. Supply the frozen vocabulary with `alignTo(tokenizer)`. Rows 0 and 1 belong to PAD and UNK. Ordinary tokens start at ID 2. Choose each reserved row independently with `padding` and `unknown`. Both default to zero. `EmbeddingRow.mean()` averages the ordinary vocabulary tokens found in the file and fails if none were found. `fromToken(token)` requires an exact match, even for a token outside the vocabulary.

Each load returns a fresh table. You own its row-major float array. `EmbeddingWeights.copyOf(table.rows(), table.dimension(), table.values())` takes an independent copy for model initialization. The model controls precision and which parameters are trainable.

<ApiExample file="TrainingExamples.java" region="embeddingPolicies" />

The example omits `dog` from the source. `MissingTokens.ERROR` rejects the missing token by default. `ZERO` fills its row with zeros and `USE_UNKNOWN` copies the configured UNK row.

## Related topics

[Dataset decoder IDs](datasets.md) · [Tokenization](sequences.md) · [Embedding/NN reference](../nn/index.md) · [Host values](../../guides/tensors-and-state.md) · [Execution](../../guides/execution.md) · [Java API](../api/index.md) · [Glossary](../../appendix/glossary.md)

## Explicit overload example

<ApiExample file="DataPersistenceExamples.java" region="textReadOverloads" />

<ApiExample file="DataPersistenceExamples.java" region="textLineOverloads" />

<ApiExample file="DataPersistenceExamples.java" region="imageReadOverloads" />

Charset-specific BOM behavior is independently bounded and observable:

<ApiExample file="DataPersistenceExamples.java" region="readerOverloads" />

The fresh in-memory streams are separate inputs because successful decoding consumes each to EOF.
The application owns every borrowed stream; path overloads own their own file handles. Both default
and explicitly bounded forms are checked against actual text/line/pixel contents.
