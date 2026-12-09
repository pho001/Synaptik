<!-- docusaurus
title: Studio prediction
-->

# Studio prediction

Run a saved model or snapshot against separate prediction inputs. Prediction does not modify the active training run.

## Predict and verify publication

1. **Choose the model and inputs in Predict.** A full training snapshot works directly, using its saved model state. In `inputs.synbatches`, supply only the required positional inputs, in model order. Check that the public input and output ports are dense tensors for batch mode, including on structured graphs. Studio uses saved initializer defaults; for named per-call overrides, use [Java](onnx.md#execute-in-java).
2. **Set the output path and run.** Batch prediction requires a `.synbatches` destination. Predict keeps its own model, input and output draft and Device settings. Select **Run prediction**. To use different inputs, see **Other prediction modes** for **Generate text...** or **Camera prediction...**.
3. **Check publication before opening the file.** The receipt confirms publication after the entire output writer completes successfully. Independent saved-output preview also waits for owner cleanup. A partial or failed run is not a completed prediction file.

**While it runs**, use **Overview**, **Trace**, **Output** and **Setup** to inspect progress or the source model. Prediction supports cooperative stop, not training-only pause or checkpoint controls.

**Variable output shapes:** For polymorphic inference, Studio writes actual output descriptors with every batch in version-2 `.synbatches`. Ranks and extents may vary, including rank zero and zero extents. Studio and Java's `BatchFiles.open` both open version 1 (fixed signature) and version 2 (variable signature).

For headless prediction, run:

```sh
synaptik predict --model model.synmodel --data inputs.synbatches --output predictions.synbatches \
  --runtime xla --backend cpu
```

Direct CLI prediction is always headless. Returning to the last detached report in Studio performs no new compilation or numerical work.

### Generate text

1. **Match the model and vocabulary.** Open **Predict → Generate text...** with a next-character model or checkpoint. Choose the `.vocabulary.tsv` from training data preparation; Studio uses the saved training vocabulary when it can find it. The model must take one `INT32` or `INT64` input of shape `[batch, context]`, with floating-point logits of shape `[batch, vocabulary size]` in the first output. Before compiling, Studio checks that the output class count matches the vocabulary, including special IDs.
2. **Choose how to generate.** Enter an optional prefix, sample count and maximum number of new characters. **Greedy** always picks the highest-scoring character; **Sample** uses temperature and a seed.

**To let the model learn when to stop**, enable **End-of-word token** when preparing a new vocabulary and train on the resulting data. Count the extra `<EOS>` token in both the embedding vocabulary and output width. With no `<EOS>`, generation stops at the character limit.

### Camera prediction

1. **Check the model and camera.** Match the input layout, pixel scale and offset used for training. The model takes one floating-point input with fixed shape `[batch, channels, height, width]` or `[batch, height, width, channels]` and one or three channels. In **Predict → Camera prediction...**, select the camera index.
2. **Capture and inspect.** Choose **Capture and predict** to classify one frame. Studio resizes it to the input size and reuses it across the batch. For classification, check the highest-scoring classes from the first batch row. An optional UTF-8 labels file maps each line to a class, starting at class 0.
3. **Save the frame if needed.** In **Camera result**, choose **Save captured images...**. In the new directory, `camera.png` is the same capture and `model-input.png` is the first image supplied to the model, with tensor values from 0 to 1 displayed as pixel intensities.

**Camera access:** Studio uses AVFoundation on macOS and V4L2 on 64-bit x86 or ARM Linux. No extra camera software is required. On macOS, grant camera access to the terminal running Studio if prompted. Studio turns off horizontal mirroring on the capture connection when supported. On Linux, camera index `N` refers to `/dev/videoN`.

## Related topics

- [Studio user guide](studio.md)
- [Studio models and data](studio-model-data.md)
- [Studio command-line reference](studio-cli.md)
- [ONNX import and export](onnx.md)
