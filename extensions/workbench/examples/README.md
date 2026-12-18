# Workbench notebooks

Open each notebook with Workbench and use **Notebook → Restart & Run All**.

- [Examples](Examples.ipynb) plots a ReLU and displays a residual network.
- [Signal processing](fft-a-impulsni-odezva.ipynb) walks through FFTs, filters, spectral estimation and linear systems.
- [Stereo WAV](stereo/stereo-wav.ipynb) loads the accompanying recording. Keep the WAV next to the notebook when moving it. The example writes the filtered WAV under `output/workbench-stereo-wav` beside the notebook.
- [Czech character transformer](cesky-transformer-trenink.ipynb) trains a small model and generates words. It reads [a small UTF-8 word list](ceskaslova.txt) beside the notebook. Set the first cell's `corpus` path to use a different list.

## Guitar Effects Workflow

Open [Guitar Effects](guitar/Guitar%20Effects.workflow.json) and select **Run workflow**. The included synthetic guitar phrase feeds two branches. On the left, **Cabinet EQ** uses high-pass and low-pass **FIR Filter** blocks with cutoffs of 150 Hz and 2.2 kHz. On the right, **Echo** resamples to 32 kHz, pads the tail and uses two **Delay** blocks to produce repeats at 270 and 540 ms. The first **Mix** sets the relative levels of the repeats and the second blends them with the dry signal.

Play the dry clip from **Audio Input → Output** and each effect from its **Audio Output → Output**. Use **Export…** on the output block to save the processed WAV. To adjust the echo spacing, change both **Delay** sample counts and leave at least that much total time in **Trim & Pad → Pad after**. At 32 kHz, 32 samples correspond to 1 ms.

## Audio Classification Workflow

Open [Audio Classification](audio-classification/Audio%20Classification.workflow.json) and select **Run workflow**. The left branch prepares 32 synthetic WAV clips labeled by their class folders, splits the dataset and trains a two-class model. See the loss curve in **Train → Output** and accuracy on held-out clips in **Evaluate → Output**.

Both **Subworkflow** blocks point to [prepare-audio](audio-classification/prepare-audio.workflow.json). It takes the left channel, resamples to 8 kHz, computes an STFT, and averages 12 log-mel bands over time in the STFT dtype. The final **Cast** converts those averages to the classifier’s FLOAT32 input type. A Subworkflow with an **Audio Dataset** on its first input applies the same graph to each WAV and preserves its class label. The right branch uses it for a single recording. Choose `try-low.wav` or `try-high.wav` in **Audio Input** and view scores in **Prediction View → Output**.

Double-click either **Subworkflow** to edit the shared preparation in the same tab. Save it, return via **← Audio Classification**, and select **Run workflow**. The workflow prepares the training data again and uses the updated features for both training and inference.

Double-click **Model** to edit the supplied native classifier in the same Workflow tab. Use the breadcrumb to return. Saving an edited model as a `.synmodel` updates the block's file. Save the workflow to keep that reference.

To try 16 mel bands, set **Mel Features → Mel bands** to 16 in the shared Subworkflow, save it and run **Audio Classification**. The **Training data** wire marks the mismatch with the model's 12-feature input. Open **Model → Input → Parameters** and leave **Batch size** at **Dynamic**. Select **Features → From workflow** to take the width of 16 from **prepare-audio → Features**. Apply the input shapes and save the model, then run the workflow again to train and predict with 16 features. The inference reshape adds a single-recording batch axis and infers the feature count.

[Bind in Train](<audio-classification/Audio Classification - Bind in Train.workflow.json>) starts with a **Model Builder** input of `batch features`. Run the workflow to bind `features = 16` from the first prepared batch. **Train → Output** shows the binding and offers **Save bound model…**. Save the workflow to keep the binding between sessions. If the preparation later supplies a different width, inspect the marked connection. To start over with a new width, use **Reset input binding…** in **Train → Parameters**.

## Generated Signal Workflow

Open [Signal Generator → FIR](signal-generator-fir.workflow.json) and select **Run workflow**. The generator sweeps from 200 Hz to 3.2 kHz in two seconds. A low-pass FIR with a cutoff at 1.25 kHz attenuates the latter part of the sweep.

Find **Signal Generator** under **Signal → Sampling**. It supports sine, square, triangle, sawtooth and linear chirp and sends the same signal to both stereo channels. The **Waveform** and **Spectrogram** blocks are under **Visualization**. Open **Output** on each block to see the signal before or after filtering.

## Resampling Workflow

Open [Resample](resample.workflow.json) and select **Run workflow**. The square wave starts at 16 kHz. A **Resample** block under **Signal → Sampling** converts it to 24 kHz and a second block converts it to 6 kHz. Compare **Waveform** and **Spectrum** at the input and on both branches. The 250 Hz fundamental stays in place and downsampling filters out harmonics above the new 3 kHz Nyquist frequency.

Set **Target sample rate (Hz)** in **Parameters**. Synaptik uses polyphase filtering with reflected boundaries and updates the sample rate for downstream blocks.

## Denoising and Smoothing Workflow

Open [Wiener denoising](wiener-denoising.workflow.json) and select **Run workflow**. The first generator uses **Added noise RMS** to mix white Gaussian noise into a 1 kHz tone. A second generator in **White noise** mode produces a noise-only reference with a different seed. Its **Amplitude / noise RMS** matches the added noise level.

Find **Wiener Filter** under **Signal → Denoising**. Connect matching sample rates to **Signal** and **Noise reference**. The reference can be shorter than the signal. Inspect **Waveform** and **Spectrogram** on each side of the filter to compare both channels. The generator draws separate noise for each stereo channel.

**Local Wiener** in the same category estimates noise from the input. It uses the same noisy tone and the same two input plots as **Wiener Filter**, with its own output plots. **Median Filter** under **Signal → Smoothing** uses a separate 250 Hz tone with single-sample spikes. The generator's **Spike interval (samples)** sets their spacing. Both filters accept an odd window length in **Parameters**.

## Filters and State Estimation Workflow

Open [Filters and state estimation](filters-and-estimation.workflow.json) and select **Run workflow**. The upper branch shows a chirp before and after a causal Butterworth low-pass. Select the **IIR Filter (SOS)** block's **Output** to see its impulse and frequency responses.

**Signal → Filters** has **FIR** and **IIR** groups with Low-pass, High-pass, Band-pass and Band-stop presets. Each preset selects a mode on the same type of block. The IIR parameters offer Butterworth, Chebyshev I/II and Elliptic designs. The frequency edges are at −3 dB for Butterworth, at the passband ripple level for Chebyshev I and Elliptic, and at the stopband attenuation level for Chebyshev II. **Notch** is in the IIR group and has its own frequency and Q controls.

The lower branch sends the same measurement to **Savitzky–Golay**, **Kalman Filter**, and **Kalman Smoother**. Compare the connected waveform plots. Savitzky–Golay uses an odd window with a configurable polynomial degree. Derivative order 0 smooths the signal and higher orders differentiate with respect to time in seconds.

Both Kalman blocks under **Signal → State Estimation** estimate one scalar random-walk state per channel. Configure process variance per sample, measurement variance, and the initial posterior variance. The filter uses the measurements through the current sample. The RTS smoother also uses later measurements.

## Stereo Workflow

Open the [stereo workflow](stereo/stereo.workflow.json) with **File → Open…** and select **Run workflow**. The workflow loads the accompanying recording relative to the workflow file.

Open [Stereo spectral mask](stereo/stereo-spectral-mask.workflow.json) and select **Run workflow**. **STFT** passes complex time–frequency frames through **Spectral Mask**, set to attenuate 900–1100 Hz by 60 dB. **Inverse STFT** reconstructs the stereo waveform. Open **Before / after → Output** to compare the recording, or **Audio Output → Output** to play it. Set **Band gain** to 0 dB for a reconstruction with the original spectrum.

Open the [stereo FIR workflow](stereo/stereo-fir.workflow.json) to try a band-stop filter around the recording's 1 kHz interference. Pick a preset under **Signal → Filters → FIR**. In **Parameters**, choose the filter type, cutoff or band edges, number of taps and window. In **Output**, view the impulse response and frequency response in dB. The filtered stereo signal also goes to **Before / after** and **Audio Output**.

Open [Channel filtering and mix](stereo/channel-mix.workflow.json) to blend the original and filtered branches. The 255-tap left FIR introduces a delay of `(255 − 1) / 2 = 127` samples, about 7.94 ms at 16 kHz. Set **Delay** under **Signal → Sampling** to 127 samples on the original left channel before joining it with the original right channel and connecting to **Mix A**. The right branch uses an IIR filter with frequency-dependent delay. **Mix B** receives the filtered pair, with the left level reduced by 6 dB.

Run the workflow and open **Waveform Overlay → Output** to see the original left channel, the output of **Delay**, and the FIR output on the same time axis. The legend names each connected block and output. Connect two or three signals with matching sample rates, frame counts and channel counts to compare the same time window on each channel.

Open **Cross-correlation → Output** to compare the measured lag with the FIR reference of **127 samples**. A positive lag means B is later than A. The **Lag** port passes the estimate to **Align Signals**, which delays the earlier input while preserving frame count. With the Lag port disconnected, set the lag in Parameters. Open **Difference → Output** to see `aligned original − FIR output`. The residual includes frequency components attenuated by the FIR, such as the 1 kHz interference.

Open **Signal Metrics → Output** for RMS and peak absolute amplitude of the original left channel (A), the FIR output before Gain (B), and the aligned difference (C). The block is under **Signal → Analysis**. It measures each connected signal over all its samples and shows separate rows for stereo channels.

Open **Compare Spectra → Output** to compare the peak near 1 kHz on the original left channel. The top chart overlays **Welch PSD** and **Periodogram** in dB/Hz. **FFT amplitude** appears directly below in the source's sample units. Zooming or resetting the frequency axis in either chart updates both charts. Periodogram and FFT amplitude use a Hann window over the first 65,536 samples or the entire input if shorter. For a single method, use **Spectrum** and change it under **Parameters → Method**.

**Delay** shifts mono or stereo signals by whole samples. It pads the start with zeros and keeps the original sample rate and frame count. Find **Gain** and **Mix** under **Signal → Math**, and **Split Channels** and **Join Channels** under **Signal → Channels**. **Mix** uses the percentage of input B. Its signals must have matching sample rates, lengths and channel counts. **Join Channels** expects two mono signals with matching sample rates and lengths.

Choose your own stereo recording in **Audio Input → Parameters**. Open **IIR notch → Spectrum**, click the interference peak, then choose **Apply frequency**. The **Spectrum** block shows an independent view of the input spectrum, and **Before / after** compares both channels.

Open **Output** for **Audio Input** or **Audio Output** to see the stereo waveform and press **Play**. Use **Export…** on the **Audio Output** block to save the filtered result as a WAV file.

## Signal Analysis Workflow

Open [Signal analysis](signal-analysis.workflow.json) and select **Run workflow**. The generated noisy pulse passes through **Channel Map**, **Trim & Pad**, **Detrend** and **Normalize**. Use **Envelope → Peak Detector** to see the marked peaks and measurements. **Segment & Frame** publishes a tensor ordered as frames, samples, channels. It takes complete frames with the selected overlap.

**Signal Metrics** offers **Detailed** for mean (DC) and the count of samples whose absolute amplitude reaches the clipping threshold. Connect a clean, time-aligned signal to **Ref** to compute SNR per channel.

**Audio Input** opens mono or stereo WAV. **Parameters → Record WAV…** captures a fixed-duration microphone recording to a selected WAV file and uses that file as the input. The system audio device must support the selected sample rate and channel count.

## Spectral Analysis Workflow

Open [Spectral analysis](spectral-analysis.workflow.json) to trace a tone through a centered **FFT**, a **Spectral Mask** and **Inverse FFT**. The mask accepts either FFT coefficients or STFT frames and preserves their transform metadata. **Real Transform** and **Inverse Real Transform** round-trip DCT, DST or Hankel coefficients. Hankel uses logarithmically spaced samples.

**Cross Spectrum** displays magnitude and relative phase. **Coherence** displays magnitude-squared coherence. Use **Zoom FFT / CZT** to calculate a fine grid in a selected band and **Wavelet Analysis** for a time/scale view with Ricker wavelets. For **Lomb–Scargle**, enter paired times in seconds and amplitudes in Parameters.

## Linear Systems and Filter Workflow

Open [Linear systems](linear-systems.workflow.json) to examine and discretize an oscillator. **LTI System** accepts state-space matrices, transfer-function coefficients, ZPK or SOS. Separate matrix rows and root entries with `|`. Within a row, separate numbers with spaces or commas. Enter complex roots as real and imaginary pairs. Transfer-function, ZPK and SOS previews use the first input/output pair.

**System Response** publishes impulse and step signals for the chosen input/output pair. Its Output can show time responses, Bode magnitude and phase, group delay, or poles and zeros. **Simulate System** maps the input waveform into the model, with sample rate matching the discrete system. It also publishes the state trajectory and final state. A preceding simulation's final state can feed the **Initial state** port. **Pole Placement** publishes the closed-loop model and feedback gain.

In the same example, **Filter Design** passes FIR coefficients to **Apply Filter**. Use window, least-squares or equiripple FIR, SOS design, or a text coefficient file. **Convolution** supports full, same and valid output with direct, FFT or overlap-add processing. The smoothing and IIR branches show Whittaker–Henderson, Bessel, Peak and Comb.

Use **File → New Workflow** to start with a blank graph. Drag a connection from an output port toward a highlighted input to snap it into place. You can also click the output and then the input. Press **Esc** to cancel. Round and diamond ports carry signals. Square ports carry values such as frequency or lag. Use **Arrange →** or **Arrange ↓** to place blocks and route their connections with ELK.

Each outgoing connection has its own point on the edge of the source block. ELK orders these points to reduce crossings during automatic layout. You can drag another connection from any of these points to send the same signal to another input.

After you move a block by hand, Workbench orders connected input and output ports by the positions at the other ends of their wires and recomputes the routes. Blocks stay where you placed them. The **Before / after** input labels follow their ports.

Click a wire to show handles at its bends. Drag a handle to adjust the route while keeping the blocks and port connections in place. A straight wire has a handle in the middle. Manual routes are saved with the workflow. Use **Esc** to cancel a drag or **Arrange →** / **Arrange ↓** to return to automatic routing.

Select a wire and press **Delete** to disconnect it. For a shared line, click the branch closest to the input you want to disconnect.
Click a block and press **Delete** to remove it with its attached wires.

Use **Port labels** in the workflow toolbar to show or hide names next to ports. Compatible target names still appear during a connection drag.

On the canvas, use **Cmd+Z** to undo and **Cmd+Shift+Z** to redo. On Windows and Linux use **Ctrl**. These actions are also available in the **Workflow** menu.

## Data, Image and Machine Learning Workflows

Open [Tabular regression](tabular-regression.workflow.json) and select **Run Workflow**. The **Train** block runs 32 epochs. **Evaluate → Output** reports test error and overlays actual and predicted values in test-sample order. **Prediction View** shows the two input columns and predicted target for each row in the first test batch. **Save Model** exports the trained model to `.synmodel` or ONNX.

To continue in the same **Train** block, first set **Epochs** to 4 and run the workflow. The **Parameters** tab shows the completed epochs in this session. Set **Target epoch** to 32, apply the parameters and run the workflow again. The loss chart covers all 32 epochs and marks the continuation after epoch 4. The active workflow tab holds the latest training state in memory. **Reset training state…** discards that state and enables the source settings again.

To continue in another session, choose **Save resumable model…** in **Train → Output**. Add **Neural Networks → Models → Model**, open the saved `.synmodel` there and connect **Model** to **Train** in place of **Model Builder**. Keep the same training and validation batches. A plain model saved from the trained model output does not contain run history or cursors; use it to start a new run instead.

Connect **Inference → Used inputs** to **Prediction View → Input values** in **Regression** mode to compare each prediction with the first tensor input actually passed to the model, including any sample limit.

In **Inference → Parameters**, use **Max samples** to take the first few samples of the input batch. Zero uses the whole batch. A smaller batch requires a model with a variable leading batch dimension. **Inference → Output** reports the types and shapes produced by the model.

In **Train → Parameters**, **Run mode** can follow the connected source, start a new run, or require a saved run to resume. A model from **Model Builder** or a supported `.synmodel` without a training program lets you choose the loss, optimizer and learning rate for a new run. A model with a saved training program uses fresh optimizer state when starting a new run; the optimizer settings are read-only and **Epochs** sets its length. A resumable `.synmodel` shows its completed epochs and saved hyperparameters. **Target epoch** is the total number of epochs; use **0** to continue through the saved target. The **Model** block also opens compatible ONNX files.

**Compiler settings** in **Train** and **Inference** offers compiler, device and autotuning selection through the same runtime optimizer used by Studio. **Default** uses Workbench's runtime or an effective profile already saved with the checkpoint. **Auto** compiler or device selection benchmarks compatible defaults. **Autotune On** searches additional supported profiles within the tuning policy's budget. Candidate measurements use private state and sample batches. **Output** shows the effective backend and profile.

Open [Image workflow](image-workflow.workflow.json). The **Subworkflow** block calls [Prepare image](data/prepare-image.workflow.json), which crops, resizes and applies an affine warp. The named **Prepared image** output feeds **Image Overlay** and PNG export. **Model tensor** feeds the CNN and tensor inspection. The CNN starts with seeded, untrained weights. **Prediction View** displays its class probabilities. A second **Prediction View** runs non-maximum suppression on the supplied example detection scores and boxes.

Open [CSV and mel features](csv-mel-features.workflow.json) for timestamp-based sample-rate detection, waveform and CSV export, then **STFT → Mel Features → Tensor Inspect / Transform**. Use **Feature Extraction / Scaling** on a tensor to select columns and calculate `(value - offset) × scale`.

For reusable graphs, place **Workflow Input** and **Workflow Output** markers, give them distinct names and save the graph. Use **Subworkflow** to open that file and assign the names of up to three input and output ports. Paths referenced inside the child resolve from the child's directory. The call checks the actual value at each connected input during execution.

**Dataset Input** accepts numeric CSV features, image folders with class names as subfolder names, and text files with one example per line. Text can use a tab between the class label and the text. Text token IDs start at one, leaving zero for padding. **Dataset Batch** can pad sequences to a shared length. Set the same explicit padded length on training, validation and test partitions when they feed one model. Enable one-hot targets and use **Cross entropy** with logits for classification.

## Gusty forecast

Open [Gusty](gusty/Gusty.workflow.json). The **Model** block loads the included native `forecast.synmodel` with three editable input branches, a forecast head and a batch size of four. Keep the workflow, model and synthetic batches together when moving them. Double-click **Model** to inspect or edit the branches and forecast head; no conversion is needed for the included model.

Workbench opens current V23 `.synmodel` files. To use weights from an older V5–V22 `gusty.synmodel`, run the standalone converter with `--legacy` from the Workbench distribution directory. It verifies the old computation, preserves its weights and buffers, and writes a new V23 file with an editable source. Then select that file in **Model → Parameters**. The optional final argument sets the fixed batch size; prepare input data with that same batch size. Forecasts whose batch normalization needs at least two examples reject a batch of one. To resize a V23 model such as the included forecast, omit `--legacy`.

```sh
java -cp 'lib/*' examples/gusty/ConvertGusty.java --legacy /path/to/gusty.synmodel /path/to/converted.synmodel 4
```

**Batch File** reads 16 synthetic examples. Each holds station history, weather-model history, a weather-model outlook and one observed target in that order. **Dataset Batch** uses groups of four and **Dataset Split** reserves four examples each for validation and test. Select **Run Workflow** to train the loaded model for six epochs with quantile loss. The **Train → Output** chart shows training and validation loss. **Inference** receives the three held-out inputs, and **Prediction View** shows the P10, P50 and P90 predictions.

Use **Tensor Dataset** to build a labelled dataset from connected tensors. Each tensor must have the same leading sample count. Connect inputs in model signature order. A **Batch File** can carry additional input tensors, followed by one target. **Dataset Batch** passes all inputs to **Train** and **Evaluate** and exposes the first three as separate tensor ports.
