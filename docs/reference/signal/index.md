<!-- docusaurus
title: Signal processing
-->

# Signal processing

Use `io.github.pho001.synaptik.signal` (`synaptik-signal`) to analyze, filter and resample supplied samples. The calls build symbolic tensor expressions. Use [Execution](../../guides/execution.md) to bind samples and run the graph on an installed backend.

FFT, Hilbert and envelope transforms, FIR and IIR filtering, and resampling return samples in the signal's dtype. Inverse STFT takes its dtype from the spectrum. Explicit FIR taps, IIR coefficients and windows passed to `Signal.stft` or `Signal.istft` must match the signal or spectrum they act on. Fourier resampling accepts a floating spectral window of a different dtype. For spline evaluation the coefficient tensor determines the result dtype, even with higher-precision coordinates. Cross-spectral density uses the wider of its two signal dtypes.

## Fourier transforms

[`Fourier`](../../../signal/src/main/java/io/github/pho001/synaptik/signal/Fourier.java) transforms real and complex signals. Use a floating dtype of at least 16 bits. The **last** axis packs one real component or a real/imaginary pair. Select transform axes from the preceding axes. The output retains the input dtype.

| Mode | Trailing input width | Output for transform length `n` |
| --- | --- | --- |
| `FORWARD` | 1 or 2 | `n` complex bins, width 2 |
| `INVERSE` | 1 or 2 | `n` complex samples, width 2; divides by `n` |
| `RFFT` | 1 | `floor(n/2)+1` complex bins, width 2 |
| `IRFFT` | 2 | `n` real samples, width 1; divides by `n` |

A fixed axis may be negative (for example `-2` selects the signal axis of `[batch, time, components]`). Choose the extent of that axis by default, or pass a positive length to crop or pad. `IRFFT` instead defaults to the even length `2*(bins-1)`, requiring at least two bins. Pass a length explicitly to reconstruct an odd-length signal. Overloads also accept integer scalar tensors for axis and length. Use [polymorphic execution](../../guides/execution.md#shape-polymorphism-is-specialization) when their contents determine the shape at runtime.

For a statically known transform length, the packaged XLA CPU target uses StableHLO FFT, IFFT, RFFT or IRFFT with double working precision. Other current [lowering targets](../../backends/stablehlo.md) and value-dependent lengths use the portable real-valued transform.

`Fourier.transformNd` takes distinct axes. By default it transforms all axes before the trailing component axis. The other axes remain batch axes. An optional length per selected axis crops or zero-pads the input. For `RFFT` and `IRFFT`, the **last selected axis** is the one shortened to nonnegative bins or restored to real samples. Use matching axes, lengths and normalizations in both directions.

| `Fourier.Normalization` | Forward scaling | Inverse scaling |
| --- | --- | --- |
| `BACKWARD` (default) | 1 | `1/N` |
| `FORWARD` | `1/N` | 1 |
| `ORTHO` | `1/sqrt(N)` | `1/sqrt(N)` |

`N` is the product of the transformed lengths. This includes the original real length, even when the spectrum contains fewer bins.

`fftfreq(n, spacing)` and `rfftfreq(n, spacing)` return FLOAT64 bin coordinates in cycles per spacing unit. Pass a third argument, such as `DataType.FLOAT32`, to request a standalone grid in FLOAT32 or FLOAT64. Both grids compute coordinates in FLOAT64 before rounding each bin to the requested type. The time and frequency axes returned by `Spectral` and `ShortTimeFFT` use FLOAT64 independently of the sample type.

Use seconds per sample for Hz. For even lengths the full grid places Nyquist at a negative coordinate and the one-sided grid at a positive coordinate. Use `fftshift` on the full grid and spectrum to center zero frequency, then `ifftshift` before inversion. These helpers shift all tensor axes by default. Pass axes explicitly on packed spectra to keep the real/imaginary component order.

```java
var plane = Tensor.input(DataType.FLOAT32, Shape.of(25, 33, 1));
var packed = Fourier.transformNd(plane, Fourier.Mode.RFFT, Fourier.Normalization.ORTHO, 0, 1);
var restored = Fourier.transformNd(packed, new int[]{0, 1}, new long[]{25, 33},
        Fourier.Mode.IRFFT, Fourier.Normalization.ORTHO);
```

### Fast FFT lengths

`Fourier.nextFastLen(target)` chooses the smallest length at least as large as the target. `Fourier.prevFastLen(target)` chooses the largest length no greater than the target. The one-argument forms take positive `long` values and select powers of two for Synaptik's radix-2 path. The overload taking `real` selects smooth lengths with factors 2, 3 and 5 for real data, plus 7 and 11 for complex data. For a target of 333, the next lengths are 360 for real data and 336 for complex data. Which length is fastest depends on the runtime. [SciPy next_fast_len](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.next_fast_len.html), [SciPy prev_fast_len](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.prev_fast_len.html)

```java
var samples = Tensor.input(DataType.FLOAT32, Shape.of(333, 1));
var padded = Fourier.transform(samples, 0, Fourier.nextFastLen(333), Fourier.Mode.RFFT); // 512 points
var cropped = Fourier.transform(samples, 0, Fourier.prevFastLen(333), Fourier.Mode.RFFT); // 256 points
```

Pass the chosen full length to the transform and the matching frequency-grid helper. Padding keeps every measured sample and samples its spectrum on a finer frequency grid. Cropping discards samples from the end. `nextFastLen` rejects targets above the largest positive power of two representable as a `long`.

### Hermitian Fourier transforms

`Fourier.hfft` maps the stored half of a Hermitian-symmetric signal to a full real spectrum. The negative indices are implied by `x[-j] = conj(x[j])` with indices taken modulo the transform length. For length `n`, use `floor(n/2)+1` samples with two packed components. The result has `n` points with one real component. `Fourier.ihfft` makes the inverse conversion. The short calls use the last signal axis (`-2`) and backward normalization. With `m` packed samples, `hfft` defaults to length `2*(m-1)`. Pass an explicit length for odd transforms. [SciPy HFFT](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.hfft.html)

`hfftn` and `ihfftn` take distinct axes and optionally one full transform length per axis. The **last selected axis** uses the half-grid, with all selected axes participating in the symmetry `x[-i,-j] = conj(x[i,j])` in 2D. Unselected axes remain batched. Use matching axes, lengths and normalizations in both directions. [SciPy HFFTN](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.hfftn.html)

```java
var spectrum = Tensor.input(DataType.FLOAT32, Shape.of(25, 33, 1));
var half = Fourier.ihfftn(spectrum, 0, 1); // [25, 17, 2]
var restored = Fourier.hfftn(half, new int[]{0, 1}, new long[]{25, 33},
        Fourier.Normalization.BACKWARD);
```

### FFT runtime controls

Share FFT expressions across backends by opening a runtime for each execution. The signal notebook runs the same RFFT on the fixed XLA CPU default and on IREE CPU with one and two task workers. It passes `workers` in each IREE configuration and uses a [closeable provider registration](../../backends/index.md#temporary-provider-registration) to open the one-worker runtime under a temporary ID. See [runtime configuration](../../backends/index.md#default-and-explicit-runtime-configuration).

## Discrete cosine and sine transforms

[`TrigonometricTransforms`](../../../signal/src/main/java/io/github/pho001/synaptik/signal/TrigonometricTransforms.java) provides `dct`, `idct`, `dst`, `idst` and their `n` variants for types I–IV. Inputs and outputs are real floating tensors of the same shape. Use positive static lengths on selected axes. DCT-I needs at least two samples.

The short single-axis calls use type II and `BACKWARD` normalization on the last axis. The multidimensional calls accept distinct axes and use all axes when omitted. `ORTHO` uses orthonormal bases, including endpoint weighting. For `BACKWARD` and `FORWARD`, the normalization length on each axis is `2*(N-1)` for DCT-I, `2*(N+1)` for DST-I, and `2*N` for types II–IV.

```java
var plane = Tensor.input(DataType.FLOAT32, Shape.of(25, 33));
var coefficients = TrigonometricTransforms.dctn(plane,
        TrigonometricTransforms.Type.II, Fourier.Normalization.ORTHO, 0, 1);
var restored = TrigonometricTransforms.idctn(coefficients,
        TrigonometricTransforms.Type.II, Fourier.Normalization.ORTHO, 0, 1);
```

Use the same type, normalization and axes in the forward and inverse calls. The numerical work runs through Synaptik FFT and tensor operations. [SciPy DCT](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.dct.html), [SciPy DST](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.dst.html)

## Fast Hankel transform

[`Hankel`](../../../signal/src/main/java/io/github/pho001/synaptik/signal/Hankel.java) provides `fht` and `ifht` via FFTLog. The transform acts on the last axis, which must have a positive static length, and preserves the real floating dtype and leading batch axes. Sample the signal at positive, increasing radii with constant natural-log spacing `dln = log(r[j+1] / r[j])`. The output grid is `k[j] = exp(offset) / r[n-1-j]`. The forward integral uses the Bessel kernel `J_order(k*r)` with measure `k dr`, and the inverse uses `r dk`. [FFTLog](https://jila.colorado.edu/~ajsh/FFTLog/), [SciPy FHT](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.fht.html), [SciPy IFHT](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.ifht.html)

```java
var samples = Tensor.input(DataType.FLOAT64, Shape.of(256));
double dln = 0.075, order = 0.0, bias = 0.0;
var offset = Hankel.lowRingingOffset(dln, order, 0.0, bias);
var radialSpectrum = Hankel.fht(samples, dln, order, offset, bias);
var restored = Hankel.ifht(radialSpectrum, dln, order, offset, bias);
```

Use the same spacing, Bessel order, offset and power-law bias in both directions. The three-argument calls use zero offset and zero bias. `lowRingingOffset` chooses an offset close to the supplied starting value and makes the even-length Nyquist multiplier real with maximal magnitude. This improves the conditioning of the inverse. FFTLog treats the possibly biased samples as periodic in log space, so choose the sampling interval and bias to limit ringing at its ends. Order and bias combinations with a single pole in the DC coefficient are rejected. [SciPy low-ringing offset](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.fhtoffset.html)

Use XLA for `FLOAT64` transforms on macOS, where the bundled IREE CPU compiler fails to link double-precision sine and cosine.

## Hilbert transform and amplitude envelope

`Signal.hilbert(input)` returns the analytic signal of a ranked real floating tensor with at least 16 bits per sample. The result retains the input dtype and appends a size-two component axis. Component zero is the real signal and component one is its Hilbert transform. The default transform axis is the last input axis. Choose another axis with `hilbert(input, axis)`. The transform length comes from that axis's static size, or from the positive `length` in `hilbert(input, axis, length)`, which crops or pads with zeros. Other axes remain independent batches. [SciPy hilbert](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.hilbert.html)

```java
var samples = Tensor.input(DataType.FLOAT32, Shape.of(1024));
var analytic = Signal.hilbert(samples);
var quadrature = analytic.select(-1, 1);
var envelope = analytic.l2Norm(-1);
```

The native FFT keeps DC and the even-length Nyquist bin at unit gain, doubles the positive-frequency bins and drops negative frequencies. The amplitude envelope is the magnitude of the analytic signal. FFT processing treats the record as periodic, so discontinuities at its ends can affect the envelope near the edges. [Analytic signal and envelope in SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.hilbert.html)

`Signal.envelope` can isolate a signed FFT-bin interval, return the excluded component as a residual, and produce a squared envelope or a chosen number of output samples. Packed complex input keeps its complex residual. [SciPy envelope](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.envelope.html)

## Peak detection

[`Peaks.findPeaks(input)`](../../../signal/src/main/java/io/github/pho001/synaptik/signal/Peaks.java) finds interior local maxima of a rank-one real floating tensor with a static length and at least 16 bits per sample. It returns one tensor per property in ascending sample order. An even-length plateau uses its left-middle index. Nonfinite samples separate finite runs, whose endpoints are excluded. [SciPy find_peaks](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.find_peaks.html)

`Peaks.Options(minDistance, minProminence, minWidth, relativeHeight)` sets inclusive minimum thresholds. Distance and width are in samples. Distance is applied first, with taller peaks winning and ties favoring larger sample indices. Prominence is calculated against the higher of the two surrounding bases. Width uses linear interpolation at `height - relativeHeight * prominence`, with default relative height `0.5`. The two bases and two fractional crossing indices are available in the result. `Peaks.Criteria` adds inclusive intervals for height, drop to each neighbor, plateau size, prominence and width. Height and plateau conditions run before distance. Set a prominence window to restrict the search for bases. Use `Peaks.prominences` and `Peaks.widths` to measure a vector of known peak indices without running detection. [SciPy prominence](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.peak_prominences.html), [SciPy width](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.peak_widths.html)

The number of peaks depends on the samples, so use [polymorphic execution](../../guides/execution.md#shape-polymorphism-is-specialization).

```java
var input = Tensor.input(DataType.FLOAT64, Shape.of(1024));
var peaks = Peaks.findPeaks(input, new Peaks.Options(300, 0.8, 120));
try (var function = Execution.on(runtime).function(peaks.indices(), peaks.prominences(), peaks.widths())
        .inputs(input).compilePolymorphic()) {
    var results = function.run(List.of(HostValue.doubles(Shape.of(1024), samples)));
}
```

## Short-time Fourier transform

[`Signal.stft(input, step, window, frameLength, oneSided)`](../../../signal/src/main/java/io/github/pho001/synaptik/signal/Signal.java) takes `[batch, time, components]` and returns `[batch, frames, frequencies, 2]`. `step` is a positive sample hop (Java `long` or integer scalar tensor). Only complete frames are emitted: if `time < frameLength`, `frames` is zero. Otherwise the count is `1 + floor((time-frameLength)/step)`.

- `window == null` means a rectangular window. Otherwise use a rank-one tensor of the signal dtype and the chosen frame length.
- `frameLength == null` uses the window length if present, or the input duration otherwise. An explicit length is a positive integer scalar tensor.
- `oneSided` requires real input and returns `floor(frameLength/2)+1` bins; full spectra accept real or packed complex input.

```java
var x = Tensor.input(DataType.FLOAT32, Shape.of(1, 6, 1));
var w = Signal.window(Window.HANN, 4, true, DataType.FLOAT32);
var y = Signal.stft(x, 2, w, null, true);
```

Import `Window` from `io.github.pho001.synaptik.tensor.ops.SignalGeneratorOps`. Binding samples `[1, 2, 3, 4, 5, 6]` yields shape `[1, 2, 3, 2]`. The DC bins are `6 + 0i` and `10 + 0i`, from the two windowed frames.

`Signal.istft(spectrum, hop, window, frameLength, oneSided)` inverts the packed complex coefficients returned by `stft`. It uses the original window and hop, then combines overlapping frames with squared-window normalization. It returns `[batch,time,1]` for one-sided input and `[batch,time,2]` for a full spectrum. With a static positive frame count, the time length is `(frames - 1) * hop + frameLength`. Zero frames produce an empty time axis.

```java
var reconstructed = Signal.istft(y, 2, w, 4, true);
```

Positions with zero overlap weight become zero. With a taper such as Hann, pad the signal before `stft` so its endpoints are covered, then slice off the padding after reconstruction. The inverse takes coefficients with phase. A magnitude-only spectrogram has discarded that information.

`ShortTimeFFT` reuses a window, hop, FFT length and sample rate across forward and inverse transforms. Its centered frames support boundary extension, a frame range, sample offsets and optional detrending. Choose natural or centered full bins, one-sided output, and raw, magnitude or PSD scaling. Use `inverse(frames, fromSample, toSample)` to reconstruct a sample interval. [SciPy ShortTimeFFT](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.ShortTimeFFT.html)

## Windows and mel filters

- **Choose weights for analysis or filter design:** [`WindowFunction`](../../../signal/src/main/java/io/github/pho001/synaptik/signal/WindowFunction.java) offers rectangular, Hann, conventional Hamming, Blackman, Flat Top and Kaiser windows. Call `window.samples(length, true)` for periodic FLOAT64 weights and `window.samples(length, false)` for symmetric weights. FIR design uses symmetric weights. The Workbench spectrum and spectrogram use periodic weights.
- **Window the samples:** `Signal.window(kind, length, periodic, outputType)` builds a `HANN`, `HAMMING` or `BLACKMAN` window with literal or scalar-tensor length. `periodic=true` uses `length` in the denominator; symmetric uses `length-1`. The periodic Hann at length four is `[0, 0.5, 1, 0.5]`; its symmetric counterpart is `[0, 0.75, 0.75, 0]`. A symmetric floating singleton gives `NaN`.
- **Weight the frequency bins:** `Signal.melWeightMatrix(bands, dftLength, sampleRate, lowerHertz, upperHertz, outputType)` builds triangular weights shaped `[floor(dftLength/2)+1, bands]`. The size and sample-rate controls are integer scalars; the frequency limits are scalar controls in hertz. The matrix applies to frequency-bin values, not time samples. Overloads also select narrow integer or encoded `UINT32`/`UINT64` output.

Overloads taking `Dimension` arguments require the supplied descriptor expression to match the scalar extent. Use the ordinary scalar overload if the size is genuinely value-dependent. See [the numerical example source](../../../signal/src/test/java/io/github/pho001/synaptik/signal/SignalFrontendTest.java) and [ONNX compatibility](../../extensions/onnx-compatibility.md) for foreign graph constraints, which are separate from this native API.

## Spectral density

[`Spectral`](../../../signal/src/main/java/io/github/pho001/synaptik/signal/Spectral.java) offers `periodogram`, `welch`, `crossSpectralDensity` and magnitude-squared `coherence`. The estimators accept FLOAT32 or FLOAT64 and preserve leading batch axes. The FFT uses complete segments and can zero-pad each segment to a longer FFT length. `Segments` selects the segment length, hop, window and detrending before windowing. `Detrend.NONE` keeps the samples. `Detrend.CONSTANT` subtracts each segment mean. `Detrend.LINEAR` subtracts a least-squares line from each segment, independently for each complex component. [SciPy detrend](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.detrend.html)

```java
var segments = new Spectral.Segments(256, 128, 512, WindowFunction.HANN, Spectral.Detrend.LINEAR);
var density = Spectral.welch(samples, 48_000, segments);
var spectrum = Spectral.welch(samples, 48_000, segments,
        Spectral.Sides.TWO_SIDED, Spectral.Average.MEDIAN, Spectral.Scaling.SPECTRUM);
var csd = Spectral.crossSpectralDensityComplex(packedX, packedY, 48_000, segments, Spectral.Average.MEDIAN);
var centeredHz = Fourier.fftshift(csd.frequencyHz());
var centeredCsd = Fourier.fftshift(csd.values(), -2);
```

The real-input methods act on the last axis. Welch and CSD default to a one-sided mean, and their overloads take `Sides.ONE_SIDED` or `Sides.TWO_SIDED` and `Average.MEAN` or `Average.MEDIAN`. The `welchComplex` and `crossSpectralDensityComplex` methods always return both sides and use input shape `[batch..., time, components]`. The last axis holds real/imaginary pairs, or one component for a real operand. The axis-taking overloads take an optional detrending function `(frames, timeAxis) -> frames` with the same shape and dtype as its input. CSD zero-pads the shorter input and supports broadcasting on batch dimensions of equal-rank inputs.

The optional `Scaling.DENSITY` or `Scaling.SPECTRUM` argument applies to Welch and CSD for either input layout. `DENSITY` is the default and divides by `sampleRateHz * sum(window²)` to give density per Hz. `SPECTRUM` divides by `sum(window)²` to give a power or cross-power spectrum in squared sample units for channels with the same units. The ratio of spectrum to density equals the window's equivalent noise bandwidth in Hz. A window with zero sum has undefined spectrum scaling. [SciPy Welch](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html) · [SciPy CSD](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.csd.html)

Two-sided bins use FFT order with negative frequencies after the positive frequencies and even-length Nyquist on the negative side. One-sided estimates of real data combine positive and negative bin contributions, retaining DC and even-length Nyquist once. CSD returns `conj(X) * Y` as real/imaginary pairs at each frequency. Median averaging applies the finite-segment bias correction and aggregates the two components of CSD separately. Coherence is dimensionless and bins with zero power return `NaN`.

`periodogramComplex` handles packed input. Both periodogram variants allow an explicit time axis, FFT size, window and scaling. `spectrogram` returns the complete frames before averaging, with power, magnitude, packed complex coefficients, wrapped angle or unwrapped phase. `WindowFunction.fixed(tensor)` uses caller-supplied weights. [SciPy spectrogram](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.spectrogram.html)

## Digital filters and resampling

- [`Filters`](../../../signal/src/main/java/io/github/pho001/synaptik/signal/Filters.java) designs four windowed FIR variants and provides causal filtering, magnitude response and frequency-domain Wiener denoising with a white-noise reference. FIR design normalizes the windowed kernel at DC for low-pass and band-stop filters, at Nyquist for high-pass filters, and at the band center for band-pass filters. A two-tap symmetric Hann window has two zero weights and is rejected. With caller-supplied weights, a zero or nonfinite reference gain produces NaN for every tap.
- [`Iir`](../../../signal/src/main/java/io/github/pho001/synaptik/signal/Iir.java) designs digital Butterworth low-pass, high-pass, band-pass and band-stop sections. A band design of prototype order `N` returns `N` biquads, with overall order `2*N` and −3 dB band edges. `sosFilter` starts at rest or takes `[sections,2]` initial delays and returns final delays, so the next block can continue from the same state. `sosFilterZeroPhase` applies forward and backward passes. `directFilter` and the SOS overloads accept a time axis, and `directFilterZeroPhase` supports boundary extension. `directFilterGustafsson` computes initial states from the signal, with an optional truncated impulse response.
- [`Resampling`](../../../signal/src/main/java/io/github/pho001/synaptik/signal/Resampling.java) resamples the last axis by a rational factor using a centered FIR and zero extension. `polyphase` uses Kaiser(5) by default and returns `ceil(inputLength * up / down)` samples. `upFirDown` takes explicit taps and includes the convolution tail. Both accept a time axis and a `SignalBoundary` mode. `decimate` supports FIR, IIR and user-supplied SOS filters. `fourierComplex` takes samples or frequency-domain input, with optional spectral weights.

```java
var sos = Iir.butterworthLowPass(4, 4_000, 48_000, samples.descriptor().dataType());
var filtered = Iir.sosFilter(samples, sos);
var resampled = Resampling.polyphase(filtered, 1, 3);
```

The four `Iir.butterworth*` methods and `SavitzkyGolay.coefficients` design coefficients in double precision. Their optional final `outputType` selects FLOAT32 or FLOAT64 for the returned tensor, with FLOAT64 as the default. `SavitzkyGolay.filter` supports even and odd windows, a time axis and either polynomial interpolation at the ends or a specified boundary extension.

## Linear time-invariant systems

[`Lti.Continuous` and `Lti.Discrete`](../../../signal/src/main/java/io/github/pho001/synaptik/signal/Lti.java) represent continuous and discrete state-space systems. With `n` states, `m` inputs and `p` outputs, the static shapes are `A[n,n]`, `B[n,m]`, `C[p,n]` and `D[p,m]`. The matrices and input samples share a real FLOAT32 or FLOAT64 dtype. Continuous dynamics use `dx/dt = A x + B u`, discrete dynamics use `x[k+1] = A x[k] + B u[k]`, and both use `y = C x + D u`. [SciPy StateSpace](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.StateSpace.html)

Use `new Lti.Discrete(ad, bd, c, d, dt)` for known discrete matrices. `continuous.discretize(dt)` derives the exact zero-order-hold transition for a positive sample period `dt` in seconds. Continuous simulation uses the same transition and treats each input sample as constant through the following interval. It uses a uniform grid starting at zero. [SciPy zero-order-hold discretization](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.cont2discrete.html), [SciPy simulation conventions](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.lsim.html)

```java
var continuous = new Lti.Continuous(a, b, c, d);
var discrete = continuous.discretize(0.01);
var step = continuous.stepResponse(301, 0.01);
var impulse = discrete.impulseResponse(301);
var simulation = discrete.simulate(input);
var next = discrete.simulate(nextInput, simulation.finalState());
```

`simulate` takes `[samples, inputs]` or a vector for a single input. It starts at rest by default and accepts a supplied initial state. The response includes time, output `[samples, outputs]`, and the states before each update `[samples, states]`. Its final state is the state after the last input interval and can initialize the next block.

Impulse and step responses excite input zero by default. An overload selects another input channel while retaining all output channels. A discrete unit-sample impulse includes `D` at sample zero. A continuous impulse returns the sampled regular response and the separate `feedthrough()` vector of Dirac impulse weights.

### Discretization methods

Pass a method to `continuous.discretize(dt, method)` to select the conversion. The single-argument form uses `ZOH`. All variants preserve the sample period and matrix dtype. [SciPy cont2discrete](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.cont2discrete.html)

| `Lti.Discretization` | SciPy method | Input and state treatment |
| --- | --- | --- |
| `ZOH` | `zoh` | Exact state transition with a constant input over each interval |
| `TUSTIN` | `bilinear` | Bilinear transformation with weight ½ |
| `EULER` | `euler` | Explicit Euler using the current state and input |
| `BACKWARD_EULER` | `backward_diff` | Implicit Euler using the next state and input |
| `FOH` | `foh` | Exact state transition with linear interpolation between adjacent input samples |
| `IMPULSE` | `impulse` | Matches samples of the continuous impulse response, scaled by the sample period |
| `GBT` | `gbt` | Generalized bilinear transformation with an explicit weight in `[0, 1]` |

```java
var tustin = continuous.discretize(0.08, Lti.Discretization.TUSTIN);
var foh = continuous.discretize(0.08, Lti.Discretization.FOH);
var impulseInvariant = continuous.discretize(0.08, Lti.Discretization.IMPULSE);
var gbt = continuous.discretize(0.08, Lti.Discretization.GBT, 0.75);
var response = foh.simulate(input);
```

The three-argument overload uses `alpha` for `GBT`. Other methods use their usual conversion regardless of that argument. Weights 0, ½ and 1 give forward Euler, Tustin and backward Euler. Positive weights solve systems involving `I − α dt A`. A singular solve produces NaN coefficients on evaluation.

Impulse invariance requires a strictly proper system. It checks every continuous `D` entry against the same absolute tolerance of `1e-8` as SciPy. An evaluated model outside this tolerance has NaN coefficients. For a valid model, its discrete unit-sample response is `dt` times the continuous regular impulse response sampled at `k dt`, including sample zero. [SciPy conversion implementation](https://github.com/scipy/scipy/blob/main/scipy/signal/_lti_conversion.py)

FOH uses the same causal realization as SciPy. Its stored state is shifted by the current input and its direct term includes the corresponding correction. For a simulation from continuous rest, start the sampled input at zero to use the default zero discrete state.

### Transfer functions and frequency response

[`TransferFunction.Continuous` and `TransferFunction.Discrete`](../../../signal/src/main/java/io/github/pho001/synaptik/signal/TransferFunction.java) take numerator and denominator vectors in descending powers of `s` or `z`. For example, `[64] / [1, 6.4, 64]` represents a continuous damped oscillator and `[1] / [1, 0]` represents a one-sample delay in a discrete system. The static vectors share a FLOAT32 or FLOAT64 dtype. Coefficients must be finite and the leading denominator coefficient must be nonzero.

`toStateSpace()` gives a controller canonical realization for a proper transfer function, with at most as many numerator as denominator coefficients. `toTransferFunction(input, output)` selects a zero-based channel pair from a state-space model. The zero-argument form selects channel zero on both sides. The conversion retains the full characteristic polynomial, including factors that may cancel with the numerator. The coefficients can be numerically sensitive for high-order or poorly scaled models. Both directions preserve the sample period of a discrete system. [SciPy transfer-to-state conversion](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.tf2ss.html), [SciPy state-to-transfer conversion](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.ss2tf.html)

`frequencyResponse(frequencyHz)` evaluates the complex gain at `s = j 2π f` or `z = exp(j 2π f dt)`. It returns real and imaginary components, with helpers for absolute gain, decibels relative to unity and phase in degrees. For a Bode plot, use an increasing logarithmic frequency grid and `unwrappedPhaseDegrees()`, which requires a static grid size and phase changes below 180° between adjacent samples. Discrete responses repeat every `1 / dt` Hz. A one-sided discrete Bode plot usually ends at the Nyquist frequency `1 / (2 dt)`.

```java
var transfer = new TransferFunction.Continuous(numerator, denominator);
var oscillator = transfer.toStateSpace();
var sampled = oscillator.discretize(0.01).toTransferFunction();
var analog = transfer.frequencyResponse(frequencyHz);
var digital = sampled.frequencyResponse(frequencyHz);
var gainDb = analog.magnitudeDb();
var phaseDegrees = digital.unwrappedPhaseDegrees();
```

### Zeros, poles and gain

[`Zpk.Continuous` and `Zpk.Discrete`](../../../signal/src/main/java/io/github/pho001/synaptik/signal/Zpk.java) represent a single-channel transfer function as a real gain times the product of its zero factors divided by the product of its pole factors. Each `Zpk.Root` stores real and imaginary parts. For real transfer functions, nonreal zeros and poles occur in conjugate pairs.

`fromTransferFunction(numerator, denominator)` takes evaluated `double[]` coefficients in descending powers. It strips exact leading zeros, retains roots at zero and keeps both lists even if a pole cancels a zero. The gain is the ratio of the first nonzero numerator and denominator coefficients. The zero transfer uses gain zero and an empty zero list. The discrete factory also takes a sample period. `toTransferFunction()` expands the factors into FLOAT64 tensors with a monic denominator and preserves the sample period. [SciPy transfer-to-ZPK conversion](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.tf2zpk.html), [SciPy ZPK-to-transfer conversion](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.zpk2tf.html)

```java
var values = Execution.on(runtime).compute(List.of(sampled.numerator(), sampled.denominator()), Map.of());
var zpk = Zpk.Discrete.fromTransferFunction(
        values.get(0).toDoubleArray(), values.get(1).toDoubleArray(), sampled.samplePeriod());
var reconstructed = zpk.toTransferFunction();
// Workbench cell
plotPoleZero("Zeros and poles of the sampled oscillator", zpk);
```

Factorization runs on evaluated coefficients so it can determine their actual degrees. Repeated or tightly clustered roots are sensitive to coefficient rounding. The solver reports a convergence or range error if it cannot recover representable roots with a consistent coefficient round trip.

### Matched pole–zero discretization

`Zpk.Continuous.discretizeMatched(dt)` maps each finite pole and zero of a proper single-channel model using `z = exp(s dt)`. It places one zero at `z = −1` for each continuous zero at infinity. The gain is normalized to preserve the signed DC response. If the original model has a zero or pole at the origin, the method matches the leading low-frequency coefficient using `z − 1 ≈ s dt`. A non-origin root that maps to `z = 1` makes this normalization undefined and raises an arithmetic error. [Pole–zero matching](https://www.mathworks.com/help/control/ug/continuous-discrete-conversion-methods.html), [Mapping zeros at infinity](https://www.maplesoft.com/support/help/errors/view.aspx?path=DynamicSystems%2FToDiscrete)

```java
var analog = Zpk.Continuous.fromTransferFunction(new double[]{64}, new double[]{1, 6.4, 64});
var matched = analog.discretizeMatched(0.08);
var zoh = analog.toTransferFunction().toStateSpace().discretize(0.08);
var step = matched.toTransferFunction().toStateSpace().stepResponse(41);
```

For the damped oscillator, both methods place the poles at the same locations. Matched pole–zero has two zeros at Nyquist and a nonzero first step sample. ZOH reproduces the continuous response to a held step at the sampling instants.

### Least-squares discretization

`Zpk.Continuous.discretizeLeastSquares(dt)` returns a FLOAT64 `TransferFunction.Discrete` for a proper single-channel model. It fixes the denominator poles at `exp(s dt)` and fits the real numerator coefficients by minimizing the sum of squared differences between the complex continuous and discrete frequency responses. It uses equally weighted samples on a uniform grid from DC through Nyquist, with `max(257, 4(n+1)+1)` frequencies for denominator order `n`. The real and imaginary parts are fitted together using Householder QR. [Fixed-pole least-squares approximation](https://doi.org/10.1016%2FS0377-0427%2803%2900497-7)

```java
var analog = Zpk.Continuous.fromTransferFunction(new double[]{64}, new double[]{1, 6.4, 64});
var fitted = analog.discretizeLeastSquares(0.08);
var response = fitted.frequencyResponse(frequencyHz);
var step = fitted.toStateSpace().stepResponse(41);
```

The fit objective includes DC without a separate DC constraint. Poles on the imaginary axis would create singularities in the fitting band and are rejected. Ill-conditioned fits can produce NaN numerator coefficients when evaluated.

### Second-order sections

`Zpk.Discrete.fromSos(sections, dt)` and `Zpk.Continuous.fromSos(sections)` take evaluated row-major coefficients in rows of six values, `[b0,b1,b2,a0,a1,a2]`. They factor each row independently and combine the gains. The digital form follows `Iir.sosFilter`, with nonzero `a0` and ascending powers of `z⁻¹`. It removes common trailing zero padding from each row, and keeps unmatched roots at the origin and pure delays. Analog rows use descending powers of `s` and can have leading zero coefficients to represent lower orders. [SciPy SOS-to-ZPK convention](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sos2zpk.html)

`toSos()` returns a FLOAT64 tensor of shape `[sections, 6]`. Both continuous and discrete systems also accept `toSos(outputType)`, which rounds the completed coefficients to FLOAT32 or FLOAT64. The conversion keeps conjugate roots together, pairs pole groups with nearby zero groups, and places pole groups closest to the stability boundary last. It places the gain in the first section. Row order and individual row coefficients can change through a round trip while preserving the cascade transfer function. The digital conversion requires a causal system. Analog SOS can represent improper systems and use the continuous polynomial convention. [SciPy ZPK-to-SOS pairing](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.zpk2sos.html)

```java
var original = Iir.butterworthLowPass(13, 96, 1024);
var coefficients = Execution.on(runtime).compute(original, Map.of()).toDoubleArray();
var zpk = Zpk.Discrete.fromSos(coefficients, 1.0 / 1024);
var rebuilt = zpk.toSos();
var filtered = Iir.sosFilter(input, rebuilt);
```

## Convolution and cross-correlation

[`Convolution`](../../../signal/src/main/java/io/github/pho001/synaptik/signal/Convolution.java) provides `convolve`, `correlate` and `correlationLags`. The vector overloads accept real FLOAT32 or FLOAT64 inputs with matching dtypes. Use the overloads with `Method.DIRECT`, `Method.FFT` or `Method.AUTO` for real N-D tensors. `convolveComplex`, `correlateComplex` and `fftConvolveComplex` operate on a trailing real/imaginary component axis. The complex correlation conjugates the second input.

| Mode | Output |
| --- | --- |
| `FULL` | All `N + M - 1` positions with zero extension |
| `SAME` | The centered `N` positions, starting at index `floor((M - 1) / 2)` in `FULL` |
| `VALID` | `abs(N - M) + 1` positions with the shorter vector fully overlapping |

`correlationLags(N, M, mode)` uses the same slice as `correlate`, so each reported lag lines up with its value for both odd and even lengths. Positive lags place the second vector later in the first.

## Additional signal operations

The table gives the Synaptik entry points for the signal operations in the SciPy comparison. Filter design methods take frequencies in hertz for digital systems and radians per second for analog systems. The Lomb–Scargle method takes angular frequencies in radians per time unit. FFT methods with complex data use a trailing real/imaginary component axis. [SciPy signal catalog](https://docs.scipy.org/doc/scipy/reference/signal.html)

| Area | Synaptik API |
| --- | --- |
| Convolution | `Convolution.fftConvolve`, `overlapAddNd` and `overlapAddComplex` along selected axes, `overlapAdd` for vectors, `convolve2d` and `correlate2d` with fill, wrapping or symmetric extension, `separableFir2d`, `chooseMethod` |
| FIR design | `FirDesign.leastSquares`, `frequencySampling` with symmetric and antisymmetric designs, `separableLowPass`, `circularLowPass`, `gammatone`, homomorphic and Hilbert `minimumPhase` and Kaiser estimates. `Equiripple.design` provides symmetric, differentiator and Hilbert FIRs. |
| IIR design | `IirDesign` analog prototypes for Butterworth, Chebyshev I and II, elliptic and Bessel. `analog` and `digital` map the prototype to the requested band. `analogOrder`, `digitalOrder`, `designAnalog` and `design` meet passband and stopband specifications. `notch`, `peak`, `comb` and `gammatone` provide specialized filters. |
| Filter conversions | `IirDesign.lowPass`, `highPass`, `bandPass`, `bandStop`, and the transfer-function overload of `analog`. `frequencyGrid` and `bandStopObjective` support analog design. `PartialFractions` normalizes, clusters roots, and decomposes or reconstructs continuous and discrete rational models. `TransferFunction.Discrete.groupDelay` gives delay in samples. |
| Filtering and rate conversion | `Iir.directFilter`, `initialStateFromHistory`, `directInitialState`, `sosInitialState`, `deconvolve`, `symmetricFirstOrder` and `symmetricSecondOrder`. `SignalProcessing` provides order and median filtering, local Wiener filtering, detrending and the two-axis Hilbert transform. `Resampling.fourier` resizes periodic real data. |
| Smoothing and splines | `SavitzkyGolay.coefficients` and `filter` for local polynomial fits. `Splines.gaussianBasis`, `coefficients`, `coefficients2d`, `evaluate` and `filter2d` for real cardinal splines. Use `whittakerHenderson` with an explicit penalty or `whittakerHendersonAuto` for REML selection. |
| Spectral analysis | `ChirpZ` provides a reusable plan, points on the Z-plane, CZT and Zoom FFT. `IrregularSpectrum` provides weighted Lomb–Scargle and event vector strength. `ShortTimeWindows` checks COLA and NOLA and computes a dual window. |
| Waveforms | `Waveforms.chirp`, `sweepPolynomial`, `gaussianPulse`, `square`, `sawtooth`, `unitImpulse` and `maxLengthSequence` |
| Peaks | `Peaks.relativeMaxima`, `relativeMinima`, `relativeExtrema` and `relativeExtremaMask`. Use polymorphic execution for coordinate arrays whose length depends on the data. `WaveletPeaks.transform` computes wavelet coefficients and `find` traces ridges from evaluated coefficients. |
| State space | `Lti.normalizeMatrices` supplies omitted matrices. `Lti.placePoles` computes state feedback with a tensor method or robust YT and KNV0 placement on evaluated matrices. |
| Windows | `Windows` adds Bartlett, triangular, Bartlett–Hann, Blackman–Harris, Nuttall, Bohman, Parzen, cosine, Lanczos, general cosine, general Hamming, Gaussian, general Gaussian, exponential, Tukey, Kaiser–Bessel derived, Dolph–Chebyshev, Taylor, and DPSS. The window objects can also be passed to FIR and spectral methods that accept `WindowFunction`. DPSS returns unit-norm tapers and their in-band energy fractions. A periodic taper drops the last sample of the symmetric prototype and is normalized over the returned samples. Ratios use the design half-bandwidth in cycles per sample, `timeBandwidth / (length + 1)` for periodic tapers and `timeBandwidth / length` for symmetric tapers. Rows retain the order of the prototype. |

```java
var design = IirDesign.design(IirDesign.Family.ELLIPTIC, new double[]{96}, new double[]{156},
        1, 45, 1024);
var filtered = Iir.sosFilter(input, design.toSos(input.descriptor().dataType()));
var zoom = ChirpZ.zoomFft(filtered.expandDims(-1), 256, 70, 120, 1024, true);
```

### Multi-input feedback, blocked convolution and automatic smoothing

`Lti.placePoles(a, b, poles)` returns a matrix of shape `[inputs, states]` so that `a.sub(b.matmul(k))` has the requested poles. The tensor overload uses Ackermann's formula and reduces a multi-input pair to a controllable single-input pair. It can run with symbolic matrices.

`Lti.placePoles(aRows, bRows, poles, Lti.PoleMethod.YT)` takes evaluated `double[][]` matrices and returns the gain tensor, a real eigenvector basis, the ordered target poles, `computedPoles()` from the closed-loop matrix and convergence information. YT optimizes pairs of real eigenvectors and accepts complex conjugate poles. KNV0 optimizes one column at a time and requires real poles. Both maximize the absolute determinant of the unit-norm eigenvector matrix. YT interleaves real-pair sweep passes with complex-pair sweeps. Synaptik selects a deterministic starting basis. The gains and number of iterations can differ from SciPy's. The optional tolerance and iteration limit default to 0.001 and 30. [Tits and Yang's technical report](https://drum.lib.umd.edu/items/040c7da5-4d36-4d9f-9392-d2f7570b19d4) · [SciPy pole-placement methods](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.place_poles.html)

`Convolution.overlapAddNd(image, kernel, Convolution.Mode.SAME, new int[]{0, 1}, new long[]{32, 48})` divides the first operand into blocks on both spatial axes. Omit block lengths for automatic sizing, and omit axes to convolve along every signal axis. Axes used as batch dimensions can broadcast.

`Convolution.overlapAddComplex` takes the same arguments with a final packing axis of size two for real and imaginary parts. An operand with packing size one is treated as real. The output always has packing size two. Dense integer and lower-precision floating inputs are promoted for FFT arithmetic. Mixed floating inputs use the wider compute dtype. As in Fourier transforms, negative indices refer to the full tensor rank, so `-2` is the last signal axis. The complex path uses full forward and inverse FFTs. [SciPy overlap-add convolution](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.oaconvolve.html)

`Splines.whittakerHendersonAuto(samples, 2, weights)` returns the fitted signal and the selected penalty as tensors. Zero weights mark missing observations and reduce the residual degrees of freedom in the REML criterion. The selector compares a finite REML optimum near the numerical search limit with the infinite-penalty model. Explicit positive infinity fits a weighted polynomial of degree `order - 1`. [SciPy Whittaker–Henderson smoothing](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.whittaker_henderson.html)

### SciPy compatibility

The Synaptik entry points above cover the feature gaps from the earlier operation inventory. APIs use Synaptik's tensor dtypes, complex layout and execution model. For example, the default frame range of `ShortTimeFFT` follows the window length, including positions where an endpoint weight happens to be zero. Peak property intervals take scalar limits, and compatibility of defaults, accepted dtypes and edge behavior depends on the operation. [SciPy signal catalog](https://docs.scipy.org/doc/scipy/reference/signal.html)

The native module covers the transform families in `scipy.fft`, including complex, real and Hermitian FFTs, DCT/DST types I–IV and FFTLog, with their inverses. The numerical helpers include frequency grids, spectrum shifts, efficient FFT lengths and FFTLog offsets. Worker and backend selection are configured through the runtime. [SciPy FFT catalog](https://docs.scipy.org/doc/scipy/reference/fft.html)
