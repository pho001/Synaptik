package io.github.pho001.synaptik.iree;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.stablehlo.StableHloLowering;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.AveragePool2dAttrs;
import io.github.pho001.synaptik.tensor.operation.Conv2dAttrs;
import io.github.pho001.synaptik.tensor.ops.NormalizationOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;
import org.junit.jupiter.api.condition.EnabledOnOs;
import org.junit.jupiter.api.condition.OS;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;

class IreeNormalizationTest {
    @Test
    void convolutionNormalizationPoolingAndBackwardMatchIndependentChannelEquations() {
        verify(RuntimeConfiguration.cpu("iree"));
    }

    @Test
    @EnabledOnOs(OS.MAC)
    @EnabledIfSystemProperty(named = "os.arch", matches = "aarch64|arm64")
    void metalConvolutionNormalizationPoolingAndBackwardMatchIndependentChannelEquations() {
        verify(RuntimeConfiguration.metal("iree"));
    }

    @Test
    @EnabledOnOs(OS.MAC)
    @EnabledIfSystemProperty(named = "os.arch", matches = "aarch64|arm64")
    void metalAggressiveTuningProfilePreservesLayerNormalization() {
        var provider = new IreeBackend();
        var profile = provider.descriptor().targets().stream()
                .filter(target -> target.deviceType().equals("metal")).findFirst().orElseThrow().profiles().stream()
                .filter(candidate -> "true".equals(candidate.parameters().get("aggressive-fusion"))).findFirst().orElseThrow();
        var configuration = new RuntimeConfiguration("iree", "metal", 0, profile.parameters());
        var input = Tensor.input(DataType.FLOAT32, Shape.of(2, 64));
        float epsilon = 1e-5f;
        var normalized = NormalizationOps.layerNorm(input, Shape.of(64), ScalarValue.float32(epsilon));
        var graph = GraphCapture.capture(CaptureRequest.forward(List.of(normalized)).withInputs(List.of(input)));
        float[] samples = new float[128];
        float[] expected = new float[128];
        for (int i = 0; i < samples.length; i++) {
            float scale = i < 64 ? 1 : 3;
            float centered = i % 64 < 32 ? -scale : scale;
            samples[i] = centered + (i < 64 ? 4 : -2);
            expected[i] = centered / (float) Math.sqrt(scale * scale + epsilon);
        }
        try (var runtime = Runtimes.open(configuration);
             var function = runtime.compile(StableHloLowering.lower(graph, ShapeBindings.empty(),
                     runtime.device().target(), TraceContext.disabled()))) {
            assertArrayEquals(expected, values(function.run(List.of(bytes(samples))).getFirst()), 1e-6f);
        }
    }

    private static void verify(RuntimeConfiguration configuration) {
        int batches = 4, channels = 32, spatial = 20 * 24, count = batches * spatial;
        int size = batches * channels * spatial;
        float[] input = new float[size], scale = new float[channels], bias = new float[channels];
        float[] runningMean = new float[channels], runningVariance = new float[channels];
        float[] expectedDx = new float[size], expectedScale = new float[channels], expectedBias = new float[channels];
        float[] expectedMean = new float[channels], expectedVariance = new float[channels];
        float[] kernel = new float[channels * channels * 9], convolutionBias = new float[channels];
        for (int channel = 0; channel < channels; channel++) kernel[(channel * channels + channel) * 9 + 4] = 1;
        double expectedLoss = 0;
        float epsilon = 1e-5f, momentum = .2f;
        for (int channel = 0; channel < channels; channel++) {
            scale[channel] = .75f + channel * .01f;
            bias[channel] = -.2f + channel * .003f;
            runningMean[channel] = -channel * .01f;
            runningVariance[channel] = 1 + channel * .02f;
            double mean = 0;
            for (int sample = 0; sample < count; sample++) {
                int index = (sample / spatial * channels + channel) * spatial + sample % spatial;
                input[index] = (float) (Math.sin(sample * .019 + channel * .13) * .7 + channel * .1);
                mean += input[index];
            }
            mean /= count;
            double variance = 0;
            for (int sample = 0; sample < count; sample++) {
                int index = (sample / spatial * channels + channel) * spatial + sample % spatial;
                double centered = input[index] - mean;
                variance += centered * centered;
            }
            variance /= count;
            double inverse = 1 / Math.sqrt(variance + epsilon), sumUpstream = 0, sumNormalizedUpstream = 0;
            for (int sample = 0; sample < count; sample++) {
                int index = (sample / spatial * channels + channel) * spatial + sample % spatial;
                double normalized = (input[index] - mean) * inverse;
                double output = normalized * scale[channel] + bias[channel];
                if (output > 0) {
                    expectedLoss += output / size;
                    sumUpstream += 1.0 / size;
                    sumNormalizedUpstream += normalized / size;
                }
            }
            for (int sample = 0; sample < count; sample++) {
                int index = (sample / spatial * channels + channel) * spatial + sample % spatial;
                double normalized = (input[index] - mean) * inverse;
                double upstream = normalized * scale[channel] + bias[channel] > 0 ? 1.0 / size : 0;
                expectedDx[index] = (float) (scale[channel] * inverse * (upstream - sumUpstream / count
                        - normalized * sumNormalizedUpstream / count));
            }
            expectedScale[channel] = (float) sumNormalizedUpstream;
            expectedBias[channel] = (float) sumUpstream;
            expectedMean[channel] = (float) ((1 - (double) momentum) * runningMean[channel] + momentum * mean);
            expectedVariance[channel] = (float) ((1 - (double) momentum) * runningVariance[channel]
                    + momentum * variance * count / (count - 1));
        }
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(batches, channels, 20, 24));
        Tensor gamma = Tensor.input(DataType.FLOAT32, Shape.of(channels)), beta = Tensor.input(gamma.descriptor());
        Tensor mean = Tensor.input(gamma.descriptor()), variance = Tensor.input(gamma.descriptor());
        Tensor weight = Tensor.input(DataType.FLOAT32, Shape.of(channels, channels, 3, 3));
        Tensor convBias = Tensor.input(gamma.descriptor());
        var normalized = x.conv2d(weight, convBias, new Conv2dAttrs(1, 1, 1, 1, 1, 1, 1))
                .batchNormTraining(1, gamma, beta, mean, variance,
                        ScalarValue.float32(momentum), ScalarValue.float32(epsilon));
        Tensor loss = normalized.output().relu().averagePool2d(new AveragePool2dAttrs(2, 2, 2, 2, 0, 0, 1, 1, false)).mean();
        var graph = GraphCapture.capture(CaptureRequest.withGradients(
                List.of(loss, normalized.nextRunningMean(), normalized.nextRunningVariance()), loss, List.of(x, gamma, beta, convBias, weight))
                .withInputs(List.of(x, gamma, beta, mean, variance, convBias, weight)));
        try (var runtime = Runtimes.open(configuration);
             var function = runtime.compile(StableHloLowering.lower(graph, ShapeBindings.empty(),
                     runtime.device().target(), TraceContext.disabled()))) {
            var output = function.run(List.of(bytes(input), bytes(scale), bytes(bias), bytes(runningMean), bytes(runningVariance),
                    bytes(convolutionBias), bytes(kernel)));
            assertArrayEquals(new float[]{(float) expectedLoss}, values(output.get(0)), 2e-6f);
            assertArrayEquals(expectedMean, values(output.get(1)), 2e-6f);
            assertArrayEquals(expectedVariance, values(output.get(2)), 2e-6f);
            assertArrayEquals(expectedDx, values(output.get(3)), 2e-8f);
            assertArrayEquals(expectedScale, values(output.get(4)), 2e-6f);
            assertArrayEquals(expectedBias, values(output.get(5)), 2e-6f);
            assertArrayEquals(new float[channels], values(output.get(6)), 2e-6f);
            assertArrayEquals(weightGradient(input, expectedDx, batches, channels, 20, 24), values(output.get(7)), 2e-6f);
        }
    }

    private static float[] weightGradient(float[] input, float[] upstream, int batches, int channels, int height, int width) {
        float[] result = new float[channels * channels * 9];
        for (int output = 0; output < channels; output++) {
            for (int source = 0; source < channels; source++) {
                for (int ky = 0; ky < 3; ky++) {
                    for (int kx = 0; kx < 3; kx++) {
                        double sum = 0;
                        for (int batch = 0; batch < batches; batch++) {
                            for (int y = 0; y < height; y++) {
                                int iy = y + ky - 1;
                                if (iy < 0 || iy >= height) continue;
                                for (int x = 0; x < width; x++) {
                                    int ix = x + kx - 1;
                                    if (ix < 0 || ix >= width) continue;
                                    sum += (double) upstream[((batch * channels + output) * height + y) * width + x]
                                            * input[((batch * channels + source) * height + iy) * width + ix];
                                }
                            }
                        }
                        result[(output * channels + source) * 9 + ky * 3 + kx] = (float) sum;
                    }
                }
            }
        }
        return result;
    }

    private static byte[] bytes(float[] values) {
        var result = ByteBuffer.allocate(values.length * Float.BYTES).order(ByteOrder.nativeOrder());
        for (float value : values) result.putFloat(value);
        return result.array();
    }

    private static float[] values(byte[] bytes) {
        var source = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder()).asFloatBuffer();
        float[] result = new float[source.remaining()];
        source.get(result);
        return result;
    }
}
