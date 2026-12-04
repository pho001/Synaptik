package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.nio.file.Path;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;
import javax.imageio.ImageIO;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledOnOs;
import org.junit.jupiter.api.condition.OS;
import org.junit.jupiter.api.io.TempDir;
import static java.lang.foreign.MemorySegment.NULL;
import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_INT;
import static java.lang.foreign.ValueLayout.JAVA_LONG;
import static org.junit.jupiter.api.Assertions.*;

class InteractivePredictionTest {
    @Test void generationRollsItsContextWithinTheFixedBatchAndStopsAtEos() {
        var generator = new TextGeneration(List.of(new TensorDescriptor(DataType.INT32, Shape.of(2, 3))),
                List.of((int) 'a', (int) 'b', TextSequences.END_OF_WORD),
                new TextGeneration.Settings("a", 3, 6, TextGeneration.Selection.GREEDY, 1, 0));
        assertArrayEquals(new int[]{0, 0, 2, 0, 0, 2}, generator.example().toIntArray());
        var calls = new AtomicInteger();
        var results = generator.generate(input -> {
            int call = calls.incrementAndGet();
            var ids = input.toIntArray();
            if (ids[2] == 2) return HostValue.floats(Shape.of(2, 5), 50, 50, 0, 3, 0, 50, 50, 0, 3, 0);
            assertArrayEquals(call == 2 ? new int[]{0, 2, 3, 0, 2, 3} : new int[]{0, 2, 3, 0, 0, 2}, ids);
            return HostValue.floats(Shape.of(2, 5), 50, 50, 0, 0, 3, 50, 50, 0, 0, 3);
        }, () -> false, ignored -> {});
        assertEquals(4, calls.get());
        assertEquals(java.util.Collections.nCopies(3, new TextGeneration.Sample("ab", true)), results);
    }

    @Test void legacyVocabularyUsesTheCharacterLimitAndSamplingIsReproducible() {
        var generator = new TextGeneration(List.of(new TensorDescriptor(DataType.INT64, Shape.of(1, 2))),
                List.of((int) 'a', (int) 'b'), new TextGeneration.Settings("", 3, 5, TextGeneration.Selection.SAMPLE, 0.8, 42));
        var prediction = HostValue.floats(Shape.of(1, 4), 0, 0, 1, 1);
        var first = generator.generate(input -> prediction, () -> false, ignored -> {});
        var second = generator.generate(input -> prediction, () -> false, ignored -> {});
        assertEquals(first, second);
        assertTrue(first.stream().allMatch(sample -> !sample.ended() && sample.text().matches("[ab]{5}")));
    }

    @Test void textGenerationRejectsBothExtraClassesAndMissingClasses() {
        var generator = new TextGeneration(List.of(new TensorDescriptor(DataType.INT32, Shape.of(2, 3))),
                List.of((int) 'a', (int) 'b'), new TextGeneration.Settings("", 2, 1, TextGeneration.Selection.GREEDY, 1, 0));
        for (int classes : new int[]{3, 5}) {
            var descriptor = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, classes));
            var error = assertThrows(IllegalArgumentException.class, () -> generator.checkOutput(descriptor));
            assertTrue(error.getMessage().contains("output 0 has " + classes + " classes"));
            assertTrue(error.getMessage().contains("vocabulary defines 4 IDs"));
        }
    }

    @Test void cameraResizesRgbIntoTheExactInputLayoutAndRanksTheFirstRow(@TempDir Path directory) throws Exception {
        var frame = new CameraFrame(2, 1, new int[]{0xffff0000, 0xff0000ff});
        var chw = new CameraPrediction(List.of(new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3, 1, 2))),
                CameraPrediction.Layout.CHW, 1.0 / 255, 0);
        assertArrayEquals(new float[]{1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1}, chw.input(frame).toFloatArray(), 1e-6f);
        var hwc = new CameraPrediction(List.of(new TensorDescriptor(DataType.FLOAT64, Shape.of(1, 1, 1, 3))),
                CameraPrediction.Layout.HWC, 1.0 / 255, -0.5);
        assertArrayEquals(new double[]{0.5, -0.5, -0.5}, hwc.input(frame).toDoubleArray(), 1e-6);
        var grayscale = new CameraPrediction(List.of(new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 1, 1, 1))),
                CameraPrediction.Layout.CHW, 1.0 / 255, 0);
        assertArrayEquals(new float[]{0.299f}, grayscale.input(frame).toFloatArray(), 1e-6f);
        var result = chw.result(List.of(HostValue.floats(Shape.of(2, 3), 0, 3, -1, 4, 0, 0)), List.of("first", "second", "third"));
        var table = (InspectorContent.Table) result.sections().getLast().items().getFirst();
        assertEquals("second", table.rows().getFirst().get(1));
        Path diagnostic = directory.resolve("camera");
        grayscale.saveImages(diagnostic, frame, grayscale.input(frame));
        var raw = ImageIO.read(diagnostic.resolve("camera.png").toFile());
        assertEquals(2, raw.getWidth());
        assertEquals(0xff0000ff, raw.getRGB(1, 0));
        var prepared = ImageIO.read(diagnostic.resolve("model-input.png").toFile());
        assertEquals(1, prepared.getWidth());
        assertEquals(0xff4c4c4c, prepared.getRGB(0, 0));
    }

    @Test void cameraDecodesNativeFramesWithRowPaddingAndChecksLengths() {
        var bgra = MemorySegment.ofArray(new byte[]{0, 0, (byte) 255, 0, 8, 8, 8, 8, (byte) 255, 0, 0, 0});
        var frame = CameraFrame.packed(1, 2, 8, bgra, CameraFrame.Format.BGRA);
        assertEquals(0xffff0000, frame.argb(0, 0));
        assertEquals(0xff0000ff, frame.argb(0, 1));
        assertThrows(IllegalArgumentException.class,
                () -> CameraFrame.packed(1, 2, 8, bgra.asSlice(0, 11), CameraFrame.Format.BGRA));

        var yuyv = MemorySegment.ofArray(new byte[]{16, (byte) 128, (byte) 235, (byte) 128});
        var gray = CameraFrame.packed(2, 1, 4, yuyv, CameraFrame.Format.YUYV);
        assertEquals(0xff000000, gray.argb(0, 0));
        assertEquals(0xffffffff, gray.argb(1, 0));
    }

    @Test @EnabledOnOs(OS.MAC) void macCameraReadsASystemPixelBufferWithoutOpeningADevice() throws Exception {
        var api = MacCamera.SystemApi.INSTANCE;
        try (var arena = Arena.ofConfined()) {
            var coreVideo = SymbolLookup.libraryLookup("/System/Library/Frameworks/CoreVideo.framework/CoreVideo", arena);
            var coreFoundation = SymbolLookup.libraryLookup("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation", arena);
            var create = CameraNative.bind(coreVideo, "CVPixelBufferCreateWithBytes", FunctionDescriptor.of(JAVA_INT,
                    ADDRESS, JAVA_LONG, JAVA_LONG, JAVA_INT, ADDRESS, JAVA_LONG, ADDRESS, ADDRESS, ADDRESS, ADDRESS));
            var release = CameraNative.bind(coreFoundation, "CFRelease", FunctionDescriptor.ofVoid(ADDRESS));
            var row = arena.allocateFrom(JAVA_INT, 0xffff0000, 0xff0000ff);
            var output = arena.allocate(ADDRESS);
            assertEquals(0, (int) CameraNative.call(create, NULL, 2L, 1L, 0x42475241, row, 8L, NULL, NULL, NULL, output));
            var buffer = output.get(ADDRESS, 0);
            try {
                assertArrayEquals(new int[]{0xffff0000, 0xff0000ff}, MacCamera.copy(api, buffer).pixels());
            } finally { CameraNative.call(release, buffer); }
        }
    }
}
