package io.github.pho001.synaptik.extensions.studio;

/** Original native R2 engraving fitted to continuous gray relief, with three attached-tissue pulses. */
final class EngravedBrainSplashAnimation {
    private static final double WORLD_WIDTH = 1536, WORLD_HEIGHT = 1024, RATIO = 810.0 / 754;
    private static final ThreadLocal<TerminalImageEncoder.Cache> ENCODER = new ThreadLocal<>();
    private static final class Art {
        static final TerminalArtImage BRAIN = TerminalArtImage.load("brain-detail");
    }

    private EngravedBrainSplashAnimation() {}

    static SplashAnimation.Frame render(long millis, int columns, int rows) {
        var frame = SplashAnimation.Frame.forTerminal(columns, rows);
        int width = frame.width(), height = frame.height();
        if (width < 16 || height < 8) {
            frame.text(Math.max(0, (width - 8) / 2), height / 2, "NEUROTIK", 0x73d9cd); return frame;
        }
        int artHeight = Math.min(height - 6, (int) ((width - 2) / (2 * RATIO)));
        int artWidth = Math.max(1, (int) Math.round(artHeight * 2 * RATIO));
        int left = (width - artWidth) / 2, top = Math.max(0, (height - artHeight - 5) / 2);
        int pixelWidth = artWidth * TerminalImageEncoder.WIDTH, pixelHeight = artHeight * TerminalImageEncoder.HEIGHT;
        int[] original = Art.BRAIN.raster(pixelWidth, pixelHeight), samples = new int[TerminalImageEncoder.SAMPLES];
        double seconds = Math.floorMod(millis, SplashAnimation.LOOP_MILLIS) / 1000.0;
        double beat = SplashAnimation.brainBeat(seconds), scale = 1 + .027 * beat, gain = 1 + .17 * beat;
        var encoder = ENCODER.get();
        if (encoder == null || encoder.width != artWidth || encoder.height != artHeight) {
            encoder = new TerminalImageEncoder.Cache(SplashAnimation.Variant.BRAIN_UNICODE_DETAIL, artWidth, artHeight);
            ENCODER.set(encoder);
        }
        var scratch = new TerminalImageEncoder.Scratch();
        for (int y = 0; y < artHeight; y++) for (int x = 0; x < artWidth; x++) {
            for (int sy = 0; sy < TerminalImageEncoder.HEIGHT; sy++) for (int sx = 0; sx < TerminalImageEncoder.WIDTH; sx++) {
                int px = x * TerminalImageEncoder.WIDTH + sx, py = y * TerminalImageEncoder.HEIGHT + sy;
                int color = original[py * pixelWidth + px];
                if (beat > .002) {
                    double u = .5 + ((px + .5) / pixelWidth - .5) / scale;
                    double v = .5 + ((py + .5) / pixelHeight - .5) / scale;
                    color = Art.BRAIN.sample(u * WORLD_WIDTH, v * WORLD_HEIGHT,
                            WORLD_WIDTH / pixelWidth / scale, WORLD_HEIGHT / pixelHeight / scale) & 0xffffff;
                }
                int r = (color >> 16) & 255, g = (color >> 8) & 255, b = color & 255;
                int light = Math.max(r, Math.max(g, b));
                if (light <= 18) color = SplashAnimation.BACKGROUND;
                else color = ((int) Math.min(255, Math.round(r * gain)) << 16)
                        | ((int) Math.min(255, Math.round(g * gain)) << 8) | (int) Math.min(255, Math.round(b * gain));
                samples[sy * TerminalImageEncoder.WIDTH + sx] = color;
            }
            encoder.cell(frame, left + x, top + y, y * artWidth + x, samples, scratch);
        }
        String title = "N E U R O T I K", ornament = "───── · ◈ · ─────";
        int titleRow = top + artHeight + 1;
        frame.text((width - title.length()) / 2, titleRow, title, 0xd5dedb);
        frame.text((width - ornament.length()) / 2, titleRow + 1, ornament, 0x4d7773);
        return frame;
    }
}
