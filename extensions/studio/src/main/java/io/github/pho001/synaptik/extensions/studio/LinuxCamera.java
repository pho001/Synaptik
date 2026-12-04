package io.github.pho001.synaptik.extensions.studio;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.StructLayout;
import java.lang.foreign.SymbolLookup;
import java.lang.invoke.MethodHandle;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.TimeUnit;
import java.util.function.BooleanSupplier;

import static io.github.pho001.synaptik.extensions.studio.CameraNative.bind;
import static io.github.pho001.synaptik.extensions.studio.CameraNative.call;
import static java.lang.foreign.MemoryLayout.PathElement.groupElement;
import static java.lang.foreign.MemorySegment.NULL;
import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_INT;
import static java.lang.foreign.ValueLayout.JAVA_LONG;
import static java.lang.foreign.ValueLayout.JAVA_SHORT;

/** Single-plane V4L2 capture on the 64-bit x86 and ARM Linux ABIs. */
final class LinuxCamera {
    private static final int READ = 2, WRITE = 1; // _IOC_READ and _IOC_WRITE
    private static final int CAPABILITY_BYTES = 104, FORMAT_BYTES = 208, BUFFER_BYTES = 88, REQUEST_BYTES = 20;
    private static final long QUERY_CAP = ioctlCode(READ, 0, CAPABILITY_BYTES);
    private static final long SET_FORMAT = ioctlCode(READ | WRITE, 5, FORMAT_BYTES);
    private static final long REQUEST_BUFFERS = ioctlCode(READ | WRITE, 8, REQUEST_BYTES);
    private static final long QUERY_BUFFER = ioctlCode(READ | WRITE, 9, BUFFER_BYTES);
    private static final long QUEUE_BUFFER = ioctlCode(READ | WRITE, 15, BUFFER_BYTES);
    private static final long DEQUEUE_BUFFER = ioctlCode(READ | WRITE, 17, BUFFER_BYTES);
    private static final long STREAM_ON = ioctlCode(WRITE, 18, Integer.BYTES);
    private static final long STREAM_OFF = ioctlCode(WRITE, 19, Integer.BYTES);
    private static final int VIDEO_CAPTURE = 1, MEMORY_MMAP = 1;
    private static final int CAP_STREAMING = 0x0400_0000, CAP_READWRITE = 0x0100_0000, CAP_DEVICE_CAPS = 0x8000_0000;
    private static final int O_RDWR = 2, O_NONBLOCK = 0x800, O_CLOEXEC = 0x8_0000;
    private static final int EAGAIN = 11, EINTR = 4, EINVAL = 22, BUFFER_ERROR = 0x40;
    private static final int MAX_BYTES = CameraFrame.MAX_PIXELS * 4;
    private static final int RGB24 = fourcc("RGB3"), BGR24 = fourcc("BGR3"), MJPEG = fourcc("MJPG"),
            JPEG = fourcc("JPEG"), YUYV = fourcc("YUYV");

    private final SystemApi api;
    private final Arena arena;
    private final MemorySegment state;
    private final int fd;
    private final BooleanSupplier cancelled;

    private LinuxCamera(Arena arena, String device, BooleanSupplier cancelled) throws IOException {
        this.api = SystemApi.INSTANCE;
        this.arena = arena;
        this.state = arena.allocate(SystemApi.CALL_STATE);
        this.cancelled = cancelled;
        fd = (int) call(api.open, state, arena.allocateFrom(device), O_RDWR | O_NONBLOCK | O_CLOEXEC);
        if (fd < 0) throw failure("Could not open " + device + ". Check that the device exists and that Studio has access");
    }

    static CameraFrame capture(int index, BooleanSupplier cancelled) throws IOException {
        if (!List.of("amd64", "x86_64", "aarch64", "arm64").contains(System.getProperty("os.arch", "")))
            throw new IOException("Studio camera capture on Linux requires a 64-bit x86 or ARM JDK.");
        if (index < 0) throw new IOException("Enter a nonnegative camera index.");
        try (var arena = Arena.ofConfined()) {
            var camera = new LinuxCamera(arena, "/dev/video" + index, cancelled);
            try { return camera.read(); }
            finally { call(camera.api.close, camera.fd); }
        }
    }

    private CameraFrame read() throws IOException {
        var info = arena.allocate(CAPABILITY_BYTES, 4);
        require(QUERY_CAP, info, "Read V4L2 capabilities");
        int capabilities = integer(info, 84);
        if ((capabilities & CAP_DEVICE_CAPS) != 0) capabilities = integer(info, 88);
        if ((capabilities & VIDEO_CAPTURE) == 0)
            throw new IOException("This device does not provide single-plane V4L2 video capture. Choose a different /dev/video index.");
        var format = negotiate();
        boolean readSupported = (capabilities & CAP_READWRITE) != 0;
        if ((capabilities & CAP_STREAMING) != 0) return stream(format, readSupported);
        if (readSupported) return readFrame(format);
        throw new IOException("The selected camera does not support V4L2 memory-mapped or read capture.");
    }

    private Format negotiate() throws IOException {
        var format = arena.allocate(FORMAT_BYTES, 8);
        for (int requested : new int[]{RGB24, BGR24, MJPEG, YUYV}) {
            format.fill((byte) 0);
            put(format, 0, VIDEO_CAPTURE);
            // The kernel can substitute resolution or format. Decode the actual negotiated values.
            put(format, 8, 640);
            put(format, 12, 480);
            put(format, 16, requested);
            if (ioctl(SET_FORMAT, format) < 0) {
                if (error() == EINVAL) continue;
                throw failure("Set V4L2 image format");
            }
            int pixel = integer(format, 16);
            if (pixel != RGB24 && pixel != BGR24 && pixel != MJPEG && pixel != JPEG && pixel != YUYV) continue;
            int width = integer(format, 8), height = integer(format, 12);
            CameraFrame.size(width, height);
            int stride = integer(format, 24), bytes = integer(format, 28);
            if (bytes < 1 || bytes > MAX_BYTES) throw new IOException("The camera returned an unsupported buffer size.");
            return new Format(width, height, pixel, stride, bytes);
        }
        throw new IOException("The camera did not offer RGB, BGR, MJPEG or YUYV.");
    }

    private CameraFrame stream(Format format, boolean readSupported) throws IOException {
        var request = arena.allocate(REQUEST_BYTES, 4);
        put(request, 0, 2);
        put(request, 4, VIDEO_CAPTURE);
        put(request, 8, MEMORY_MMAP);
        if (ioctl(REQUEST_BUFFERS, request) < 0) {
            if (error() == EINVAL && readSupported) return readFrame(format);
            throw failure("Allocate V4L2 capture buffers");
        }
        int count = integer(request, 0);
        if (count < 1 || count > 64) throw new IOException("The camera returned an unsupported buffer count.");
        var buffer = arena.allocate(BUFFER_BYTES, 8);
        var mappings = new ArrayList<MemorySegment>(count);
        var type = arena.allocateFrom(JAVA_INT, VIDEO_CAPTURE);
        boolean started = false;
        try {
            for (int i = 0; i < count; i++) {
                initialize(buffer);
                put(buffer, 0, i);
                require(QUERY_BUFFER, buffer, "Read V4L2 capture buffer");
                long size = Integer.toUnsignedLong(integer(buffer, 72));
                long offset = Integer.toUnsignedLong(integer(buffer, 64));
                if (size < 1 || size > MAX_BYTES) throw new IOException("The camera returned an unsupported mapped buffer size.");
                // mmap(PROT_READ | PROT_WRITE, MAP_SHARED).
                var pointer = (MemorySegment) call(api.mmap, state, NULL, size, 3, 1, fd, offset);
                if (pointer.address() == -1L) throw failure("Map V4L2 capture buffer");
                mappings.add(pointer.reinterpret(size));
                require(QUEUE_BUFFER, buffer, "Queue V4L2 capture buffer");
            }
            require(STREAM_ON, type, "Start V4L2 capture");
            started = true;
            return nextBuffer(format, buffer, mappings);
        } finally {
            if (started) ioctl(STREAM_OFF, type);
            for (var mapping : mappings) call(api.munmap, mapping, mapping.byteSize());
            // Closing the descriptor also releases the kernel's V4L2 buffers.
        }
    }

    private CameraFrame nextBuffer(Format format, MemorySegment buffer, List<MemorySegment> mappings) throws IOException {
        var poll = pollDescriptor();
        long deadline = captureDeadline();
        for (;;) {
            awaitFrame(poll, deadline);
            initialize(buffer);
            if (ioctl(DEQUEUE_BUFFER, buffer) < 0) {
                if (error() == EAGAIN) continue;
                throw failure("Read camera frame");
            }
            int index = integer(buffer, 0), used = integer(buffer, 8);
            if (index < 0 || index >= mappings.size()) throw new IOException("The camera returned an invalid buffer index.");
            if ((integer(buffer, 12) & BUFFER_ERROR) != 0 || used == 0) {
                require(QUEUE_BUFFER, buffer, "Requeue incomplete camera frame");
                continue;
            }
            ExperimentData.check(cancelled);
            var mapping = mappings.get(index);
            if (used < 0 || used > mapping.byteSize()) throw new IOException("The camera returned an invalid frame size.");
            return format.decode(mapping.asSlice(0, used));
        }
    }

    private CameraFrame readFrame(Format format) throws IOException {
        var bytes = arena.allocate(format.bytes());
        var poll = pollDescriptor();
        long deadline = captureDeadline();
        for (;;) {
            awaitFrame(poll, deadline);
            long size = (long) call(api.read, state, fd, bytes, bytes.byteSize());
            if (size > 0) return format.decode(bytes.asSlice(0, size));
            if (size == 0 || error() == EINTR || error() == EAGAIN) continue;
            throw failure("Read V4L2 camera frame");
        }
    }

    private MemorySegment pollDescriptor() {
        var poll = arena.allocate(8, 4); // struct pollfd
        put(poll, 0, fd);
        poll.set(JAVA_SHORT, 4, (short) 1); // POLLIN
        return poll;
    }

    private static long captureDeadline() { return System.nanoTime() + TimeUnit.SECONDS.toNanos(10); }

    private void awaitFrame(MemorySegment poll, long deadline) throws IOException {
        for (;;) {
            ExperimentData.check(cancelled);
            if (System.nanoTime() >= deadline) throw new IOException("Timed out waiting for the Linux camera to deliver a frame.");
            int ready = (int) call(api.poll, state, poll, 1L, 100);
            if (ready < 0) {
                if (error() == EINTR) continue;
                throw failure("Wait for V4L2 camera frame");
            }
            if (ready == 0) continue;
            short events = poll.get(JAVA_SHORT, 6);
            if ((events & 1) != 0) return; // POLLIN
            if ((events & (8 | 16 | 32)) != 0) // POLLERR, POLLHUP, POLLNVAL
                throw new IOException("The camera stopped delivering frames.");
        }
    }

    private static void initialize(MemorySegment buffer) {
        buffer.fill((byte) 0);
        put(buffer, 4, VIDEO_CAPTURE);
        put(buffer, 60, MEMORY_MMAP);
    }

    private void require(long request, MemorySegment data, String message) throws IOException {
        if (ioctl(request, data) < 0) throw failure(message);
    }

    private int ioctl(long request, MemorySegment data) {
        int result;
        do { result = (int) call(api.ioctl, state, fd, request, data); }
        while (result < 0 && error() == EINTR);
        return result;
    }

    private int error() { return state.get(JAVA_INT, SystemApi.ERRNO); }

    private IOException failure(String context) {
        int code = error();
        var message = (MemorySegment) call(api.strerror, code);
        return new IOException(context + ": " + (NULL.equals(message) ? "errno " + code : message.reinterpret(512).getString(0)) + ".");
    }

    private static int integer(MemorySegment segment, long offset) { return segment.get(JAVA_INT, offset); }

    private static void put(MemorySegment segment, long offset, int value) { segment.set(JAVA_INT, offset, value); }

    static long ioctlCode(int mode, int number, int size) {
        return (long) mode << 30 | (long) size << 16 | 'V' << 8 | number;
    }

    private static int fourcc(String code) {
        return code.charAt(0) | code.charAt(1) << 8 | code.charAt(2) << 16 | code.charAt(3) << 24;
    }

    private record Format(int width, int height, int pixel, int stride, int bytes) {
        CameraFrame decode(MemorySegment data) throws IOException {
            if (pixel == MJPEG || pixel == JPEG) return CameraFrame.jpeg(data);
            var layout = pixel == RGB24 ? CameraFrame.Format.RGB : pixel == BGR24 ? CameraFrame.Format.BGR : CameraFrame.Format.YUYV;
            int packedStride = width * (pixel == YUYV ? 2 : 3);
            return CameraFrame.packed(width, height, stride == 0 ? packedStride : stride, data, layout);
        }
    }

    private static final class SystemApi {
        static final StructLayout CALL_STATE = Linker.Option.captureStateLayout();
        static final long ERRNO = CALL_STATE.byteOffset(groupElement("errno"));
        static final SystemApi INSTANCE = new SystemApi();

        private final SymbolLookup libc = CameraNative.LINKER.defaultLookup();
        private final Linker.Option captureError = Linker.Option.captureCallState("errno");
        private final MethodHandle open = bind(libc, "open", FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_INT),
                captureError, Linker.Option.firstVariadicArg(2));
        private final MethodHandle close = bind(libc, "close", FunctionDescriptor.of(JAVA_INT, JAVA_INT));
        private final MethodHandle ioctl = bind(libc, "ioctl", FunctionDescriptor.of(JAVA_INT, JAVA_INT, JAVA_LONG, ADDRESS),
                captureError, Linker.Option.firstVariadicArg(2));
        private final MethodHandle mmap = bind(libc, "mmap", FunctionDescriptor.of(ADDRESS,
                ADDRESS, JAVA_LONG, JAVA_INT, JAVA_INT, JAVA_INT, JAVA_LONG), captureError);
        private final MethodHandle munmap = bind(libc, "munmap", FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_LONG));
        private final MethodHandle read = bind(libc, "read", FunctionDescriptor.of(JAVA_LONG, JAVA_INT, ADDRESS, JAVA_LONG), captureError);
        private final MethodHandle poll = bind(libc, "poll", FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_LONG, JAVA_INT), captureError);
        private final MethodHandle strerror = bind(libc, "strerror", FunctionDescriptor.of(ADDRESS, JAVA_INT));
    }
}
