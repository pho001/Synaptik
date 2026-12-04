package io.github.pho001.synaptik.extensions.studio;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.function.BooleanSupplier;

import static io.github.pho001.synaptik.extensions.studio.CameraNative.bind;
import static io.github.pho001.synaptik.extensions.studio.CameraNative.call;
import static java.lang.foreign.MemorySegment.NULL;
import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static java.lang.foreign.ValueLayout.JAVA_INT;
import static java.lang.foreign.ValueLayout.JAVA_LONG;

/** AVFoundation video capture using the Objective-C runtime and a serial dispatch queue. */
final class MacCamera {
    private static final int BGRA = 0x42475241; // kCVPixelFormatType_32BGRA
    private static final int AUTHORIZATION_PENDING = 0, AUTHORIZED = 3;
    private static final long READ_ONLY = 1; // kCVPixelBufferLock_ReadOnly
    private static final String DELEGATE_NAME = "SynaptikStudioCameraDelegate";
    private static final Map<Long, CompletableFuture<CameraFrame>> CAPTURES = new ConcurrentHashMap<>();

    private MacCamera() {}

    static CameraFrame capture(int index, BooleanSupplier cancelled) throws IOException {
        var api = SystemApi.INSTANCE;
        var pool = (MemorySegment) call(api.pushPool);
        try (var arena = Arena.ofConfined()) {
            var deviceClass = api.classNamed("AVCaptureDevice");
            var devices = api.object(deviceClass, "devicesWithMediaType:", api.video);
            long count = NULL.equals(devices) ? 0 : (long) call(api.integer, devices, api.selector("count"));
            if (index < 0 || index >= count)
                throw new IOException(count == 0 ? "macOS did not report any cameras."
                        : "Camera index " + index + " is out of range. Available indices: 0–" + (count - 1) + ".");
            var device = (MemorySegment) call(api.objectIndex, devices, api.selector("objectAtIndex:"), (long) index);
            long permission = permission(api, deviceClass);
            if (permission != AUTHORIZED && permission != AUTHORIZATION_PENDING) throw permissionDenied();
            var error = arena.allocate(ADDRESS);
            // Creating the input requests access if macOS has not decided yet.
            var input = api.object(api.classNamed("AVCaptureDeviceInput"), "deviceInputWithDevice:error:", device, error);
            awaitPermission(api, deviceClass, cancelled);
            if (NULL.equals(input)) throw new IOException("Could not open the macOS camera." + api.errorDetail(error.get(ADDRESS, 0)));
            return read(api, input, arena, cancelled);
        } finally { call(api.popPool, pool); }
    }

    private static long permission(SystemApi api, MemorySegment deviceClass) {
        return (long) call(api.integerWithObject, deviceClass, api.selector("authorizationStatusForMediaType:"), api.video);
    }

    private static void awaitPermission(SystemApi api, MemorySegment deviceClass, BooleanSupplier cancelled) throws IOException {
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(30);
        for (;;) {
            ExperimentData.check(cancelled);
            long status = permission(api, deviceClass);
            if (status == AUTHORIZED) return;
            if (status != AUTHORIZATION_PENDING) throw permissionDenied();
            if (System.nanoTime() >= deadline)
                throw new IOException("Waiting for macOS camera permission timed out. Check System Settings → Privacy & Security → Camera.");
            try { Thread.sleep(100); }
            catch (InterruptedException interrupted) {
                Thread.currentThread().interrupt();
                throw new IOException("Camera permission check interrupted.", interrupted);
            }
        }
    }

    private static IOException permissionDenied() {
        return new IOException("macOS denied camera access. Check System Settings → Privacy & Security → Camera for the terminal running Studio.");
    }

    private static CameraFrame read(SystemApi api, MemorySegment input, Arena arena, BooleanSupplier cancelled) throws IOException {
        var frame = new CompletableFuture<CameraFrame>();
        MemorySegment session = NULL, output = NULL, delegate = NULL, queue = NULL;
        boolean attached = false;
        boolean started = false;
        try {
            session = api.object(api.classNamed("AVCaptureSession"), "new");
            output = api.object(api.classNamed("AVCaptureVideoDataOutput"), "new");
            delegate = api.object(api.delegateClass, "new");
            queue = (MemorySegment) call(api.createQueue, arena.allocateFrom("io.github.pho001.synaptik.studio.camera"), NULL);
            if (NULL.equals(session) || NULL.equals(output) || NULL.equals(delegate) || NULL.equals(queue))
                throw new IOException("Could not allocate a macOS camera session.");
            if (!api.accepts(session, "canAddInput:", input)) throw new IOException("macOS could not attach the camera input.");
            api.send(session, "addInput:", input);
            if (api.accepts(session, "canSetSessionPreset:", api.preset)) api.send(session, "setSessionPreset:", api.preset);
            if (!api.accepts(session, "canAddOutput:", output)) throw new IOException("macOS could not attach the camera frame output.");
            api.send(session, "addOutput:", output);
            var pixelType = (MemorySegment) call(api.objectInt, api.classNamed("NSNumber"), api.selector("numberWithUnsignedInt:"), BGRA);
            if (!api.accepts(api.object(output, "availableVideoCVPixelFormatTypes"), "containsObject:", pixelType))
                throw new IOException("The macOS camera does not support BGRA output.");
            var settings = api.object(api.classNamed("NSDictionary"), "dictionaryWithObject:forKey:", pixelType, api.pixelFormatKey);
            api.send(output, "setVideoSettings:", settings);
            disableMirroring(api, api.object(output, "connectionWithMediaType:", api.video));
            CAPTURES.put(delegate.address(), frame);
            call(api.sendPair, output, api.selector("setSampleBufferDelegate:queue:"), delegate, queue);
            attached = true;
            ExperimentData.check(cancelled);
            started = true;
            api.send(session, "startRunning");
            if ((byte) call(api.booleanNoArgument, session, api.selector("isRunning")) == 0)
                throw new IOException("The macOS camera could not start. It may be unavailable or already in use.");
            long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(10);
            while (System.nanoTime() < deadline) {
                ExperimentData.check(cancelled);
                try {
                    var result = frame.get(100, TimeUnit.MILLISECONDS);
                    ExperimentData.check(cancelled);
                    return result;
                } catch (TimeoutException waiting) {
                    // Poll for cancellation while AVFoundation delivers the first frame.
                } catch (ExecutionException failure) {
                    throw new IOException("Could not read the macOS camera frame.", failure.getCause());
                } catch (InterruptedException interrupted) {
                    Thread.currentThread().interrupt();
                    throw new IOException("Camera capture interrupted.", interrupted);
                }
            }
            throw new IOException("Timed out waiting for the macOS camera to deliver a frame.");
        } finally {
            CAPTURES.remove(delegate.address());
            if (started) api.send(session, "stopRunning");
            if (attached) {
                call(api.sendPair, output, api.selector("setSampleBufferDelegate:queue:"), NULL, NULL);
                call(api.syncQueue, queue, NULL, api.noop);
            }
            api.send(delegate, "release");
            api.send(output, "release");
            api.send(session, "release");
            if (!NULL.equals(queue)) call(api.releaseQueue, queue);
        }
    }

    private static void disableMirroring(SystemApi api, MemorySegment connection) {
        if (NULL.equals(connection)
                || (byte) call(api.booleanNoArgument, connection, api.selector("isVideoMirroringSupported")) == 0) return;
        call(api.sendBoolean, connection, api.selector("setAutomaticallyAdjustsVideoMirroring:"), (byte) 0);
        call(api.sendBoolean, connection, api.selector("setVideoMirrored:"), (byte) 0);
    }

    private static void sample(MemorySegment self, MemorySegment command, MemorySegment output,
                               MemorySegment sample, MemorySegment connection) {
        var capture = CAPTURES.get(self.address());
        if (capture == null || capture.isDone()) return;
        try {
            var api = SystemApi.INSTANCE;
            var pixels = (MemorySegment) call(api.imageBuffer, sample);
            if (NULL.equals(pixels)) return;
            capture.complete(copy(api, pixels));
        } catch (Throwable failure) { capture.completeExceptionally(failure); }
    }

    static CameraFrame copy(SystemApi api, MemorySegment pixels) throws IOException {
        if ((int) call(api.pixelFormat, pixels) != BGRA)
            throw new IOException("The camera did not return the requested BGRA pixels.");
        if ((int) call(api.lockPixels, pixels, READ_ONLY) != 0)
            throw new IOException("Could not lock the camera pixel buffer.");
        try {
            int width = Math.toIntExact((long) call(api.width, pixels));
            int height = Math.toIntExact((long) call(api.height, pixels));
            long stride = (long) call(api.stride, pixels);
            long bytes = (long) call(api.dataSize, pixels);
            var base = (MemorySegment) call(api.baseAddress, pixels);
            if (NULL.equals(base)) throw new IOException("The camera pixel buffer is empty.");
            return CameraFrame.packed(width, height, stride, base.reinterpret(bytes), CameraFrame.Format.BGRA);
        } finally { call(api.unlockPixels, pixels, READ_ONLY); }
    }

    private static void noop(MemorySegment context) {}

    static final class SystemApi {
        private static final Arena LIFETIME = Arena.global();
        static final SystemApi INSTANCE = new SystemApi();

        private final SymbolLookup objc = SymbolLookup.libraryLookup("/usr/lib/libobjc.A.dylib", Arena.global());
        private final SymbolLookup av = framework("AVFoundation");
        private final SymbolLookup cv = framework("CoreVideo");
        private final SymbolLookup cm = framework("CoreMedia");
        private final SymbolLookup dispatch = CameraNative.LINKER.defaultLookup();
        private final Map<String, MemorySegment> selectors = new ConcurrentHashMap<>();

        private final MethodHandle getClass = bind(objc, "objc_getClass", FunctionDescriptor.of(ADDRESS, ADDRESS));
        private final MethodHandle registerSelector = bind(objc, "sel_registerName", FunctionDescriptor.of(ADDRESS, ADDRESS));
        private final MethodHandle pushPool = bind(objc, "objc_autoreleasePoolPush", FunctionDescriptor.of(ADDRESS));
        private final MethodHandle popPool = bind(objc, "objc_autoreleasePoolPop", FunctionDescriptor.ofVoid(ADDRESS));
        private final MethodHandle object = message(FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS));
        private final MethodHandle objectWithObject = message(FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS, ADDRESS));
        private final MethodHandle objectWithPair = message(FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS, ADDRESS, ADDRESS));
        private final MethodHandle objectInt = message(FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS, JAVA_INT));
        private final MethodHandle objectIndex = message(FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS, JAVA_LONG));
        private final MethodHandle integer = message(FunctionDescriptor.of(JAVA_LONG, ADDRESS, ADDRESS));
        private final MethodHandle integerWithObject = message(FunctionDescriptor.of(JAVA_LONG, ADDRESS, ADDRESS, ADDRESS));
        private final MethodHandle booleanNoArgument = message(FunctionDescriptor.of(JAVA_BYTE, ADDRESS, ADDRESS));
        private final MethodHandle booleanWithObject = message(FunctionDescriptor.of(JAVA_BYTE, ADDRESS, ADDRESS, ADDRESS));
        private final MethodHandle send = message(FunctionDescriptor.ofVoid(ADDRESS, ADDRESS));
        private final MethodHandle sendBoolean = message(FunctionDescriptor.ofVoid(ADDRESS, ADDRESS, JAVA_BYTE));
        private final MethodHandle sendObject = message(FunctionDescriptor.ofVoid(ADDRESS, ADDRESS, ADDRESS));
        private final MethodHandle sendPair = message(FunctionDescriptor.ofVoid(ADDRESS, ADDRESS, ADDRESS, ADDRESS));
        private final MethodHandle createQueue = bind(dispatch, "dispatch_queue_create", FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS));
        private final MethodHandle syncQueue = bind(dispatch, "dispatch_sync_f", FunctionDescriptor.ofVoid(ADDRESS, ADDRESS, ADDRESS));
        private final MethodHandle releaseQueue = bind(dispatch, "dispatch_release", FunctionDescriptor.ofVoid(ADDRESS));
        private final MethodHandle imageBuffer = bind(cm, "CMSampleBufferGetImageBuffer", FunctionDescriptor.of(ADDRESS, ADDRESS));
        private final MethodHandle pixelFormat = bind(cv, "CVPixelBufferGetPixelFormatType", FunctionDescriptor.of(JAVA_INT, ADDRESS));
        private final MethodHandle lockPixels = bind(cv, "CVPixelBufferLockBaseAddress", FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_LONG));
        private final MethodHandle unlockPixels = bind(cv, "CVPixelBufferUnlockBaseAddress", FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_LONG));
        private final MethodHandle baseAddress = bind(cv, "CVPixelBufferGetBaseAddress", FunctionDescriptor.of(ADDRESS, ADDRESS));
        private final MethodHandle width = bind(cv, "CVPixelBufferGetWidth", FunctionDescriptor.of(JAVA_LONG, ADDRESS));
        private final MethodHandle height = bind(cv, "CVPixelBufferGetHeight", FunctionDescriptor.of(JAVA_LONG, ADDRESS));
        private final MethodHandle stride = bind(cv, "CVPixelBufferGetBytesPerRow", FunctionDescriptor.of(JAVA_LONG, ADDRESS));
        private final MethodHandle dataSize = bind(cv, "CVPixelBufferGetDataSize", FunctionDescriptor.of(JAVA_LONG, ADDRESS));

        private final MemorySegment video = pointer(av, "AVMediaTypeVideo");
        private final MemorySegment preset = pointer(av, "AVCaptureSessionPreset640x480");
        private final MemorySegment pixelFormatKey = pointer(cv, "kCVPixelBufferPixelFormatTypeKey");
        private final MemorySegment noop = callback("noop", FunctionDescriptor.ofVoid(ADDRESS));
        private final MemorySegment delegateClass = registerDelegate();

        private MemorySegment registerDelegate() {
            var allocate = bind(objc, "objc_allocateClassPair", FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS, JAVA_LONG));
            var dispose = bind(objc, "objc_disposeClassPair", FunctionDescriptor.ofVoid(ADDRESS));
            var register = bind(objc, "objc_registerClassPair", FunctionDescriptor.ofVoid(ADDRESS));
            var protocol = bind(objc, "objc_getProtocol", FunctionDescriptor.of(ADDRESS, ADDRESS));
            var addProtocol = bind(objc, "class_addProtocol", FunctionDescriptor.of(JAVA_BYTE, ADDRESS, ADDRESS));
            var addMethod = bind(objc, "class_addMethod", FunctionDescriptor.of(JAVA_BYTE, ADDRESS, ADDRESS, ADDRESS, ADDRESS));
            try (var arena = Arena.ofConfined()) {
                var type = (MemorySegment) call(allocate, classNamed("NSObject"), arena.allocateFrom(DELEGATE_NAME), 0L);
                if (NULL.equals(type)) throw new IllegalStateException("Could not create the macOS camera delegate.");
                var p = (MemorySegment) call(protocol, arena.allocateFrom("AVCaptureVideoDataOutputSampleBufferDelegate"));
                var handler = callback("sample", FunctionDescriptor.ofVoid(ADDRESS, ADDRESS, ADDRESS, ADDRESS, ADDRESS));
                if (NULL.equals(p) || (byte) call(addProtocol, type, p) == 0 || (byte) call(addMethod, type,
                        selector("captureOutput:didOutputSampleBuffer:fromConnection:"), handler, arena.allocateFrom("v@:@@@")) == 0) {
                    call(dispose, type);
                    throw new IllegalStateException("Could not register the macOS camera delegate.");
                }
                call(register, type);
                return type;
            }
        }

        private static MemorySegment callback(String name, FunctionDescriptor signature) {
            try {
                return CameraNative.LINKER.upcallStub(MethodHandles.lookup().findStatic(MacCamera.class, name,
                        signature.toMethodType()), signature, LIFETIME);
            } catch (ReflectiveOperationException failure) { throw new IllegalStateException(failure); }
        }

        private static SymbolLookup framework(String name) {
            return SymbolLookup.libraryLookup("/System/Library/Frameworks/" + name + ".framework/" + name, Arena.global());
        }

        private static MemorySegment pointer(SymbolLookup library, String symbol) {
            return library.findOrThrow(symbol).reinterpret(ADDRESS.byteSize()).get(ADDRESS, 0);
        }

        private MethodHandle message(FunctionDescriptor signature) { return bind(objc, "objc_msgSend", signature); }

        private MemorySegment classNamed(String name) {
            try (var arena = Arena.ofConfined()) {
                var type = (MemorySegment) call(getClass, arena.allocateFrom(name));
                if (NULL.equals(type)) throw new IllegalStateException("macOS class unavailable: " + name);
                return type;
            }
        }

        private MemorySegment selector(String name) {
            return selectors.computeIfAbsent(name, value -> {
                try (var arena = Arena.ofConfined()) { return (MemorySegment) call(registerSelector, arena.allocateFrom(value)); }
            });
        }

        private MemorySegment object(MemorySegment receiver, String name) {
            return (MemorySegment) call(object, receiver, selector(name));
        }

        private MemorySegment object(MemorySegment receiver, String name, MemorySegment value) {
            return (MemorySegment) call(objectWithObject, receiver, selector(name), value);
        }

        private MemorySegment object(MemorySegment receiver, String name, MemorySegment first, MemorySegment second) {
            return (MemorySegment) call(objectWithPair, receiver, selector(name), first, second);
        }

        private boolean accepts(MemorySegment receiver, String name, MemorySegment value) {
            return (byte) call(booleanWithObject, receiver, selector(name), value) != 0;
        }

        private void send(MemorySegment receiver, String name) { call(send, receiver, selector(name)); }

        private void send(MemorySegment receiver, String name, MemorySegment value) {
            call(sendObject, receiver, selector(name), value);
        }

        private String errorDetail(MemorySegment error) {
            if (NULL.equals(error)) return "";
            var string = object(object(error, "localizedDescription"), "UTF8String");
            return NULL.equals(string) ? "" : " " + string.reinterpret(4096).getString(0);
        }
    }
}
