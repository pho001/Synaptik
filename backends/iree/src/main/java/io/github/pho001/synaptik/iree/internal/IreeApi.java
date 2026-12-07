package io.github.pho001.synaptik.iree.internal;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.invoke.MethodHandle;
import java.nio.file.Path;

import static java.lang.foreign.ValueLayout.*;

/** Exact synchronous synaptik_iree.h ABI. The caller owns all handles and error slots. */
final class IreeApi implements AutoCloseable {
    private final Arena library = Arena.ofShared();
    private final MethodHandle contextCreate, contextRelease, executableLoad, executableRelease;
    private final MethodHandle upload, download, bufferRelease, byteLength, dtype, rank, dimension, execute, errorFree;

    IreeApi(Path path) {
        try {
            SymbolLookup symbols = SymbolLookup.libraryLookup(path, library);
            Linker linker = Linker.nativeLinker();
            contextCreate = bind(linker, symbols, "context_create", FunctionDescriptor.of(ADDRESS, ADDRESS, JAVA_INT, ADDRESS));
            contextRelease = bind(linker, symbols, "context_release", FunctionDescriptor.ofVoid(ADDRESS));
            executableLoad = bind(linker, symbols, "executable_load", FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS, ADDRESS));
            executableRelease = bind(linker, symbols, "executable_release", FunctionDescriptor.ofVoid(ADDRESS));
            upload = bind(linker, symbols, "buffer_upload", FunctionDescriptor.of(ADDRESS, ADDRESS, JAVA_INT, JAVA_LONG, ADDRESS, ADDRESS, JAVA_LONG, ADDRESS));
            download = bind(linker, symbols, "buffer_download", FunctionDescriptor.ofVoid(ADDRESS, ADDRESS, ADDRESS, JAVA_LONG, ADDRESS));
            bufferRelease = bind(linker, symbols, "buffer_release", FunctionDescriptor.ofVoid(ADDRESS));
            byteLength = bind(linker, symbols, "buffer_byte_length", FunctionDescriptor.of(JAVA_LONG, ADDRESS));
            dtype = bind(linker, symbols, "buffer_dtype", FunctionDescriptor.of(JAVA_INT, ADDRESS));
            rank = bind(linker, symbols, "buffer_rank", FunctionDescriptor.of(JAVA_LONG, ADDRESS));
            dimension = bind(linker, symbols, "buffer_dimension", FunctionDescriptor.of(JAVA_LONG, ADDRESS, JAVA_LONG));
            execute = bind(linker, symbols, "execute", FunctionDescriptor.ofVoid(ADDRESS, ADDRESS, JAVA_LONG, ADDRESS, JAVA_LONG, ADDRESS));
            errorFree = bind(linker, symbols, "error_free", FunctionDescriptor.ofVoid(ADDRESS));
        } catch (RuntimeException | Error failure) {
            library.close();
            throw failure;
        }
    }

    private static MethodHandle bind(Linker linker, SymbolLookup lookup, String name, FunctionDescriptor signature) {
        String symbol = "syn_iree_" + name;
        return linker.downcallHandle(lookup.find(symbol).orElseThrow(() ->
                new IllegalStateException("Missing IREE ABI symbol: " + symbol)), signature);
    }

    MemorySegment contextCreate(MemorySegment driver, int workers, MemorySegment error) {
        try { return (MemorySegment) contextCreate.invokeExact(driver, workers, error); }
        catch (Throwable failure) { throw failed(failure); }
    }
    void contextRelease(MemorySegment context) {
        try { contextRelease.invokeExact(context); }
        catch (Throwable failure) { throw failed(failure); }
    }
    MemorySegment executableLoad(MemorySegment context, MemorySegment path, MemorySegment error) {
        try { return (MemorySegment) executableLoad.invokeExact(context, path, error); }
        catch (Throwable failure) { throw failed(failure); }
    }
    void executableRelease(MemorySegment executable) {
        try { executableRelease.invokeExact(executable); }
        catch (Throwable failure) { throw failed(failure); }
    }
    MemorySegment upload(MemorySegment context, int type, long rank, MemorySegment dimensions,
                         MemorySegment data, long bytes, MemorySegment error) {
        try { return (MemorySegment) upload.invokeExact(context, type, rank, dimensions, data, bytes, error); }
        catch (Throwable failure) { throw failed(failure); }
    }
    void download(MemorySegment context, MemorySegment buffer, MemorySegment data, long bytes, MemorySegment error) {
        try { download.invokeExact(context, buffer, data, bytes, error); }
        catch (Throwable failure) { throw failed(failure); }
    }
    void bufferRelease(MemorySegment buffer) {
        try { bufferRelease.invokeExact(buffer); }
        catch (Throwable failure) { throw failed(failure); }
    }
    long byteLength(MemorySegment buffer) {
        try { return (long) byteLength.invokeExact(buffer); }
        catch (Throwable failure) { throw failed(failure); }
    }
    int dtype(MemorySegment buffer) {
        try { return (int) dtype.invokeExact(buffer); }
        catch (Throwable failure) { throw failed(failure); }
    }
    long rank(MemorySegment buffer) {
        try { return (long) rank.invokeExact(buffer); }
        catch (Throwable failure) { throw failed(failure); }
    }
    long dimension(MemorySegment buffer, long axis) {
        try { return (long) dimension.invokeExact(buffer, axis); }
        catch (Throwable failure) { throw failed(failure); }
    }
    void execute(MemorySegment executable, MemorySegment inputs, long inputCount, MemorySegment outputs,
                 long outputCount, MemorySegment error) {
        try { execute.invokeExact(executable, inputs, inputCount, outputs, outputCount, error); }
        catch (Throwable failure) { throw failed(failure); }
    }

    void check(MemorySegment error, String operation) {
        MemorySegment message = error.get(ADDRESS, 0);
        if (message.equals(MemorySegment.NULL)) return;
        String text;
        try { text = message.reinterpret(Long.MAX_VALUE).getString(0); }
        finally {
            try { errorFree.invokeExact(message); }
            catch (Throwable failure) { throw failed(failure); }
        }
        throw new IllegalStateException("IREE " + operation + ": " + text);
    }

    private static RuntimeException failed(Throwable failure) {
        if (failure instanceof Error error) throw error;
        if (failure instanceof RuntimeException runtime) return runtime;
        return new IllegalStateException("IREE native call failed", failure);
    }

    @Override public void close() { library.close(); }
}
