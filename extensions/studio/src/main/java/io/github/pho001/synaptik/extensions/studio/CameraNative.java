package io.github.pho001.synaptik.extensions.studio;

import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.SymbolLookup;
import java.lang.invoke.MethodHandle;

final class CameraNative {
    static final Linker LINKER = Linker.nativeLinker();

    private CameraNative() {}

    static MethodHandle bind(SymbolLookup library, String symbol, FunctionDescriptor signature, Linker.Option... options) {
        return LINKER.downcallHandle(library.findOrThrow(symbol), signature, options);
    }

    static Object call(MethodHandle function, Object... arguments) {
        try { return function.invokeWithArguments(arguments); }
        catch (RuntimeException | Error failure) { throw failure; }
        catch (Throwable failure) { throw new IllegalStateException("Camera system call failed", failure); }
    }
}
