package io.github.pho001.synaptik.xla.execution;

import io.github.pho001.synaptik.runtime.CompiledFunction;
import io.github.pho001.synaptik.runtime.StatefulFunction;
import io.github.pho001.synaptik.runtime.ExecutableInspection;
import io.github.pho001.synaptik.runtime.Program;
import io.github.pho001.synaptik.xla.XlaBackend;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TracePhase;
import io.github.pho001.synaptik.stablehlo.StableHloLowering;
import io.github.pho001.synaptik.stablehlo.StableHloModule;
import io.github.pho001.synaptik.stablehlo.StatefulLowering;
import io.github.pho001.synaptik.runtime.StatefulProgram;
import org.junit.jupiter.api.Test;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.*;

class ExecutableInspectionTest {
    @Test
    void optimizedProgramExposesNativeArrayTypesDimensionsAndOperandIdentities() {
        try (var runtime = XlaBackend.open(); var function = runtime.compile(conversion())) {
            var inspection = function.inspect();
            assertEquals("hlo_with_config", inspection.format());
            boolean output = false;
            boolean parameter = false;
            for (var computation : inspection.computations()) {
                var instructions = new HashMap<Long, ExecutableInspection.Instruction>();
                for (var instruction : computation.instructions()) {
                    assertNull(instructions.put(instruction.id(), instruction), "Instruction ids must be unique");
                    if (instruction.opcode().equals("parameter") && instruction.elementType().equals("f64")) {
                        assertEquals(List.of(8L), instruction.dimensions());
                        parameter = true;
                    }
                    if (instruction.elementType().equals("f32") && instruction.dimensions().equals(List.of(8L))) output = true;
                }
                for (var instruction : computation.instructions()) {
                    for (long operand : instruction.operandIds()) assertTrue(instructions.containsKey(operand));
                }
            }
            assertTrue(parameter, "The real f64 executable input must be represented");
            assertTrue(output, "The native f32 result type and dimensions must be represented");
            assertEquals(8L * Double.BYTES, inspection.memory().argumentBytes());
            assertTrue(inspection.memory().outputBytes() >= 8L * Float.BYTES);
            assertEquals(0, inspection.memory().aliasBytes(), "No inputs are donated or aliased by this program");
        }
    }

    @Test
    void immutableDetachedInspectionSurvivesEveryNativeOwnerAndSharedLeaseRelease() {
        ExecutableInspection detached;
        try (var runtime = XlaBackend.open(); var function = runtime.compile(conversion());
             var lease = runtime.compile(function.module())) {
            detached = function.inspect();
            function.close();
            assertThrows(IllegalStateException.class, function::inspect);
            assertEquals(detached, lease.inspect());
            assertThrows(UnsupportedOperationException.class, () -> detached.computations().clear());
            var computation = detached.computations().getFirst();
            assertThrows(UnsupportedOperationException.class, () -> computation.instructions().clear());
            var instruction = computation.instructions().getFirst();
            assertThrows(UnsupportedOperationException.class, () -> instruction.dimensions().clear());
            assertThrows(UnsupportedOperationException.class, () -> instruction.operandIds().clear());
        }
        assertEquals("hlo_with_config", detached.format());
        assertTrue(detached.computations().stream().flatMap(c -> c.instructions().stream())
                .anyMatch(i -> i.elementType().equals("f32") && i.dimensions().equals(List.of(8L))));
        assertEquals(8L * Double.BYTES, detached.memory().argumentBytes());
    }

    @Test
    void statefulInspectionMatchesItsUnderlyingExecutableAndRejectsClosedOwners() {
        var module = transition();
        try (var runtime = XlaBackend.open();
             var stateful = runtime.compile(module); var underlying = runtime.compile(module.module())) {
            assertEquals(underlying.inspect(), stateful.inspect());
            stateful.close();
            assertThrows(IllegalStateException.class, stateful::inspect);
            assertTrue(underlying.inspect().computations().stream().flatMap(c -> c.instructions().stream())
                    .anyMatch(i -> i.elementType().equals("f32") && i.dimensions().equals(List.of(8L))));
            runtime.close();
            assertThrows(IllegalStateException.class, underlying::inspect);
        }
        try (var runtime = XlaBackend.open(); var stateful = runtime.compile(module)) {
            runtime.close();
            assertThrows(IllegalStateException.class, stateful::inspect);
        }
    }

    @Test
    void traceCallbacksCannotInspectEitherFunctionAndColdQueriesDoNotCompileAgain() {
        var compiledRef = new AtomicReference<CompiledFunction>();
        var statefulRef = new AtomicReference<StatefulFunction>();
        var compiledRejection = new AtomicReference<Throwable>();
        var statefulRejection = new AtomicReference<Throwable>();
        var events = new java.util.ArrayList<TracePhase>();
        var trace = TraceContext.of(event -> {
            events.add(event.phase());
            if (compiledRef.get() != null) {
                try { compiledRef.get().inspect(); }
                catch (RuntimeException failure) { compiledRejection.set(failure); }
                try { statefulRef.get().inspect(); }
                catch (RuntimeException failure) { statefulRejection.set(failure); }
            }
        }, Set.of(TracePhase.COMPILE));
        var module = transition();
        try (var runtime = XlaBackend.open(trace); var stateful = runtime.compile(module);
             var compiled = runtime.compile(module.module())) {
            compiledRef.set(compiled);
            statefulRef.set(stateful);
            int before = events.size();
            assertEquals(compiled.inspect(), stateful.inspect());
            assertEquals(before, events.size(), "Inspection must not compile or emit compile events");
            try (var lease = runtime.compile(module.module())) {
                assertInstanceOf(IllegalStateException.class, compiledRejection.get());
                assertInstanceOf(IllegalStateException.class, statefulRejection.get());
                assertEquals(compiled.inspect(), lease.inspect());
            }
        }
    }

    private static Program conversion() {
        Tensor input = Tensor.input(DataType.FLOAT64, Shape.of(8));
        return StableHloLowering.lower(GraphCapture.capture(CaptureRequest.forward(
                List.of(input.cast(DataType.FLOAT32).neg())).withInputs(List.of(input))));
    }

    private static StatefulProgram transition() {
        Tensor input = Tensor.input(DataType.FLOAT32, Shape.of(8));
        Tensor output = input.neg();
        var schema = new StateSchema(List.of(new StateEntry("value", StateRole.BUFFER, input.descriptor())));
        return StatefulLowering.lower(StateCapture.capture(CaptureRequest.forward(List.of(output))
                .withInputs(List.of(input)), schema, Map.of("value", input), Map.of("value", output)));
    }
}
