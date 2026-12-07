package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class LtiTest {
    private static final List<Lti.Discretization> HOLD_AND_BILINEAR = List.of(Lti.Discretization.ZOH,
            Lti.Discretization.TUSTIN, Lti.Discretization.EULER, Lti.Discretization.BACKWARD_EULER, Lti.Discretization.FOH);

    @Test void impulseInvariantAndCustomBilinearMatchScipyOnBothBackends() {
        var a = input(DataType.FLOAT64, 2, 2);
        var b = input(DataType.FLOAT64, 2, 2);
        var c = input(DataType.FLOAT64, 2, 2);
        var d = input(DataType.FLOAT64, 2, 2);
        var continuous = new Lti.Continuous(a, b, c, d);
        var proper = new Lti.Continuous(a, b, c, Tensor.full(Shape.of(2, 2), ScalarValue.float64(0)));
        var impulse = proper.discretize(.2, Lti.Discretization.IMPULSE);
        var gbtLow = continuous.discretize(.2, Lti.Discretization.GBT, .25);
        var gbtHigh = continuous.discretize(.2, Lti.Discretization.GBT, .75);
        var matrices = Tensor.stack(0, impulse.a(), impulse.b(), impulse.c(), impulse.d(),
                gbtLow.a(), gbtLow.b(), gbtLow.c(), gbtLow.d(), gbtHigh.a(), gbtHigh.b(), gbtHigh.c(), gbtHigh.d());
        var expected = new double[]{
                .9260572201736855, .1764771069887275, -.7059084279549102, .749580113184958,
                .2910977082279737, -.3615990327200378, .3085663823199928, .319842376841212,
                .5, 2, -1, 1.5, 1.3, -.1, .7, .475,
                .9622641509433962, .1886792452830189, -.7547169811320754, .7735849056603772,
                .2264150943396226, -.3938679245283019, .5283018867924528, .1226415094339623,
                .1179245283018868, 1.910377358490566, -1.273584905660377, 1.367924528301887,
                .3924528301886793, -.2879127358490566, .3415094339622642, .8444575471698113,
                .9032258064516129, .1612903225806452, -.6451612903225807, .7419354838709677,
                .2580645161290323, -.3649193548387097, .3870967741935485, .2338709677419355,
                -.5040322580645165, 1.673387096774194, -1.653225806451613, 1.088709677419355,
                .7774193548387098, -.08603830645161281, .4419354838709678, 1.23679435483871
        };
        var discreteResponse = impulse.impulseResponse(6, 1).output();
        var continuousResponse = proper.impulseResponse(6, .2, 1).output().mul(.2);
        var invalid = continuous.discretize(.2, Lti.Discretization.IMPULSE);
        var bindings = Map.of(a, HostValue.doubles(Shape.of(2, 2), 0, 1, -4, -1),
                b, HostValue.doubles(Shape.of(2, 2), 1, -2, 3, .25),
                c, HostValue.doubles(Shape.of(2, 2), .5, 2, -1, 1.5),
                d, HostValue.doubles(Shape.of(2, 2), .1, -.3, .2, .7));
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var result = Execution.on(runtime).compute(List.of(matrices, discreteResponse, continuousResponse, invalid.d()), bindings);
                assertArrayEquals(expected, result.get(0).toDoubleArray(), 3e-12, provider);
                assertArrayEquals(result.get(2).toDoubleArray(), result.get(1).toDoubleArray(), 1e-12, provider);
                for (double value : result.get(3).toDoubleArray()) assertTrue(Double.isNaN(value), provider);
            }
        }
    }

    @Test void gbtValidatesAlphaAndSharesTheNamedWeightEndpoints() {
        var one = Tensor.full(Shape.of(1, 1), ScalarValue.float32(1));
        var model = new Lti.Continuous(one, one, one, one);
        assertThrows(IllegalArgumentException.class, () -> model.discretize(.2, Lti.Discretization.GBT));
        for (double alpha : new double[]{-.1, 1.1, Double.NaN, Double.POSITIVE_INFINITY})
            assertThrows(IllegalArgumentException.class, () -> model.discretize(.2, Lti.Discretization.GBT, alpha));
        assertThrows(IllegalArgumentException.class, () -> model.discretize(0, Lti.Discretization.GBT, .75));
        var outputs = new ArrayList<Tensor>();
        for (var method : List.of(Lti.Discretization.EULER, Lti.Discretization.TUSTIN, Lti.Discretization.BACKWARD_EULER)) {
            double alpha = switch (method) {
                case EULER -> 0;
                case TUSTIN -> .5;
                case BACKWARD_EULER -> 1;
                default -> throw new AssertionError(method);
            };
            var gbt = model.discretize(.2, Lti.Discretization.GBT, alpha);
            var named = model.discretize(.2, method, Double.NaN);
            assertEquals(DataType.FLOAT32, gbt.b().descriptor().dataType());
            outputs.addAll(List.of(gbt.a().sub(named.a()), gbt.b().sub(named.b()),
                    gbt.c().sub(named.c()), gbt.d().sub(named.d())));
        }
        var stateless = new Lti.Continuous(Tensor.full(Shape.of(0, 0), ScalarValue.float32(0)),
                Tensor.full(Shape.of(0, 1), ScalarValue.float32(0)), Tensor.full(Shape.of(1, 0), ScalarValue.float32(0)), one);
        assertEquals(one, stateless.discretize(.2, Lti.Discretization.GBT, .75).d());
        var nearZero = Tensor.full(Shape.of(1, 1), ScalarValue.float32(1e-9f));
        var zero = new Lti.Continuous(stateless.a(), stateless.b(), stateless.c(), nearZero);
        outputs.add(zero.discretize(.2, Lti.Discretization.IMPULSE).d());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var result = Execution.on(runtime).compute(Tensor.stack(0, outputs.toArray(Tensor[]::new)), Map.of());
            assertArrayEquals(new float[13], result.toFloatArray(), 0);
        }
    }

    @Test void allDiscretizationsMatchScipyForMimoSystemsOnBothBackends() {
        var a = input(DataType.FLOAT64, 2, 2);
        var b = input(DataType.FLOAT64, 2, 2);
        var c = input(DataType.FLOAT64, 2, 2);
        var d = input(DataType.FLOAT64, 2, 2);
        var continuous = new Lti.Continuous(a, b, c, d);
        // The Tustin system has a zero leading pivot and requires a row interchange.
        var bindings = Map.of(a, HostValue.doubles(Shape.of(2, 2), 10, 4, -8, -2),
                b, HostValue.doubles(Shape.of(2, 2), 1, -2, 3, .25),
                c, HostValue.doubles(Shape.of(2, 2), .5, 2, -1, 1.5),
                d, HostValue.doubles(Shape.of(2, 2), .1, -.3, .2, .7));
        var expected = new double[][]{
                {5.148409147831824, 1.828292225095278, -3.656584450190555, -.3364675274540074},
                {.9497813736645826, -1.019726466274231, .03386802161795797, .5893798558381194},
                {.5, 2, -1, 1.5}, {.1, -.3, .2, .7},
                {6.5, 2.5, -5, -1}, {1.5, -1.4375, -.5, 1}, {-3.125, .625, -7.5, -1.25}, {-.025, .340625, -.925, 2.16875},
                {3, .8, -1.6, .6}, {.2, -.4, .6, .05}, {.5, 2, -1, 1.5}, {.1, -.3, .2, .7},
                {-11.66666666666668, -6.666666666666677, 13.33333333333335, 8.333333333333345},
                {-6.333333333333343, 4.333333333333339, 7.666666666666679, -4.916666666666674},
                {20.83333333333338, 13.33333333333336, 31.66666666666673, 19.1666666666667},
                {12.26666666666669, -7.966666666666678, 18.03333333333336, -11.00833333333335},
                {5.148409147831824, 1.828292225095278, -3.656584450190555, -.3364675274540074},
                {2.528696872261828, -2.274478174836882, -1.319239206212194, 1.745340445940167},
                {.5, 2, -1, 1.5}, {.5401437475383264, -.1279414954280478, .09184651751889965, 1.355019472118765}
        };
        var outputs = HOLD_AND_BILINEAR.stream().flatMap(method -> {
            var discrete = continuous.discretize(.2, method);
            assertEquals(.2, discrete.samplePeriod());
            return java.util.stream.Stream.of(discrete.a(), discrete.b(), discrete.c(), discrete.d());
        }).toList();
        var matrices = Tensor.stack(0, outputs.toArray(Tensor[]::new));
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var result = Execution.on(runtime).compute(matrices, bindings).toDoubleArray();
                for (int i = 0; i < expected.length; i++)
                    assertArrayEquals(expected[i], java.util.Arrays.copyOfRange(result, 4 * i, 4 * (i + 1)),
                            3e-12, provider + " matrix " + i);
            }
        }
    }

    @Test void fohIntegratesARampExactlyAndSingularImplicitMethodsReportNaN() {
        var a = input(DataType.FLOAT32, 2, 2);
        var b = input(DataType.FLOAT32, 2, 1);
        var c = input(DataType.FLOAT32, 1, 2);
        var d = input(DataType.FLOAT32, 1, 1);
        var u = input(DataType.FLOAT32, 4);
        var continuous = new Lti.Continuous(a, b, c, d);
        var foh = continuous.discretize(.25, Lti.Discretization.FOH);
        var ramp = foh.simulate(u).output();
        var one = Tensor.full(Shape.of(1, 1), ScalarValue.float32(1));
        var two = Tensor.full(Shape.of(1, 1), ScalarValue.float32(2));
        var singular = new Lti.Continuous(two, one, one, one).discretize(.5, Lti.Discretization.BACKWARD_EULER);
        var stateless = new Lti.Continuous(Tensor.full(Shape.of(0, 0), ScalarValue.float32(0)),
                Tensor.full(Shape.of(0, 1), ScalarValue.float32(0)), Tensor.full(Shape.of(1, 0), ScalarValue.float32(0)), one);
        for (var method : HOLD_AND_BILINEAR) assertEquals(one, stateless.discretize(.25, method).d());
        assertThrows(IllegalArgumentException.class, () -> continuous.discretize(0, Lti.Discretization.FOH));
        assertEquals(DataType.FLOAT32, foh.b().descriptor().dataType());
        var bindings = Map.of(a, HostValue.floats(Shape.of(2, 2), 0, 1, 0, 0),
                b, HostValue.floats(Shape.of(2, 1), 0, 1), c, HostValue.floats(Shape.of(1, 2), 1, 0),
                d, HostValue.floats(Shape.of(1, 1), 0), u, HostValue.floats(Shape.of(4), 0, .25f, .5f, .75f));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var results = Execution.on(runtime).compute(List.of(ramp, singular.a(), singular.b(), singular.c(), singular.d()), bindings);
            assertArrayEquals(new float[]{0, .0026041667f, .020833333f, .0703125f}, results.getFirst().toFloatArray(), 1e-7f);
            for (int i = 1; i < results.size(); i++) assertTrue(Float.isNaN(results.get(i).toFloatArray()[0]));
        }
    }

    @Test void continuousZeroOrderHoldSimulationsAndResponsesMatchScipyOnBothBackends() {
        var a = input(DataType.FLOAT64, 2, 2);
        var b = input(DataType.FLOAT64, 2, 1);
        var c = input(DataType.FLOAT64, 1, 2);
        var d = input(DataType.FLOAT64, 1, 1);
        var u = input(DataType.FLOAT64, 5);
        var x = input(DataType.FLOAT64, 2);
        var model = new Lti.Continuous(a, b, c, d);
        var discrete = model.discretize(.2);
        var impulse = model.impulseResponse(5, .2);
        var step = model.stepResponse(5, .2);
        var simulation = model.simulate(u, .2, x);
        var samples = Map.of(a, HostValue.doubles(Shape.of(2, 2), 0, 1, -4, -1),
                b, HostValue.doubles(Shape.of(2, 1), 0, 2), c, HostValue.doubles(Shape.of(1, 2), 2, .5),
                d, HostValue.doubles(Shape.of(1, 1), .25), u, HostValue.doubles(Shape.of(5), 0, 1, -1, .5, 2),
                x, HostValue.doubles(Shape.of(2), .3, -.4));
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var result = Execution.on(runtime).compute(List.of(discrete.a(), discrete.b(), impulse.time(),
                        impulse.output(), impulse.feedthrough(), step.output(), simulation.output(),
                        simulation.states(), simulation.finalState()), samples);
                assertArrayEquals(new double[]{.926057220173686, .176477106988728, -.705908427954910, .749580113184958},
                        result.get(0).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{.0369713899131573, .352954213977455}, result.get(1).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{0, .2, .4, .6, .8}, result.get(2).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{1, 1.455488541139868, 1.620140184731689, 1.523114149427170, 1.225728338209685},
                        result.get(3).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{.25}, result.get(4).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{.25, .500419886815042, .812706331082069, 1.130958693279940, 1.408555717117481},
                        result.get(5).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{.4, .408650359683001, -.061231948780537, -.046331488401413, .290896763425940},
                        result.get(6).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{.3, -.4, .207226323256615, -.511604573660456, .138588327693193,
                        -.176817208333845, .060165142186341, -.583323545548188, -.028741192475736, -.303241703245178},
                        result.get(7).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{-.006188427489285, .498893127712087}, result.get(8).toDoubleArray(), 1e-12, provider);
            }
        }
    }

    @Test void discreteMimoKeepsChannelOrderAndCanContinueFromFinalState() {
        var a = input(DataType.FLOAT32, 2, 2);
        var b = input(DataType.FLOAT32, 2, 2);
        var c = input(DataType.FLOAT32, 2, 2);
        var d = input(DataType.FLOAT32, 2, 2);
        var u = input(DataType.FLOAT32, 3, 2);
        var x = input(DataType.FLOAT32, 2);
        var model = new Lti.Discrete(a, b, c, d, .25);
        var simulation = model.simulate(u, x);
        var first = model.simulate(u.sliceAxis(0, 0, 2), x);
        var last = model.simulate(u.sliceAxis(0, 2, 3), first.finalState());
        var inputs = Map.of(a, HostValue.floats(Shape.of(2, 2), .5f, 0, 0, .125f),
                b, HostValue.floats(Shape.of(2, 2), 2, -1, 1, .5f),
                c, HostValue.floats(Shape.of(2, 2), 1, 2, -1, 0),
                d, HostValue.floats(Shape.of(2, 2), 1, 0, .5f, -1),
                u, HostValue.floats(Shape.of(3, 2), 1, 2, 0, -1, 2, 1),
                x, HostValue.floats(Shape.of(2), 1, -2));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var actual = Execution.on(runtime).compute(List.of(simulation.output(), simulation.states(), simulation.finalState(),
                    last.output(), last.finalState(), model.stepResponse(3, 1).output(), model.impulseResponse(3, 1).output()), inputs);
            assertEquals(Shape.of(3, 2), actual.get(0).descriptor().shape());
            assertArrayEquals(new float[]{-2, -2.5f, 4, .5f, 2.6875f, -1.25f}, actual.get(0).toFloatArray());
            assertArrayEquals(new float[]{1, -2, .5f, 1.75f, 1.25f, -.28125f}, actual.get(1).toFloatArray());
            assertArrayEquals(new float[]{3.625f, 2.46484375f}, actual.get(2).toFloatArray());
            assertArrayEquals(new float[]{2.6875f, -1.25f}, actual.get(3).toFloatArray());
            assertArrayEquals(actual.get(2).toFloatArray(), actual.get(4).toFloatArray());
            assertArrayEquals(new float[]{0, -1, 0, 0, -.375f, .5f}, actual.get(5).toFloatArray());
            assertArrayEquals(new float[]{0, -1, 0, 1, -.375f, .5f}, actual.get(6).toFloatArray());
        }
        assertThrows(IllegalArgumentException.class, () -> model.simulate(input(DataType.FLOAT32, 3)));
        assertThrows(IllegalArgumentException.class, () -> model.simulate(u, input(DataType.FLOAT32, 3)));
        assertThrows(IllegalArgumentException.class, () -> model.stepResponse(2, 2));
    }

    @Test void singularContinuousDynamicsAndStatelessDiscreteSystemsAreValid() {
        var zero = Tensor.full(Shape.of(1, 1), ScalarValue.float64(0));
        var one = Tensor.full(Shape.of(1, 1), ScalarValue.float64(1));
        var integrator = new Lti.Continuous(zero, one, one, zero);
        var gain = new Lti.Discrete(Tensor.full(Shape.of(0, 0), ScalarValue.float64(0)),
                Tensor.full(Shape.of(0, 1), ScalarValue.float64(0)), Tensor.full(Shape.of(1, 0), ScalarValue.float64(0)),
                one.mul(2), .25);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var actual = Execution.on(runtime).compute(List.of(integrator.stepResponse(3, .25).output(),
                    integrator.impulseResponse(3, .25).output(), gain.stepResponse(3).output(),
                    gain.impulseResponse(3).output()), Map.of());
            assertArrayEquals(new double[]{0, .25, .5}, actual.get(0).toDoubleArray());
            assertArrayEquals(new double[]{1, 1, 1}, actual.get(1).toDoubleArray());
            assertArrayEquals(new double[]{2, 2, 2}, actual.get(2).toDoubleArray());
            assertArrayEquals(new double[]{2, 0, 0}, actual.get(3).toDoubleArray());
        }
        assertThrows(IllegalArgumentException.class, () -> integrator.discretize(0));
        assertThrows(IllegalArgumentException.class, () -> new Lti.Continuous(zero, one, one, input(DataType.FLOAT64, 2, 1)));
    }

    private static Tensor input(DataType type, long... shape) { return Tensor.input(type, Shape.of(shape)); }
}
