package io.github.pho001.synaptik.nn.model;

import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import java.lang.foreign.ValueLayout;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class NamedModelConfigurationTest {
    @Test void namedWeightsKeepTheirInitialValuesWhenAnUnrelatedTransformIsInserted() {
        Model first = Model.builder().input(DataType.FLOAT32, 2, 3).seed(19)
                .named("projection").linear(4).build();
        Model second = Model.builder().input(DataType.FLOAT32, 2, 3).seed(19)
                .named("identity").then(value -> value)
                .named("projection").linear(4).build();
        assertArrayEquals(first.initialState().data("projection/weight").toArray(ValueLayout.JAVA_BYTE),
                second.initialState().data("projection/weight").toArray(ValueLayout.JAVA_BYTE));
    }

    @Test void typoOrNonparameterizedInitializerTargetsDoNotSilentlyLeaveWeightsUnchanged() {
        assertThrows(IllegalArgumentException.class, () -> Model.builder().input(DataType.FLOAT32, 2, 3)
                .named("projection").linear(4).weights("projeciton", Initializers.kaimingReluNormal()).build());
        assertThrows(IllegalArgumentException.class, () -> Model.builder().input(DataType.FLOAT32, 2, 3)
                .named("activation").relu().weights("activation", Initializers.kaimingReluNormal()).build());
        assertThrows(IllegalArgumentException.class, () -> Model.builder().input(DataType.FLOAT32, 2, 3)
                .named("same").linear(3).named("same").relu());
    }
}
