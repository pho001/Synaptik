package io.github.pho001.synaptik.state;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static org.junit.jupiter.api.Assertions.*;

class StateSnapshotProjectionTest {
    @Test
    void projectedValuesRemainDetachedReadOnlyAndRequireExactDeclarations() {
        var weight = new StateEntry("model/weight", StateRole.PARAMETER,
                new TensorDescriptor(DataType.FLOAT16, Shape.of(2)));
        var auxiliary = new StateEntry("optimizer/flag", StateRole.BUFFER,
                new TensorDescriptor(DataType.BOOL, Shape.scalar()));
        byte[] source = {(byte) 0x80, 0x12, 0x7d, 0x23};
        byte[] expected = source.clone();
        var snapshot = StateSnapshot.of(new StateSchema(List.of(auxiliary, weight)),
                Map.of(weight.name(), source, auxiliary.name(), new byte[]{1}));
        var projection = snapshot.project(new StateSchema(List.of(weight)));
        source[0] = 0;
        assertArrayEquals(expected, projection.data(weight.name()).toArray(JAVA_BYTE));
        assertThrows(IllegalArgumentException.class, () -> projection.data(weight.name()).set(JAVA_BYTE, 0, (byte) 0));
        assertThrows(IllegalArgumentException.class, () -> projection.data(auxiliary.name()));
        for (StateEntry invalid : List.of(
                new StateEntry(weight.name(), StateRole.BUFFER, weight.descriptor()),
                new StateEntry(weight.name(), StateRole.PARAMETER, new TensorDescriptor(DataType.BFLOAT16, Shape.of(2))),
                new StateEntry(weight.name(), StateRole.PARAMETER, new TensorDescriptor(DataType.FLOAT16, Shape.of(1, 2))),
                new StateEntry("missing", StateRole.PARAMETER, weight.descriptor()))) {
            assertThrows(IllegalArgumentException.class, () -> snapshot.project(new StateSchema(List.of(invalid))));
        }
        assertArrayEquals(expected, snapshot.data(weight.name()).toArray(JAVA_BYTE));
        assertArrayEquals(new byte[]{1}, snapshot.data(auxiliary.name()).toArray(JAVA_BYTE));
    }
}
