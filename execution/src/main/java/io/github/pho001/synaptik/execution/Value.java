package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.ValueType;

/** Detached, immutable argument or publication of an inference session. */
public sealed interface Value permits HostValue, SequenceValue, OptionalValue,
        MapValue, SparseTensorValue, StringTensorValue, ComplexTensorValue {
    /** {@return this value's logical tensor or composite type} */
    ValueType type();
}
