package io.github.pho001.synaptik.extensions.catalog;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class LayerPresetTest {
    @Test void conditionalRetainsNarrowIntegerDescriptorsOnBothBranches() {
        var narrow = new TensorDescriptor(NarrowInteger.INT4, Shape.of(2, 4));
        var preset = LayerPreset.IF;
        var precision = PrecisionPolicy.FLOAT32;
        var inputs = preset.prototypeInputs(narrow, precision);
        var falseInput = preset.sides(inputs, precision).getLast();
        assertFalse(falseInput.compatible().test(new TensorDescriptor(DataType.INT32, narrow.shape())));
        var conditional = preset.build("choose", inputs, precision);

        assertEquals(List.of(narrow, new TensorDescriptor(DataType.BOOL, Shape.scalar()), narrow),
                conditional.inputDescriptors());
        assertEquals(narrow, conditional.outputDescriptor());
        assertTrue(conditional.source().isPresent());
    }

    @Test void normalizationKeepsASymbolicBoundaryWithConcreteDefaultParameters() {
        var shape = Shape.ofDimensions(new DynamicDimension("batch"), new DynamicDimension("width"));
        var input = new TensorDescriptor(DataType.FLOAT32, shape);
        for (var preset : List.of(LayerPreset.LAYER_NORM, LayerPreset.RMS_NORM)) {
            var model = preset.build("normalize", List.of(input), PrecisionPolicy.FLOAT32);
            assertEquals(input, model.inputDescriptor());
            assertEquals(input, model.outputDescriptor());
            assertEquals(Shape.of(1), model.schema().entry("normalize/scale").descriptor().shape());
        }
    }

    @Test void normalizationDoesNotOfferWidthOneForAConstrainedExpression() {
        var width = DimensionExpressions.addConstant(new DynamicDimension("features"), 2);
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("batch"), width));
        for (var preset : List.of(LayerPreset.LAYER_NORM, LayerPreset.RMS_NORM)) {
            var refusal = assertThrows(IllegalArgumentException.class,
                    () -> preset.build("normalize", List.of(input), PrecisionPolicy.FLOAT32));
            assertTrue(refusal.getMessage().contains("concrete trailing input extent"));
        }
    }

    @Test void gatherChoicesUseActualIndexGeometryAndLogicalFormat() {
        var data = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4));
        for (var preset : List.of(LayerPreset.GATHER, LayerPreset.GATHER_ELEMENTS, LayerPreset.GATHER_ND)) {
            var precision = PrecisionPolicy.FLOAT32;
            var valid = preset.prototypeInputs(data, precision).getLast();
            var compatible = preset.sides(List.of(data), precision).getFirst().compatible();
            assertTrue(compatible.test(new TensorDescriptor(DataType.INT32, valid.shape())));
            assertTrue(compatible.test(valid));
            assertFalse(compatible.test(new TensorDescriptor(NarrowInteger.INT4, valid.shape())));
            if (preset == LayerPreset.GATHER_ELEMENTS)
                assertFalse(compatible.test(new TensorDescriptor(DataType.INT64, Shape.of(2))));
        }
    }

    @Test void decoderKeepsItsMemoryMaskOnTheMemorySequence() {
        var preset = LayerPreset.TRANSFORMER_DECODER;
        var precision = PrecisionPolicy.FLOAT32;
        var query = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3, 8));
        var memory = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 5, 12));
        var queryMask = new TensorDescriptor(DataType.BOOL, Shape.of(2, 3));
        var memoryMask = new TensorDescriptor(DataType.BOOL, Shape.of(2, 5));
        var withQueryMask = List.of(query, memory, queryMask);
        var last = preset.sides(withQueryMask, precision).getLast();
        assertFalse(last.optional());
        assertFalse(last.compatible().test(queryMask));
        assertTrue(last.compatible().test(memoryMask));

        var inputs = List.of(query, memory, queryMask, memoryMask);
        var decoder = preset.build("decoder", inputs, precision).source().orElseThrow();
        assertEquals(List.of("input", "memory", "queryValid", "memoryValid"),
                decoder.inputs().stream().map(Model.DataInput::name).toList());
        assertEquals(inputs, decoder.inputs().stream().map(port -> decoder.graph()
                .value(decoder.graph().inputs().get(port.graphInputIndex())).descriptor()).toList());
        assertEquals(List.of(query), decoder.structure().layer().outputs());
    }
}
