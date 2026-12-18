package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.Tensor;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/** A learned or rotary position boundary with ordered ports and a single Java computation. */
public record PositionPlan(String name, String kind, Map<String, String> options, List<String> inputs,
                           InitializationOptions initialization, Model.Definition forward) implements DeclaredPlan {
    public PositionPlan(String name, String kind, Map<String, String> options, boolean explicitPositions, boolean mask,
                        InitializationOptions initialization, Model.Definition forward) {
        this(name, kind, options, ports(explicitPositions, mask), initialization, forward);
    }

    public PositionPlan {
        options = Map.copyOf(options);
        inputs = List.copyOf(inputs);
    }

    @Override public ModelStructure declaration(LayerInfo boundary) {
        return LayerBlockPlan.declaration(boundary, name, kind, options);
    }

    @Override public ForwardResult apply(List<Tensor> inputs, Map<String, Tensor> bindings, ForwardMode mode) {
        return forward.apply(inputs, bindings, mode);
    }

    private static List<String> ports(boolean explicitPositions, boolean mask) {
        var names = new ArrayList<String>(3);
        names.add("data");
        if (explicitPositions) names.add("positions");
        if (mask) names.add("mask");
        return names;
    }
}
