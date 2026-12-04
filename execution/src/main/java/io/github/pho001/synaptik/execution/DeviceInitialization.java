package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.initialization.TensorInitializer;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.runtime.DeviceBuffer;
import io.github.pho001.synaptik.runtime.DeviceState;

import java.lang.foreign.MemorySegment;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Cold initialization only: generated graphs and their code leases never enter a session. */
final class DeviceInitialization {
    private DeviceInitialization() {}

    static DeviceState create(Execution execution, StateSchema schema, StateSchema modelSchema,
                           Map<String, Model.Initialization> recipes, StateSnapshot supplied,
                           Map<String, Tensor> auxiliary) {
        return Autocast.disabled().call(() -> createUncast(execution, schema, modelSchema, recipes, supplied, auxiliary));
    }

    private static DeviceState createUncast(Execution execution, StateSchema schema, StateSchema modelSchema,
                                         Map<String, Model.Initialization> recipes, StateSnapshot supplied,
                                         Map<String, Tensor> auxiliary) {
        if (supplied != null && !modelSchema.equals(supplied.schema())) {
            throw new IllegalArgumentException("Initial values must exactly match the model schema");
        }
        var hostEntries = new ArrayList<io.github.pho001.synaptik.state.StateEntry>();
        var hostValues = new LinkedHashMap<String, MemorySegment>();
        var generated = new LinkedHashMap<String, Tensor>();
        for (var entry : modelSchema.entries()) {
            if (supplied != null) {
                hostEntries.add(entry);
                hostValues.put(entry.name(), supplied.data(entry.name()));
                continue;
            }
            var recipe = recipes.get(entry.name());
            if (recipe == null) throw new IllegalStateException("Missing initialization recipe: " + entry.name());
            if (recipe.initializer() instanceof TensorInitializer symbolic) {
                generated.put(entry.name(), Tensor.initialized(entry.descriptor().shape(),
                        entry.descriptor().dataType(), symbolic, recipe.seed()));
            } else {
                hostEntries.add(entry);
                hostValues.put(entry.name(), MemorySegment.ofArray(recipe.initializer().initialize(entry, recipe.seed())));
            }
        }
        generated.putAll(auxiliary);
        var names = new ArrayList<>(generated.keySet());
        var outputs = new ArrayList<Tensor>(names.size());
        for (String name : names) {
            Tensor value = generated.get(name);
            if (!schema.entry(name).descriptor().equals(value.descriptor())) {
                throw new IllegalArgumentException("Initializer descriptor differs: " + name);
            }
            // Distinct publications also support recipes sharing a single expression instance.
            outputs.add(value.reshape(value.descriptor().shape()));
        }
        var runtime = execution.runtime();
        try (var host = runtime.uploadState(new StateSchema(hostEntries), hostValues);
             var code = outputs.isEmpty() ? null : execution.function(outputs).inputs(List.of()).compile();
             var result = code == null ? null : code.execute(List.of())) {
            var buffers = new LinkedHashMap<String, DeviceBuffer>();
            var retained = new ArrayList<DeviceBuffer>(hostEntries.size());
            try {
                for (var entry : hostEntries) {
                    var buffer = host.retain(entry.name());
                    retained.add(buffer);
                    buffers.put(entry.name(), buffer);
                }
                if (result != null) {
                    var values = result.forwardOutputs();
                    for (int i = 0; i < names.size(); i++) buffers.put(names.get(i), values.get(i));
                }
                return runtime.retainState(schema, buffers);
            } finally {
                for (int i = retained.size() - 1; i >= 0; i--) retained.get(i).close();
            }
        }
    }
}
