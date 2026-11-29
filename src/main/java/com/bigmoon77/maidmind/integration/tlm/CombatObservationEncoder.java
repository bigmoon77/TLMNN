package com.bigmoon77.maidmind.integration.tlm;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/** Converts immutable observations into a fixed-order numeric vector. */
public final class CombatObservationEncoder {
    private static final CombatObservationEncoder DEFAULT_ENCODER =
            new CombatObservationEncoder(CombatFeatureSchema.defaultSchema());

    private final CombatFeatureSchema schema;

    public CombatObservationEncoder(CombatFeatureSchema schema) {
        this.schema = Objects.requireNonNull(schema, "schema");
    }

    public static CombatObservationEncoder defaultEncoder() {
        return DEFAULT_ENCODER;
    }

    public EncodedCombatObservation encode(CombatObservation observation) {
        Objects.requireNonNull(observation, "observation");
        List<Double> values = new ArrayList<>(schema.inputSize());

        for (CombatFeatureSchema.FeatureDefinition feature : schema.maidFeatures()) {
            values.add(feature.normalize(observation, 0, 0, 0));
        }

        for (int index = 0; index < schema.maxEntities() && !schema.entityFeatures().isEmpty(); index++) {
            boolean present = index < observation.nearbyEntities().size();
            values.add(present ? 1.0 : 0.0);
            for (CombatFeatureSchema.FeatureDefinition feature : schema.entityFeatures()) {
                values.add(present ? feature.normalize(observation, 0, 0, index) : 0.0);
            }
        }

        int radius = schema.terrainRadius();
        for (int z = -radius; z <= radius && !schema.terrainFeatures().isEmpty(); z++) {
            for (int x = -radius; x <= radius; x++) {
                TerrainObservation.Cell cell = Math.abs(x) <= observation.terrain().radius()
                        && Math.abs(z) <= observation.terrain().radius()
                        ? observation.terrain().cellAt(x, z) : null;
                boolean present = cell != null && cell.hasGround();
                values.add(present ? 1.0 : 0.0);
                for (CombatFeatureSchema.FeatureDefinition feature : schema.terrainFeatures()) {
                    values.add(present ? feature.normalize(observation, x, z, 0) : 0.0);
                }
            }
        }

        if (values.size() != schema.inputSize()) {
            throw new IllegalStateException("Encoded input size mismatch: expected "
                    + schema.inputSize() + " but got " + values.size());
        }

        double[] vector = new double[values.size()];
        for (int index = 0; index < values.size(); index++) vector[index] = values.get(index);
        List<String> entityTypeIds = observation.nearbyEntities().stream()
                .limit(schema.maxEntities())
                .map(entity -> entity.entityType().toString())
                .toList();
        List<Integer> inventorySlots = new ArrayList<>(observation.maid().inventory().size());
        List<String> inventoryItemIds = new ArrayList<>(observation.maid().inventory().size());
        List<Integer> inventoryCounts = new ArrayList<>(observation.maid().inventory().size());
        for (MaidSnapshot.InventoryEntry entry : observation.maid().inventory()) {
            inventorySlots.add(entry.slot());
            inventoryItemIds.add(entry.itemId().toString());
            inventoryCounts.add(entry.count());
        }

        return new EncodedCombatObservation(
                schema.version(),
                1,
                schema.fingerprint(),
                schema.featureNames(),
                vector,
                entityTypeIds,
                inventorySlots,
                inventoryItemIds,
                inventoryCounts
        );
    }

    public record EncodedCombatObservation(
            int schemaVersion,
            int categoricalSchemaVersion,
            String schemaFingerprint,
            List<String> featureNames,
            double[] values,
            List<String> entityTypeIds,
            List<Integer> inventorySlots,
            List<String> inventoryItemIds,
            List<Integer> inventoryCounts
    ) {
        public EncodedCombatObservation {
            featureNames = List.copyOf(featureNames);
            values = values.clone();
            entityTypeIds = entityTypeIds == null ? List.of() : List.copyOf(entityTypeIds);
            inventorySlots = inventorySlots == null ? List.of() : List.copyOf(inventorySlots);
            inventoryItemIds = inventoryItemIds == null ? List.of() : List.copyOf(inventoryItemIds);
            inventoryCounts = inventoryCounts == null ? List.of() : List.copyOf(inventoryCounts);
            if (featureNames.size() != values.length) {
                throw new IllegalArgumentException("Feature names and values must have the same size");
            }
            if (inventorySlots.size() != inventoryItemIds.size()
                    || inventorySlots.size() != inventoryCounts.size()) {
                throw new IllegalArgumentException("Inventory categorical arrays must have equal lengths");
            }
        }

        @Override
        public double[] values() {
            return values.clone();
        }

        public int size() {
            return values.length;
        }
    }
}
