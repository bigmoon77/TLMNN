package com.bigmoon77.maidmind.integration.tlm;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.List;
import java.util.Objects;
import java.util.function.ToDoubleFunction;

/** Ordered, fixed-shape definition of numeric inputs consumed by a policy. */
public final class CombatFeatureSchema {
    public enum Group { MAID, ENTITY, TERRAIN }

    @FunctionalInterface
    public interface FeatureExtractor {
        double extract(CombatObservation observation, int slotX, int slotZ, int index);
    }

    public record FeatureDefinition(
            String name,
            Group group,
            double scale,
            double offset,
            double minimum,
            double maximum,
            double defaultValue,
            FeatureExtractor extractor
    ) {
        public FeatureDefinition {
            Objects.requireNonNull(name, "name");
            Objects.requireNonNull(group, "group");
            Objects.requireNonNull(extractor, "extractor");
            if (name.isBlank() || !Double.isFinite(scale) || !Double.isFinite(offset)
                    || !Double.isFinite(minimum) || !Double.isFinite(maximum)
                    || minimum > maximum || !Double.isFinite(defaultValue)) {
                throw new IllegalArgumentException("Invalid feature definition: " + name);
            }
        }

        public double normalize(CombatObservation observation, int slotX, int slotZ, int index) {
            double raw = extractor.extract(observation, slotX, slotZ, index);
            if (!Double.isFinite(raw)) {
                return defaultValue;
            }
            double normalized = (raw - offset) * scale;
            if (!Double.isFinite(normalized)) {
                return defaultValue;
            }
            return Math.max(minimum, Math.min(maximum, normalized));
        }
    }

    private final int version;
    private final int maxEntities;
    private final int terrainRadius;
    private final List<FeatureDefinition> maidFeatures;
    private final List<FeatureDefinition> entityFeatures;
    private final List<FeatureDefinition> terrainFeatures;
    private final List<String> featureNames;
    private final String fingerprint;

    private CombatFeatureSchema(Builder builder) {
        version = builder.version;
        maxEntities = builder.maxEntities;
        terrainRadius = builder.terrainRadius;
        maidFeatures = select(builder.features, Group.MAID);
        entityFeatures = select(builder.features, Group.ENTITY);
        terrainFeatures = select(builder.features, Group.TERRAIN);
        featureNames = buildFeatureNames();
        fingerprint = createFingerprint(builder.features);
    }

    private static List<FeatureDefinition> select(List<FeatureDefinition> source, Group group) {
        return source.stream().filter(feature -> feature.group() == group).toList();
    }

    private List<String> buildFeatureNames() {
        List<String> names = new ArrayList<>();
        for (FeatureDefinition feature : maidFeatures) {
            names.add("maid." + feature.name());
        }
        for (int slot = 0; slot < maxEntities && !entityFeatures.isEmpty(); slot++) {
            names.add("entities[" + slot + "].present");
            for (FeatureDefinition feature : entityFeatures) {
                names.add("entities[" + slot + "]." + feature.name());
            }
        }
        for (int z = -terrainRadius; z <= terrainRadius && !terrainFeatures.isEmpty(); z++) {
            for (int x = -terrainRadius; x <= terrainRadius; x++) {
                names.add("terrain[" + x + "," + z + "].present");
                for (FeatureDefinition feature : terrainFeatures) {
                    names.add("terrain[" + x + "," + z + "]." + feature.name());
                }
            }
        }
        return List.copyOf(names);
    }

    private String createFingerprint(List<FeatureDefinition> features) {
        StringBuilder source = new StringBuilder()
                .append("v=").append(version)
                .append(";entities=").append(maxEntities)
                .append(";terrainRadius=").append(terrainRadius);
        for (FeatureDefinition feature : features) {
            source.append(';').append(feature.group()).append(':').append(feature.name())
                    .append(':').append(feature.scale()).append(':').append(feature.offset())
                    .append(':').append(feature.minimum()).append(':').append(feature.maximum())
                    .append(':').append(feature.defaultValue());
        }
        try {
            byte[] digest = MessageDigest.getInstance("SHA-256")
                    .digest(source.toString().getBytes(StandardCharsets.UTF_8));
            return HexFormat.of().formatHex(digest);
        } catch (NoSuchAlgorithmException exception) {
            throw new IllegalStateException("SHA-256 is unavailable", exception);
        }
    }

    public int version() { return version; }
    public int maxEntities() { return maxEntities; }
    public int terrainRadius() { return terrainRadius; }
    public List<FeatureDefinition> maidFeatures() { return maidFeatures; }
    public List<FeatureDefinition> entityFeatures() { return entityFeatures; }
    public List<FeatureDefinition> terrainFeatures() { return terrainFeatures; }
    public List<String> featureNames() { return featureNames; }
    public String fingerprint() { return fingerprint; }
    public int inputSize() { return featureNames.size(); }

    public static Builder builder(int version) {
        return new Builder(version);
    }

    /** Default baseline schema. Keep its version/order stable after training starts. */
    public static CombatFeatureSchema defaultSchema() {
        return builder(8)
                .maxEntities(CombatObservation.MAX_OBSERVED_ENTITIES)
                .terrainRadius(8)
                .addMaid("health_ratio", observation -> observation.maid().maxHealth() <= 0.0f
                                ? 0.0 : observation.maid().health() / observation.maid().maxHealth(),
                        1.0, 0.0, 0.0, 1.0, 0.0)
                .addMaid("velocity_x", observation -> observation.maid().velocityX(),
                        4.0, 0.0, -1.0, 1.0, 0.0)
                .addMaid("velocity_y", observation -> observation.maid().velocityY(),
                        4.0, 0.0, -1.0, 1.0, 0.0)
                .addMaid("velocity_z", observation -> observation.maid().velocityZ(),
                        4.0, 0.0, -1.0, 1.0, 0.0)
                .addMaid("yaw", observation -> observation.maid().yaw(),
                        1.0 / 180.0, 0.0, -1.0, 1.0, 0.0)
                .addMaid("pitch", observation -> observation.maid().pitch(),
                        1.0 / 90.0, 0.0, -1.0, 1.0, 0.0)
                .addMaid("on_ground", observation -> observation.maid().onGround() ? 1.0 : 0.0,
                        1.0, 0.0, 0.0, 1.0, 0.0)
                .addMaid("inventory_occupied_ratio", observation -> {
                    int occupied = (int) observation.maid().inventory().stream()
                            .filter(entry -> entry.count() > 0).count();
                    int slots = observation.maid().inventory().size();
                    return slots == 0 ? 0.0 : (double) occupied / slots;
                }, 1.0, 0.0, 0.0, 1.0, 0.0)
                .addMaid("inventory_item_count", observation -> observation.maid().inventory().stream()
                        .mapToInt(MaidSnapshot.InventoryEntry::count).sum(),
                        1.0 / 64.0, 0.0, 0.0, 1.0, 0.0)
                .addMaid("ranged_ammo_count", observation -> observation.maid().rangedAmmoCount(),
                        1.0 / 64.0, 0.0, 0.0, 1.0, 0.0)
                .addMaid("holding_ranged_weapon", observation -> observation.maid().holdingRangedWeapon() ? 1.0 : 0.0,
                        1.0, 0.0, 0.0, 1.0, 0.0)
                .addMaid("ranged_weapon_range", observation -> observation.maid().rangedWeaponRange(),
                        1.0 / 64.0, 0.0, 0.0, 1.0, 0.0)
                .addMaid("ranged_weapon_cooldown", observation -> observation.maid().rangedWeaponCooldown(),
                        1.0 / 40.0, 0.0, 0.0, 1.0, 0.0)
                .addMaid("holding_shield", observation -> observation.maid().holdingShield() ? 1.0 : 0.0, 1.0, 0.0, 0.0, 1.0, 0.0)
                .addMaid("shield_raised", observation -> observation.maid().shieldRaised() ? 1.0 : 0.0, 1.0, 0.0, 0.0, 1.0, 0.0)
                .addMaid("shield_blocking", observation -> observation.maid().shieldBlocking() ? 1.0 : 0.0, 1.0, 0.0, 0.0, 1.0, 0.0)
                .addMaid("shield_durability_ratio", observation -> observation.maid().shieldDurabilityRatio(),
                        1.0, 0.0, 0.0, 1.0, 0.0)
                .addEntity("relative_x", value -> value.relativeX() / 64.0)
                .addEntity("relative_y", value -> value.relativeY() / 64.0)
                .addEntity("relative_z", value -> value.relativeZ() / 64.0)
                .addEntity("velocity_x", CombatObservation.EntityObservation::velocityX)
                .addEntity("velocity_y", CombatObservation.EntityObservation::velocityY)
                .addEntity("velocity_z", CombatObservation.EntityObservation::velocityZ)
                .addEntity("health_ratio", value -> value.maxHealth() <= 0.0f
                        ? 0.0 : value.health() / value.maxHealth())
                .addEntity("distance", value -> Math.sqrt(value.distanceSquared()) / 64.0)
                .addEntity("allied", value -> value.allied() ? 1.0 : 0.0)
                .addEntity("on_ground", value -> value.onGround() ? 1.0 : 0.0)
                .addEntity("line_of_sight", value -> value.lineOfSight() != null
                        && value.lineOfSight().clear() ? 1.0 : 0.0)
                .addEntity("ally_proximity", value -> value.allyProximity() / 8.0,
                        1.0, 0.0, 0.0, 1.0, 0.0)
                .addEntity("nearby_ally_count", value -> value.nearbyAllyCount() / 8.0,
                        1.0, 0.0, 0.0, 1.0, 0.0)
                .addEntity("mean_ally_distance", value -> value.meanAllyDistance() / 128.0,
                        1.0, 0.0, 0.0, 1.0, 1.0)
                .addEntity("ally_targeting_count", value -> value.allyTargetingCount() / 8.0,
                        1.0, 0.0, 0.0, 1.0, 0.0)
                .addTerrain("height_delta", value -> value.hasGround() ? value.heightDelta() / 16.0 : 0.0,
                        1.0, 0.0, -1.0, 1.0, 0.0)
                .addTerrain("has_ground", value -> value.hasGround() ? 1.0 : 0.0)
                .addTerrain("standable", value -> value.standable() ? 1.0 : 0.0)
                .addTerrain("feet_blocked", value -> value.feetBlocked() ? 1.0 : 0.0)
                .addTerrain("head_blocked", value -> value.headBlocked() ? 1.0 : 0.0)
                .addTerrain("body_blocked", value -> value.bodyBlocked() ? 1.0 : 0.0)
                .addTerrain("water", value -> value.water() ? 1.0 : 0.0)
                .addTerrain("lava", value -> value.lava() ? 1.0 : 0.0)
                .addTerrain("hostile_exposure", TerrainObservation.Cell::hostileExposure)
                .build();
    }

    public static final class Builder {
        private final int version;
        private int maxEntities = 32;
        private int terrainRadius = 8;
        private final List<FeatureDefinition> features = new ArrayList<>();

        private Builder(int version) {
            if (version < 1) throw new IllegalArgumentException("version must be positive");
            this.version = version;
        }

        public Builder maxEntities(int value) {
            if (value < 1 || value > 256) throw new IllegalArgumentException("maxEntities must be 1..256");
            maxEntities = value;
            return this;
        }

        public Builder terrainRadius(int value) {
            if (value < 0 || value > 16) throw new IllegalArgumentException("terrainRadius must be 0..16");
            terrainRadius = value;
            return this;
        }

        public Builder addMaid(String name, ToDoubleFunction<CombatObservation> extractor,
                               double scale, double offset, double minimum, double maximum,
                               double defaultValue) {
            return add(Group.MAID, name,
                    (observation, x, z, index) -> extractor.applyAsDouble(observation),
                    scale, offset, minimum, maximum, defaultValue);
        }

        public Builder addEntity(String name, ToDoubleFunction<CombatObservation.EntityObservation> extractor) {
            return addEntity(name, extractor, 1.0, 0.0, -1.0, 1.0, 0.0);
        }

        public Builder addEntity(String name, ToDoubleFunction<CombatObservation.EntityObservation> extractor,
                                 double scale, double offset, double minimum, double maximum,
                                 double defaultValue) {
            return add(Group.ENTITY, name, (observation, x, z, index) -> {
                if (index >= observation.nearbyEntities().size()) return defaultValue;
                return extractor.applyAsDouble(observation.nearbyEntities().get(index));
            }, scale, offset, minimum, maximum, defaultValue);
        }

        public Builder addTerrain(String name, ToDoubleFunction<TerrainObservation.Cell> extractor) {
            return addTerrain(name, extractor, 1.0, 0.0, 0.0, 1.0, 0.0);
        }

        public Builder addTerrain(String name, ToDoubleFunction<TerrainObservation.Cell> extractor,
                                  double scale, double offset, double minimum, double maximum,
                                  double defaultValue) {
            return add(Group.TERRAIN, name, (observation, x, z, index) -> {
                if (Math.abs(x) > observation.terrain().radius()
                        || Math.abs(z) > observation.terrain().radius()) return defaultValue;
                TerrainObservation.Cell cell = observation.terrain().cellAt(x, z);
                return cell == null ? defaultValue : extractor.applyAsDouble(cell);
            }, scale, offset, minimum, maximum, defaultValue);
        }

        private Builder add(Group group, String name, FeatureExtractor extractor,
                            double scale, double offset, double minimum, double maximum,
                            double defaultValue) {
            if (features.stream().anyMatch(feature ->
                    feature.group() == group && feature.name().equals(name))) {
                throw new IllegalArgumentException("Duplicate " + group + " feature: " + name);
            }
            features.add(new FeatureDefinition(
                    name, group, scale, offset, minimum, maximum, defaultValue, extractor
            ));
            return this;
        }

        public CombatFeatureSchema build() {
            if (features.isEmpty()) throw new IllegalStateException("At least one feature must be registered");
            return new CombatFeatureSchema(this);
        }
    }
}
