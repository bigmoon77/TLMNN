package com.bigmoon77.maidmind.integration.tlm;

import com.github.tartaricacid.touhoulittlemaid.entity.passive.EntityMaid;
import com.bigmoon77.maidmind.config.MaidMindConfig;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.monster.Enemy;
import net.minecraft.world.phys.AABB;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.UUID;

/**
 * Immutable combat input captured on the logical server thread.
 *
 * The observation contains only copied values and immutable observation
 * records. It can be passed to a background policy without retaining live
 * Minecraft entities or world objects.
 */
public record CombatObservation(
        long gameTime,
        MaidSnapshot maid,
        List<EntityObservation> nearbyEntities,
        TerrainObservation terrain
) {
    public static final int DEFAULT_ENTITY_RADIUS = 64;
    public static final int MAX_ENTITY_RADIUS = 128;
    public static final int MAX_OBSERVED_ENTITIES = 32;

    public CombatObservation {
        nearbyEntities = List.copyOf(nearbyEntities);
    }

    /**
     * Captures the maid, nearby living entities, terrain, and block visibility.
     *
     * All world access performed by this method must remain on the logical
     * server thread. The resulting value can be consumed asynchronously.
     */
    public static CombatObservation capture(EntityMaid maid) {
        return capture(maid, DEFAULT_ENTITY_RADIUS);
    }

    /**
     * Captures combat inputs using the requested three-dimensional entity radius.
     */
    public static CombatObservation capture(EntityMaid maid, int entityRadius) {
        if (entityRadius < 1 || entityRadius > MAX_ENTITY_RADIUS) {
            throw new IllegalArgumentException(
                    "entityRadius must be between 1 and " + MAX_ENTITY_RADIUS
            );
        }

        List<LivingEntity> candidates = new ArrayList<>();
        LivingEntity owner = maid.getOwner();
        if (owner != null && owner.isAlive() && !owner.isRemoved()
                && owner.level() == maid.level()) {
            candidates.add(owner);
        }

        double radiusSquared = (double) entityRadius * entityRadius;
        AABB searchBounds = maid.getBoundingBox().inflate(entityRadius);
        List<EntityMaid> nearbyMaids = maid.level().getEntitiesOfClass(
                EntityMaid.class,
                searchBounds,
                candidate -> candidate != maid && candidate.isAlive()
                        && !candidate.isRemoved()
                        && maid.distanceToSqr(candidate) <= radiusSquared
        );
        for (LivingEntity target : maid.level().getEntitiesOfClass(
                LivingEntity.class,
                searchBounds,
                candidate -> candidate != maid
                        && candidate.isAlive()
                        && (owner == null || !candidate.getUUID().equals(owner.getUUID()))
                        && maid.distanceToSqr(candidate) <= radiusSquared
        )) {
            candidates.add(target);
        }

        candidates.sort(Comparator
                .comparingDouble((LivingEntity entity) -> maid.distanceToSqr(entity))
                .thenComparing(LivingEntity::getUUID));

        List<EntityObservation> entities = candidates.stream()
                .limit(MAX_OBSERVED_ENTITIES)
                .map(target -> captureEntity(maid, target, target == owner, nearbyMaids))
                .toList();
        double coverRadiusSquared = Math.pow(
                MaidMindConfig.COMBAT_COVER_HOSTILE_RADIUS.get(), 2.0
        );
        List<LivingEntity> coverHostiles = candidates.stream()
                .filter(target -> target instanceof Enemy && !maid.isAlliedTo(target))
                .filter(target -> maid.distanceToSqr(target) <= coverRadiusSquared)
                .limit(MaidMindConfig.COMBAT_COVER_MAX_HOSTILES.get())
                .toList();

        return new CombatObservation(
                maid.level().getGameTime(),
                MaidSnapshot.capture(maid),
                entities,
                TerrainObservation.capture(maid, coverHostiles)
        );
    }

    /**
     * Value-only information about one living entity near the maid.
     *
     * Relative position and velocity are expressed in world-axis coordinates.
     * Every maid and the owner are treated as allied, including maids owned
     * by other players. Hostility is tracked separately through the Enemy
     * marker interface.
     */
    private static EntityObservation captureEntity(
            EntityMaid maid,
            LivingEntity target,
            boolean owner,
            List<EntityMaid> nearbyMaids
    ) {
        boolean alliedMaid = target instanceof EntityMaid;
        double allyProximity = 0.0;
        double totalAllyDistance = 0.0;
        int nearbyAllyCount = 0;
        for (EntityMaid ally : nearbyMaids) {
            double allyDistance = Math.sqrt(ally.distanceToSqr(target));
            totalAllyDistance += allyDistance;
            allyProximity += Math.exp(-allyDistance / 16.0);
            if (allyDistance <= 16.0) {
                nearbyAllyCount++;
            }
        }
        double meanAllyDistance = nearbyMaids.isEmpty()
                ? 128.0 : totalAllyDistance / nearbyMaids.size();
        int allyTargetingCount = target instanceof net.minecraft.world.entity.monster.Enemy
                ? UnifiedCombatSequenceExecutor.INSTANCE.getTargetingMaidCount(
                        target.getUUID(), maid.getUUID()
                )
                : 0;
        return new EntityObservation(
                target.getUUID(),
                BuiltInRegistries.ENTITY_TYPE.getKey(target.getType()),
                target.getX() - maid.getX(),
                target.getY() - maid.getY(),
                target.getZ() - maid.getZ(),
                target.getDeltaMovement().x,
                target.getDeltaMovement().y,
                target.getDeltaMovement().z,
                target.getHealth(),
                target.getMaxHealth(),
                maid.distanceToSqr(target),
                owner || alliedMaid || maid.isAlliedTo(target),
                target.onGround(),
                owner ? null : LineOfSightObservation.capture(maid, target),
                owner,
                alliedMaid,
                !owner && !alliedMaid
                        && target instanceof net.minecraft.world.entity.monster.Enemy,
                allyProximity,
                nearbyAllyCount,
                meanAllyDistance,
                allyTargetingCount
        );
    }

    public record EntityObservation(
            UUID uuid,
            ResourceLocation entityType,
            double relativeX,
            double relativeY,
            double relativeZ,
            double velocityX,
            double velocityY,
            double velocityZ,
            float health,
            float maxHealth,
            double distanceSquared,
            boolean allied,
            boolean onGround,
            LineOfSightObservation lineOfSight,
            boolean owner,
            boolean maid,
            boolean hostile,
            double allyProximity,
            int nearbyAllyCount,
            double meanAllyDistance,
            int allyTargetingCount
    ) {
    }
}
