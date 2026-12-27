package com.bigmoon77.maidmind.commander;

import net.minecraft.resources.ResourceKey;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.level.Level;
import net.minecraft.world.phys.AABB;

import java.util.Set;
import java.util.UUID;

/**
 * Observation scope handed to a commander instance. The commander AI itself
 * stays generic; an arena passes a scope so its commander only sees the
 * combatants registered at spawn — outside hostiles, neighbouring arenas,
 * leftover combatants from before a restart, and wanderers that physically
 * enter the box never leak into decisions. A null scope means global. For a
 * non-null scope, memberIds is the authority: only registered UUIDs are
 * visible, even when the set is empty; the box only bounds the terrain cell
 * grid.
 */
public record CommanderScope(String id, ResourceKey<Level> dimension, AABB box,
                             Set<UUID> memberIds) {
    public CommanderScope(String id, ResourceKey<Level> dimension, AABB box) {
        this(id, dimension, box, Set.of());
    }
    public boolean contains(ServerLevel level, Entity entity) {
        return level.dimension().equals(dimension) && memberIds.contains(entity.getUUID());
    }
    public boolean appliesTo(ServerLevel level) {
        return level.dimension().equals(dimension);
    }
}
