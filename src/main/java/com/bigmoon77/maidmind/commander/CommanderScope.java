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
 * and wanderers that physically enter the box never leak into decisions.
 * A null scope means global. When memberIds is non-empty it is the
 * authority; the box is only a scan bound.
 */
public record CommanderScope(String id, ResourceKey<Level> dimension, AABB box,
                             Set<UUID> memberIds) {
    public CommanderScope(String id, ResourceKey<Level> dimension, AABB box) {
        this(id, dimension, box, Set.of());
    }
    public boolean contains(ServerLevel level, Entity entity) {
        if (!level.dimension().equals(dimension)) return false;
        if (!memberIds.isEmpty()) return memberIds.contains(entity.getUUID());
        return box.contains(entity.position());
    }
    public boolean appliesTo(ServerLevel level) {
        return level.dimension().equals(dimension);
    }
}
