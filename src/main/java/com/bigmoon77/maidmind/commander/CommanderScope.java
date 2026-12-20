package com.bigmoon77.maidmind.commander;

import net.minecraft.resources.ResourceKey;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.level.Level;
import net.minecraft.world.phys.AABB;

/**
 * Observation scope handed to a commander instance. The commander AI itself
 * stays generic; an arena passes a scope so its commander only sees maids
 * and enemies inside the arena box — outside hostiles and neighbouring
 * arenas never leak into its decisions. A null scope means global.
 */
public record CommanderScope(String id, ResourceKey<Level> dimension, AABB box) {
    public boolean contains(ServerLevel level, Entity entity) {
        return level.dimension().equals(dimension) && box.contains(entity.position());
    }
    public boolean appliesTo(ServerLevel level) {
        return level.dimension().equals(dimension);
    }
}
