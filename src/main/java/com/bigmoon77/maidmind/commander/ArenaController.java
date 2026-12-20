package com.bigmoon77.maidmind.commander;

import com.bigmoon77.maidmind.MaidMind;
import com.github.tartaricacid.touhoulittlemaid.entity.passive.EntityMaid;
import com.github.tartaricacid.touhoulittlemaid.world.data.MaidWorldData;
import net.minecraft.core.BlockPos;
import net.minecraft.resources.ResourceKey;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.EquipmentSlot;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.entity.MobCategory;
import net.minecraft.world.entity.monster.Enemy;
import net.minecraft.world.entity.projectile.Arrow;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.level.Level;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;
import net.minecraftforge.registries.ForgeRegistries;

import java.util.UUID;

/**
 * Episode loop for the enclosed commander arena: when all enemies are dead
 * (or all maids are), discard the combatants and respawn a fresh episode —
 * maids re-initialized (full health, sword/shield/bow/arrows, west side),
 * enemies resupplied on the east side. This is the reset mechanism the
 * learning loop needs; without it one arena run is a single episode.
 */
public final class ArenaController {
    public static final ArenaController INSTANCE = new ArenaController();
    private static final int HALF = 10;
    private static final long MIN_EPISODE_TICKS = 100;
    private static final long RESET_DELAY_TICKS = 60;

    private boolean active;
    private ResourceKey<Level> dimension;
    private BlockPos center;
    private ResourceLocation enemyTypeId = new ResourceLocation("minecraft", "zombie");
    private int enemyCount = 2;
    private int maidCount = 3;
    private int episode;
    private long episodeStartTick;
    private long resetAtTick = -1;

    private ArenaController() {}

    public boolean isActive() { return active; }
    public int episode() { return episode; }

    public void start(ServerLevel level, BlockPos center, ResourceLocation enemyTypeId,
                      int enemyCount, int maidCount) {
        this.active = true;
        this.dimension = level.dimension();
        this.center = center;
        this.enemyTypeId = enemyTypeId;
        this.enemyCount = enemyCount;
        this.maidCount = maidCount;
        this.episode = 0;
        resetEpisode(level, "start");
    }

    public void stop() {
        active = false;
        resetAtTick = -1;
    }

    public void tick(MinecraftServer server) {
        if (!active || center == null) return;
        ServerLevel level = server.getLevel(dimension);
        if (level == null) return;
        long now = level.getGameTime();
        if (resetAtTick >= 0) {
            if (now >= resetAtTick) {
                resetAtTick = -1;
                resetEpisode(level, "episode-end");
            }
            return;
        }
        if (now % 20 != 0 || now - episodeStartTick < MIN_EPISODE_TICKS) return;
        AABB box = arenaBox();
        long maids = level.getEntitiesOfClass(EntityMaid.class, box,
                m -> m.isAlive() && !m.isRemoved()).size();
        long enemies = level.getEntitiesOfClass(LivingEntity.class, box,
                e -> isEnemy(e) && e.isAlive() && !e.isRemoved()).size();
        if (enemies == 0 || maids == 0) {
            MaidMind.LOGGER.info("[Arena] episode {} ended maids={} enemies={} durationTicks={}",
                    episode, maids, enemies, now - episodeStartTick);
            resetAtTick = now + RESET_DELAY_TICKS;
        }
    }

    private void resetEpisode(ServerLevel level, String reason) {
        episode++;
        episodeStartTick = level.getGameTime();
        int floorY = center.getY() - 1;
        AABB box = arenaBox();
        level.getEntitiesOfClass(EntityMaid.class, box).forEach(Entity::discard);
        level.getEntitiesOfClass(LivingEntity.class, box, ArenaController::isEnemy)
                .forEach(Entity::discard);
        level.getEntitiesOfClass(Arrow.class, box).forEach(Entity::discard);
        for (int i = 0; i < maidCount; i++) {
            spawnMaid(level, new Vec3(center.getX() - 5.5, floorY + 1,
                    center.getZ() + (i - (maidCount - 1) / 2.0) * 2.5));
        }
        EntityType<?> enemyType = ForgeRegistries.ENTITY_TYPES.getValue(enemyTypeId);
        int spawned = 0;
        if (enemyType != null) {
            for (int i = 0; i < enemyCount; i++) {
                Entity enemy = enemyType.create(level);
                if (enemy == null) continue;
                enemy.setPos(center.getX() + 5.5, floorY + 1,
                        center.getZ() + (i - (enemyCount - 1) / 2.0) * 2.5);
                if (enemy instanceof Mob mob) mob.setPersistenceRequired();
                level.addFreshEntity(enemy);
                spawned++;
            }
        }
        MaidMind.LOGGER.info("[Arena] episode {} started reason={} maids={} enemies={} type={}",
                episode, reason, maidCount, spawned, enemyTypeId);
    }

    private AABB arenaBox() {
        return new AABB(center).inflate(HALF + 2, 8, HALF + 2);
    }

    private static boolean isEnemy(LivingEntity e) {
        return e instanceof Enemy || e.getType().getCategory() == MobCategory.MONSTER;
    }

    /** Fresh commander maid: fixed owner, home mode, sword/shield/bow/arrows. */
    public static EntityMaid spawnMaid(ServerLevel level, Vec3 pos) {
        EntityType<?> type = ForgeRegistries.ENTITY_TYPES.getValue(
                new ResourceLocation("touhou_little_maid", "maid"));
        if (type == null) return null;
        EntityMaid maid = (EntityMaid) type.create(level);
        if (maid == null) return null;
        maid.setPos(pos.x, pos.y, pos.z);
        maid.setOwnerUUID(UUID.fromString("00000000-0000-0000-0000-000000000001"));
        maid.setHomeModeEnable(true);
        maid.setPersistenceRequired();
        maid.setItemSlot(EquipmentSlot.MAINHAND, new ItemStack(Items.IRON_SWORD));
        maid.setItemSlot(EquipmentSlot.OFFHAND, new ItemStack(Items.SHIELD));
        maid.getMaidInv().insertItem(0, new ItemStack(Items.BOW), false);
        maid.getMaidInv().insertItem(1, new ItemStack(Items.ARROW, 64), false);
        maid.getMaidInv().insertItem(2, new ItemStack(Items.GOLDEN_APPLE, 4), false);
        level.addFreshEntity(maid);
        MaidWorldData.get(level).addInfo(maid);
        return maid;
    }
}
