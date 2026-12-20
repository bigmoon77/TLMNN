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

import java.util.ArrayList;
import java.util.HashSet;
import java.util.Set;
import java.util.List;
import java.util.UUID;

/**
 * Episode loops for enclosed commander arenas. Each arena owns a scoped
 * RuleCommander (see CommanderScope): the AI stays generic, the arena hands
 * it an observation box so outside hostiles and neighbouring arenas never
 * leak into decisions. When all enemies (or all maids) in an arena die, the
 * combatants are discarded and a fresh episode respawns — maids
 * re-initialized, enemies resupplied.
 */
public final class ArenaController {
    public static final ArenaController INSTANCE = new ArenaController();
    public static final int HALF = 20;
    private static final long MIN_EPISODE_TICKS = 100;
    private static final long RESET_DELAY_TICKS = 60;
    /**
     * Extra horizontal/vertical blocks around the arena box in which a maid
     * still counts as arena-owned. Maids can be knocked slightly outside the
     * glass walls, and teleport suppression must not lapse while they are
     * recovering back inside.
     */
    private static final double TELEPORT_GUARD_MARGIN = 32.0;

    private final List<Arena> arenas = new ArrayList<>();
    private int nextArenaId = 1;

    private ArenaController() {}

    public boolean isActive() { return !arenas.isEmpty(); }
    public int arenaCount() { return arenas.size(); }
    public int episode() { return arenas.stream().mapToInt(a -> a.episode).sum(); }

    public Arena start(ServerLevel level, BlockPos center, ResourceLocation enemyTypeId,
                       int enemyCount, int maidCount) {
        // Re-creating an arena at the same center replaces the old one.
        arenas.removeIf(a -> a.dimension.equals(level.dimension())
                && a.center.equals(center));
        Arena arena = new Arena("arena-" + (nextArenaId++), level.dimension(), center,
                enemyTypeId, enemyCount, maidCount);
        arenas.add(arena);
        arena.resetEpisode(level, "start");
        return arena;
    }

    public void stop() {
        for (Arena arena : arenas) arena.commander.setEnabled(false);
        arenas.clear();
    }

    /** auto on/off from debug commands drives every arena's commander. */
    public void setCommandersEnabled(boolean enabled) {
        for (Arena arena : arenas) arena.commander.setEnabled(enabled);
    }

    /**
     * True while the maid belongs to a running arena episode loop.
     *
     * <p>Arena commanders are scoped {@link RuleCommander} instances, so the
     * global {@code RuleCommander.INSTANCE}/{@code NeuralCommander.INSTANCE}
     * enabled flags stay false during arena runs. Maids also have no order
     * during the up-to-40-tick window between an episode respawn and the next
     * commander decision, and their order becomes terminal when a target dies
     * or a move completes. Checking arena membership instead of order state
     * keeps teleport suppression continuous across those gaps.</p>
     */
    public boolean isUnderArenaControl(EntityMaid maid) {
        if (maid == null || maid.level().isClientSide) return false;
        for (Arena arena : arenas) {
            if (arena.ownsForTeleportGuard(maid)) return true;
        }
        return false;
    }

    public void tick(MinecraftServer server) {
        for (Arena arena : List.copyOf(arenas)) {
            arena.commander.tick(server);
            arena.tick(server);
        }
    }

    public final class Arena {
        private final String id;
        private final ResourceKey<Level> dimension;
        private final BlockPos center;
        private final ResourceLocation enemyTypeId;
        private final int enemyCount;
        private final int maidCount;
        private final RuleCommander commander;
        private final Set<UUID> maidIds = new HashSet<>();
        private final Set<UUID> enemyIds = new HashSet<>();
        private final Set<UUID> memberIds = new HashSet<>();
        private int episode;
        private long episodeStartTick;
        private long resetAtTick = -1;

        private Arena(String id, ResourceKey<Level> dimension, BlockPos center,
                      ResourceLocation enemyTypeId, int enemyCount, int maidCount) {
            this.id = id;
            this.dimension = dimension;
            this.center = center;
            this.enemyTypeId = enemyTypeId;
            this.enemyCount = enemyCount;
            this.maidCount = maidCount;
            this.commander = new RuleCommander(new CommanderScope(id, dimension, arenaBox(), memberIds));
        }

        public String id() { return id; }
        public int episode() { return episode; }

        private AABB arenaBox() {
            return new AABB(center).inflate(HALF + 2, 8, HALF + 2);
        }

        /** Arena membership for teleport suppression, tolerant of knockback. */
        private boolean ownsForTeleportGuard(EntityMaid maid) {
            return maid.level().dimension().equals(dimension)
                    && arenaBox().inflate(TELEPORT_GUARD_MARGIN).contains(maid.position());
        }

        private void tick(MinecraftServer server) {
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
            // Maid tombstones never belong in the arena.
            level.getEntitiesOfClass(
                    com.github.tartaricacid.touhoulittlemaid.entity.item.EntityTombstone.class,
                    arenaBox()).forEach(Entity::discard);
            if (now % 20 != 0 || now - episodeStartTick < MIN_EPISODE_TICKS) return;
            long maids = maidIds.stream()
                    .map(level::getEntity)
                    .filter(e -> e != null && e.isAlive() && !e.isRemoved()).count();
            long enemies = enemyIds.stream()
                    .map(level::getEntity)
                    .filter(e -> e != null && e.isAlive() && !e.isRemoved()).count();
            if (enemies == 0 || maids == 0) {
                MaidMind.LOGGER.info("[Arena {}] episode {} ended maids={} enemies={} durationTicks={}",
                        id, episode, maids, enemies, now - episodeStartTick);
                resetAtTick = now + RESET_DELAY_TICKS;
            }
        }

        private void resetEpisode(ServerLevel level, String reason) {
            episode++;
            episodeStartTick = level.getGameTime();
            int floorY = center.getY() - 1;
            AABB box = arenaBox();
            for (UUID id : memberIds) {
                Entity e = level.getEntity(id);
                if (e != null) e.discard();
            }
            maidIds.clear();
            enemyIds.clear();
            memberIds.clear();
            level.getEntitiesOfClass(Arrow.class, box).forEach(Entity::discard);
            level.getEntitiesOfClass(
                    com.github.tartaricacid.touhoulittlemaid.entity.item.EntityTombstone.class,
                    box).forEach(Entity::discard);
            for (int i = 0; i < maidCount; i++) {
                EntityMaid maid = spawnMaid(level, new Vec3(center.getX() - 12.5, floorY + 1,
                        center.getZ() + (i - (maidCount - 1) / 2.0) * 3.5));
                if (maid != null) {
                    maidIds.add(maid.getUUID());
                    memberIds.add(maid.getUUID());
                }
            }
            EntityType<?> enemyType = ForgeRegistries.ENTITY_TYPES.getValue(enemyTypeId);
            int spawned = 0;
            if (enemyType != null) {
                for (int i = 0; i < enemyCount; i++) {
                    Entity enemy = enemyType.create(level);
                    if (enemy == null) continue;
                    enemy.setPos(center.getX() + 12.5, floorY + 1,
                            center.getZ() + (i - (enemyCount - 1) / 2.0) * 3.5);
                    if (enemy instanceof Mob mob) mob.setPersistenceRequired();
                    level.addFreshEntity(enemy);
                    enemyIds.add(enemy.getUUID());
                    memberIds.add(enemy.getUUID());
                    spawned++;
                }
            }
            MaidMind.LOGGER.info("[Arena {}] episode {} started reason={} maids={} enemies={} type={}",
                    id, episode, reason, maidCount, spawned, enemyTypeId);
        }
    }

    private static boolean isEnemy(LivingEntity e) {
        return e instanceof Enemy || e.getType().getCategory() == MobCategory.MONSTER;
    }

    /** Fresh commander maid: fixed owner, home mode, sword/shield/bow/arrows/food. */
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
