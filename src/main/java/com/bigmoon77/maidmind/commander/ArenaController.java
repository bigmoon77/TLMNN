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
import net.minecraft.world.item.Item;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.level.Level;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;
import net.minecraftforge.registries.ForgeRegistries;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;
import java.util.List;
import java.util.UUID;

/**
 * Episode loops for enclosed commander arenas. Each arena owns a scoped
 * RuleCommander (see CommanderScope): the AI stays generic, the arena hands
 * it a scope so its commander sees only combatants registered by UUID at
 * spawn, never box/range scans of nearby entities. When all registered enemies
 * (or all registered maids) die, the combatants are discarded and a fresh
 * episode respawns — maids re-initialized, enemies resupplied. On restore and
 * episode reset, unregistered maids/enemies left inside the arena box are
 * discarded, without touching anything outside the box.
 */
public final class ArenaController {
    public static final ArenaController INSTANCE = new ArenaController();
    public static final int HALF = 40;
    /** Arena wall/ceiling height above the floor; flying mobs cannot jump over it. */
    public static final int WALL_HEIGHT = 60;
    private static final long MIN_EPISODE_TICKS = 100;
    private static final long RESET_DELAY_TICKS = 60;
    /** Full ammo stacks given per required ammo item for an arena arm weapon. */
    private static final int ARM_AMMO_STACKS = 4;

    private final List<Arena> arenas = new ArrayList<>();
    /**
     * Reference counts for forced arena chunks per dimension. Adjacent row
     * arenas can share a boundary chunk, so a chunk is only unforced when no
     * active arena still owns it.
     */
    private final Map<ResourceKey<Level>, Map<Long, Integer>> forcedChunkRefs = new HashMap<>();
    private int nextArenaId = 1;
    private boolean restored;
    private static final java.nio.file.Path SAVE_FILE =
            java.nio.file.Path.of("commander_arenas.json");

    private ArenaController() {}

    public boolean isActive() { return !arenas.isEmpty(); }
    public int arenaCount() { return arenas.size(); }
    public int episode() { return arenas.stream().mapToInt(a -> a.episode).sum(); }

    public Arena start(ServerLevel level, BlockPos center, ResourceLocation enemyTypeId,
                       int enemyCount, int maidCount) {
        return start(level, center, enemyTypeId, enemyCount, maidCount, null);
    }

    /**
     * Start an arena with an optional fixed ranged arm weapon for its maids.
     * {@code armWeaponId} is null for the legacy bow arm; otherwise the weapon
     * item id is stored in the arena definition and restored with it.
     */
    public Arena start(ServerLevel level, BlockPos center, ResourceLocation enemyTypeId,
                       int enemyCount, int maidCount, ResourceLocation armWeaponId) {
        // Re-creating an arena at the same center replaces the old one.
        List<Arena> replaced = new ArrayList<>();
        arenas.removeIf(a -> {
            if (a.dimension.equals(level.dimension()) && a.center.equals(center)) {
                replaced.add(a);
                return true;
            }
            return false;
        });
        Arena arena = new Arena("arena-" + (nextArenaId++), level.dimension(), center,
                enemyTypeId, enemyCount, maidCount, armWeaponId);
        arenas.add(arena);
        // Force-load the arena footprint before spawning combatants. Keep the
        // replacement's chunks loaded until after the new arena has claimed
        // its own references.
        arena.forceLoadChunks(level);
        arena.resetEpisode(level, "start");
        for (Arena old : replaced) {
            old.commander.setEnabled(false);
            old.releaseChunks(level);
        }
        save();
        return arena;
    }

    public void stop() {
        MinecraftServer server = net.minecraftforge.server.ServerLifecycleHooks.getCurrentServer();
        for (Arena arena : arenas) {
            arena.commander.setEnabled(false);
            ServerLevel level = server == null ? null : server.getLevel(arena.dimension);
            if (level != null) {
                arena.releaseChunks(level);
            }
        }
        arenas.clear();
        forcedChunkRefs.clear();
        save();
        CommanderOutcomeStats.INSTANCE.onArenasStopped();
    }

    /** auto on/off from debug commands drives every arena's commander. */
    public void setCommandersEnabled(boolean enabled) {
        for (Arena arena : arenas) arena.commander.setEnabled(enabled);
        save();
    }

    /** Persist arena definitions so a server restart restores the loops. */
    private void save() {
        StringBuilder json = new StringBuilder("{\"nextArenaId\":").append(nextArenaId)
                .append(",\"arenas\":[");
        for (int i = 0; i < arenas.size(); i++) {
            Arena a = arenas.get(i);
            if (i > 0) json.append(',');
            json.append("{\"id\":\"").append(a.id).append("\"")
                    .append(",\"dimension\":\"").append(a.dimension.location()).append("\"")
                    .append(",\"center\":[").append(a.center.getX()).append(',')
                    .append(a.center.getY()).append(',').append(a.center.getZ()).append(']')
                    .append(",\"enemyType\":\"").append(a.enemyTypeId).append("\"")
                    .append(",\"enemyCount\":").append(a.enemyCount)
                    .append(",\"maidCount\":").append(a.maidCount)
                    .append(",\"weapon\":")
                    .append(a.armWeaponId == null ? "null"
                            : "\"" + a.armWeaponId + "\"")
                    .append(",\"episode\":").append(a.episode)
                    .append(",\"commanderEnabled\":").append(a.commander.isEnabled())
                    .append('}');
        }
        json.append("]}");
        try {
            java.nio.file.Files.writeString(SAVE_FILE, json.toString());
        } catch (java.io.IOException e) {
            MaidMind.LOGGER.warn("[Arena] failed to save arena definitions", e);
        }
    }

    /** Restore saved arenas once, on the first server tick after startup. */
    private void restore(MinecraftServer server) {
        restored = true;
        if (!java.nio.file.Files.exists(SAVE_FILE)) return;
        try {
            String text = java.nio.file.Files.readString(SAVE_FILE);
            var root = com.google.gson.JsonParser.parseString(text).getAsJsonObject();
            nextArenaId = root.has("nextArenaId") ? root.get("nextArenaId").getAsInt() : 1;
            for (var element : root.getAsJsonArray("arenas")) {
                var obj = element.getAsJsonObject();
                ResourceKey<Level> dimension = ResourceKey.create(
                        net.minecraft.core.registries.Registries.DIMENSION,
                        new ResourceLocation(obj.get("dimension").getAsString()));
                ServerLevel level = server.getLevel(dimension);
                if (level == null) continue;
                var c = obj.getAsJsonArray("center");
                BlockPos center = new BlockPos(c.get(0).getAsInt(),
                        c.get(1).getAsInt(), c.get(2).getAsInt());
                ResourceLocation armWeaponId = null;
                if (obj.has("weapon") && !obj.get("weapon").isJsonNull()) {
                    String weaponText = obj.get("weapon").getAsString();
                    armWeaponId = ResourceLocation.tryParse(weaponText);
                    if (armWeaponId == null) {
                        MaidMind.LOGGER.warn("[Arena] ignoring invalid saved weapon id: {}", weaponText);
                    }
                }
                Arena arena = new Arena(obj.get("id").getAsString(), dimension, center,
                        new ResourceLocation(obj.get("enemyType").getAsString()),
                        obj.get("enemyCount").getAsInt(),
                        obj.get("maidCount").getAsInt(), armWeaponId);
                arena.episode = obj.has("episode") ? obj.get("episode").getAsInt() : 0;
                arenas.add(arena);
                arena.forceLoadChunks(level);
                arena.resetEpisode(level, "restore");
                if (obj.has("commanderEnabled") && obj.get("commanderEnabled").getAsBoolean()) {
                    arena.commander.setEnabled(true);
                }
                MaidMind.LOGGER.info("[Arena {}] restored center={} enemy={}x{} weapon={} episode={}",
                        arena.id, center, arena.enemyTypeId, arena.enemyCount,
                        arena.armWeaponId == null ? "bow" : arena.armWeaponId, arena.episode);
            }
        } catch (Exception e) {
            MaidMind.LOGGER.warn("[Arena] failed to restore arena definitions", e);
        }
    }

    /**
     * True while the maid is a registered combatant of a running arena
     * episode loop (membership is checked by UUID, not position).
     *
     * <p>Arena commanders are scoped {@link RuleCommander} instances, so the
     * global {@code RuleCommander.INSTANCE}/{@code NeuralCommander.INSTANCE}
     * enabled flags stay false during arena runs. Maids also have no order
     * during the up-to-40-tick window between an episode respawn and the next
     * commander decision, and their order becomes terminal when a target dies
     * or a move completes. Checking registered arena membership instead of
     * order state keeps teleport suppression continuous across those gaps.</p>
     */
    public boolean isUnderArenaControl(EntityMaid maid) {
        if (maid == null || maid.level().isClientSide) return false;
        for (Arena arena : arenas) {
            if (arena.ownsMaid(maid)) return true;
        }
        return false;
    }

    /**
     * True when {@code target} may be targeted for a commander order on
     * {@code maid}. For an arena-registered maid only that arena's registered
     * enemies qualify; global maids are unrestricted.
     */
    public boolean isRegisteredTargetFor(EntityMaid maid, Entity target) {
        if (maid == null || target == null) return false;
        boolean arenaOwned = false;
        for (Arena arena : arenas) {
            if (!arena.ownsMaid(maid)) continue;
            arenaOwned = true;
            if (arena.enemyIds.contains(target.getUUID())) return true;
        }
        return !arenaOwned;
    }

    /** True when the UUID is registered to any running arena. */
    private boolean isRegisteredCombatant(UUID id) {
        for (Arena arena : arenas) {
            if (arena.memberIds.contains(id)) return true;
        }
        return false;
    }

    /** True when {@code entity} is a live registered enemy of a running arena. */
    public boolean isRegisteredArenaEnemy(Entity entity) {
        if (entity == null || entity.level().isClientSide) return false;
        UUID id = entity.getUUID();
        for (Arena arena : arenas) {
            if (arena.enemyIds.contains(id)
                    && arena.dimension.equals(entity.level().dimension())) return true;
        }
        return false;
    }

    /** Fixed ranged arm weapon id for this maid's arena, or null when unset/not arena-owned. */
    public ResourceLocation arenaArmWeaponId(EntityMaid maid) {
        if (maid == null || maid.level().isClientSide) return null;
        for (Arena arena : arenas) {
            if (arena.ownsMaid(maid)) return arena.armWeaponId;
        }
        return null;
    }

    /** True when the maid belongs to an arena configured with an explicit ranged arm weapon. */
    public boolean hasArenaArmWeapon(EntityMaid maid) {
        return arenaArmWeaponId(maid) != null;
    }

    /** Arena id owning this maid, or null when she is not an arena combatant. */
    public String arenaIdFor(EntityMaid maid) {
        if (maid == null || maid.level().isClientSide) return null;
        for (Arena arena : arenas) {
            if (arena.ownsMaid(maid)) return arena.id;
        }
        return null;
    }

    /**
     * Live registered enemies of the arena owning {@code maid}; empty when she
     * is not an arena combatant (global play is never mixed into arena stats).
     */
    public List<LivingEntity> registeredEnemiesFor(EntityMaid maid) {
        if (maid == null || maid.level().isClientSide
                || !(maid.level() instanceof ServerLevel level)) return List.of();
        for (Arena arena : arenas) {
            if (!arena.ownsMaid(maid)) continue;
            List<LivingEntity> enemies = new ArrayList<>();
            for (UUID id : arena.enemyIds) {
                Entity entity = level.getEntity(id);
                if (entity instanceof LivingEntity living && living.isAlive()
                        && !living.isRemoved()) {
                    enemies.add(living);
                }
            }
            return enemies;
        }
        return List.of();
    }

    public void tick(MinecraftServer server) {
        if (!restored) restore(server);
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
        private final ResourceLocation armWeaponId;
        private final RuleCommander commander;
        private final Set<UUID> maidIds = new HashSet<>();
        private final Set<UUID> enemyIds = new HashSet<>();
        private final Set<UUID> memberIds = new HashSet<>();
        private final Set<net.minecraft.world.level.ChunkPos> forcedChunks = new HashSet<>();
        private int episode;
        private int lastSpawnedEnemies;
        private long episodeStartTick;
        private long resetAtTick = -1;

        private Arena(String id, ResourceKey<Level> dimension, BlockPos center,
                      ResourceLocation enemyTypeId, int enemyCount, int maidCount,
                      ResourceLocation armWeaponId) {
            this.id = id;
            this.dimension = dimension;
            this.center = center;
            this.enemyTypeId = enemyTypeId;
            this.enemyCount = enemyCount;
            this.maidCount = maidCount;
            this.armWeaponId = armWeaponId;
            this.commander = new RuleCommander(new CommanderScope(id, dimension, arenaBox(), memberIds));
        }

        public String id() { return id; }
        public int episode() { return episode; }
        /** Registered enemies actually spawned by the most recent episode reset. */
        public int spawnedEnemies() { return lastSpawnedEnemies; }

        private AABB arenaBox() {
            return new AABB(center).inflate(HALF + 2, WALL_HEIGHT + 2, HALF + 2);
        }

        /**
         * Keep every chunk covering the arena footprint force-loaded and
         * entity-ticking for the lifetime of this arena. Bounded to at most
         * 6x6 chunks around the 81x81 footprint; overlapping requests between
         * row arenas are reference-counted by the controller.
         */
        private void forceLoadChunks(ServerLevel level) {
            int minChunkX = (center.getX() - HALF) >> 4;
            int maxChunkX = (center.getX() + HALF) >> 4;
            int minChunkZ = (center.getZ() - HALF) >> 4;
            int maxChunkZ = (center.getZ() + HALF) >> 4;
            Map<Long, Integer> refs = forcedChunkRefs.computeIfAbsent(
                    level.dimension(), ignored -> new HashMap<>());
            int added = 0;
            for (int chunkX = minChunkX; chunkX <= maxChunkX; chunkX++) {
                for (int chunkZ = minChunkZ; chunkZ <= maxChunkZ; chunkZ++) {
                    net.minecraft.world.level.ChunkPos chunkPos =
                            new net.minecraft.world.level.ChunkPos(chunkX, chunkZ);
                    if (!forcedChunks.add(chunkPos)) continue;
                    long key = chunkPos.toLong();
                    int previous = refs.getOrDefault(key, 0);
                    refs.put(key, previous + 1);
                    if (previous == 0) {
                        level.setChunkForced(chunkX, chunkZ, true);
                        added++;
                    }
                    // Also load chunks that were already present in saved forced data.
                    level.getChunk(chunkX, chunkZ);
                }
            }
            MaidMind.LOGGER.info(
                    "[Arena {}] force-loaded {} chunks x={}..{} z={}..{} (newly forced={})",
                    id, forcedChunks.size(), minChunkX, maxChunkX, minChunkZ, maxChunkZ, added);
        }

        /** Release this arena's chunk references, unforcing chunks no arena still needs. */
        private void releaseChunks(ServerLevel level) {
            Map<Long, Integer> refs = forcedChunkRefs.get(level.dimension());
            if (refs == null) {
                forcedChunks.clear();
                return;
            }
            int released = 0;
            for (net.minecraft.world.level.ChunkPos chunkPos : forcedChunks) {
                long key = chunkPos.toLong();
                Integer count = refs.get(key);
                if (count == null) continue;
                if (count <= 1) {
                    refs.remove(key);
                    level.setChunkForced(chunkPos.x, chunkPos.z, false);
                } else {
                    refs.put(key, count - 1);
                }
                released++;
            }
            forcedChunks.clear();
            if (refs.isEmpty()) forcedChunkRefs.remove(level.dimension());
            MaidMind.LOGGER.info("[Arena {}] released {} chunk references", id, released);
        }

        /** Arena membership for control and teleport suppression, by UUID registration. */
        private boolean ownsMaid(EntityMaid maid) {
            return maid.level().dimension().equals(dimension)
                    && maidIds.contains(maid.getUUID());
        }

        private void tick(MinecraftServer server) {
            ServerLevel level = server.getLevel(dimension);
            if (level == null) return;
            long now = level.getGameTime();
            if (now % 20 == 0) {
                // Force-loaded chunks can surface legacy unloaded combatants a
                // tick or two after an episode reset; keep the arena clean.
                discardUnregisteredCombatants(level, arenaBox());
            }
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
                // Outcome statistics: one episode summary line plus a snapshot refresh.
                CommanderOutcomeStats.INSTANCE.onEpisodeEnd(id, episode, enemyTypeId.toString(),
                        enemyCount, (int) maids, aliveMaidHealth(level),
                        now - episodeStartTick, enemies == 0 && maids > 0);
                resetAtTick = now + RESET_DELAY_TICKS;
            }
        }

        /** Discard maids/enemies inside the arena box that no running arena owns. */
        private void discardUnregisteredCombatants(ServerLevel level, AABB box) {
            level.getEntitiesOfClass(EntityMaid.class, box,
                    m -> !isRegisteredCombatant(m.getUUID())).forEach(Entity::discard);
            level.getEntitiesOfClass(LivingEntity.class, box,
                    e -> isEnemy(e) && !isRegisteredCombatant(e.getUUID()))
                    .forEach(Entity::discard);
        }

        /** Summed current health of the registered maids still alive in this arena. */
        private double aliveMaidHealth(ServerLevel level) {
            double health = 0.0;
            for (UUID id : maidIds) {
                Entity entity = level.getEntity(id);
                if (entity instanceof EntityMaid maid && maid.isAlive() && !maid.isRemoved()) {
                    health += maid.getHealth();
                }
            }
            return health;
        }

        private void resetEpisode(ServerLevel level, String reason) {
            episode++;
            episodeStartTick = level.getGameTime();
            CommanderOutcomeStats.INSTANCE.onEpisodeStart(id, episode);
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
            // Remove unregistered maids/enemies left inside this box from
            // earlier sessions (or otherwise unregistered). Entities registered
            // to another running arena and anything outside the box are untouched.
            discardUnregisteredCombatants(level, box);
            double spawnOffset = HALF * 0.625;
            double spawnSpacing = 3.5 * (HALF / 20.0);
            for (int i = 0; i < maidCount; i++) {
                EntityMaid maid = spawnMaid(level, new Vec3(center.getX() - spawnOffset, floorY + 1,
                        center.getZ() + (i - (maidCount - 1) / 2.0) * spawnSpacing), armWeaponId);
                if (maid != null) {
                    maidIds.add(maid.getUUID());
                    memberIds.add(maid.getUUID());
                }
            }
            EntityType<?> enemyType = ForgeRegistries.ENTITY_TYPES.getValue(enemyTypeId);
            int spawned = 0;
            if (enemyType != null) {
                for (int i = 0; i < enemyCount; i++) {
                    try {
                        Entity enemy = enemyType.create(level);
                        if (enemy == null) continue;
                        enemy.setPos(center.getX() + spawnOffset, floorY + 1,
                                center.getZ() + (i - (enemyCount - 1) / 2.0) * spawnSpacing);
                        if (enemy instanceof Mob mob) mob.setPersistenceRequired();
                        level.addFreshEntity(enemy);
                        enemyIds.add(enemy.getUUID());
                        memberIds.add(enemy.getUUID());
                        spawned++;
                    } catch (RuntimeException e) {
                        MaidMind.LOGGER.warn("[Arena {}] enemy spawn failed for {} ({}/{})",
                                id, enemyTypeId, i + 1, enemyCount, e);
                    }
                }
            }
            lastSpawnedEnemies = spawned;
            MaidMind.LOGGER.info("[Arena {}] episode {} started reason={} maids={} enemies={} type={} weapon={}",
                    id, episode, reason, maidCount, spawned, enemyTypeId,
                    armWeaponId == null ? "bow" : armWeaponId);
        }
    }

    private static boolean isEnemy(LivingEntity e) {
        return e instanceof Enemy || e.getType().getCategory() == MobCategory.MONSTER;
    }

    /** Fresh commander maid: fixed owner, home mode, sword/shield/bow/arrows/food. */
    public static EntityMaid spawnMaid(ServerLevel level, Vec3 pos) {
        return spawnMaid(level, pos, null);
    }

    /**
     * Fresh commander maid with an optional arena ranged arm weapon. When an
     * arm weapon is set it replaces the default bow in inventory slot 0 and
     * the maid also receives generous ammo stacks for that weapon.
     */
    public static EntityMaid spawnMaid(ServerLevel level, Vec3 pos, ResourceLocation armWeaponId) {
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
        Item armWeapon = armWeaponId == null ? null : ForgeRegistries.ITEMS.getValue(armWeaponId);
        if (armWeapon != null) {
            ItemStack weaponStack = new ItemStack(armWeapon);
            var inv = maid.getMaidInv();
            inv.insertItem(0, weaponStack, false);
            int slot = 1;
            int lastReserved = Math.max(1, inv.getSlots() - 1);
            List<Item> ammoItems = TfGunSupport.ammoItemsFor(weaponStack);
            for (Item ammo : ammoItems) {
                for (int stackIndex = 0; stackIndex < ARM_AMMO_STACKS && slot < lastReserved;
                     stackIndex++) {
                    int count = Math.max(1, Math.min(64, ammo.getMaxStackSize()));
                    inv.insertItem(slot++, new ItemStack(ammo, count), false);
                }
            }
            inv.insertItem(lastReserved, new ItemStack(Items.GOLDEN_APPLE, 4), false);
        } else {
            if (armWeaponId != null) {
                MaidMind.LOGGER.warn("[Arena] unknown arm weapon id {}, falling back to bow",
                        armWeaponId);
            }
            maid.getMaidInv().insertItem(0, new ItemStack(Items.BOW), false);
            maid.getMaidInv().insertItem(1, new ItemStack(Items.ARROW, 64), false);
            maid.getMaidInv().insertItem(2, new ItemStack(Items.GOLDEN_APPLE, 4), false);
        }
        level.addFreshEntity(maid);
        MaidWorldData.get(level).addInfo(maid);
        return maid;
    }
}
