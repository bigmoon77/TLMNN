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
    /**
     * Single-item boxenergy ammo is given as individual copies across several
     * slots instead of only four singles.
     */
    private static final int BOXENERGY_COPIES = 16;
    /** Default ranged arm when no weapon argument is supplied. */
    public static final ResourceLocation DEFAULT_ARM_WEAPON =
            new ResourceLocation("resurrecttf", "beam_rifle");
    /** Default normal-bullet secondary carried alongside a beam primary. */
    public static final ResourceLocation DEFAULT_NORMAL_WEAPON =
            new ResourceLocation("resurrecttf", "ak47");
    /** Default TF melee weapon when the optional ResurrectTF jar is present. */
    public static final ResourceLocation DEFAULT_MELEE_WEAPON =
            new ResourceLocation("resurrecttf", "tempered_sword");
    /** TF bandage item stocked for the commander heal action. */
    public static final ResourceLocation DEFAULT_BANDAGE_ITEM =
            new ResourceLocation("resurrecttf", "vantage");
    /** Number of bandages stocked in each spawn/debug maid inventory. */
    private static final int BANDAGE_STACK_COUNT = 8;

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
            arena.neuralCommander.setEnabled(false);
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

    /** auto on/off from debug commands drives every arena's rule commander. */
    public void setCommandersEnabled(boolean enabled) {
        for (Arena arena : arenas) {
            if (enabled) arena.neuralCommander.setEnabled(false);
            arena.commander.setEnabled(enabled);
        }
        save();
    }

    /**
     * auto nn2: switch every arena's scoped commander to NN2. Returns false
     * (leaving all arenas on their previous commander) when weights fail to load.
     */
    public boolean setNeural2Enabled(boolean enabled) {
        if (!enabled) {
            for (Arena arena : arenas) arena.neuralCommander.setEnabled(false);
            save();
            return true;
        }
        boolean ok = true;
        for (Arena arena : arenas) {
            if (!arena.neuralCommander.setEnabled(true)) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            for (Arena arena : arenas) arena.neuralCommander.setEnabled(false);
            return false;
        }
        for (Arena arena : arenas) arena.commander.setEnabled(false);
        save();
        return true;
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
                    .append(",\"commanderEnabled\":").append(
                            a.commander.isEnabled() || a.neuralCommander.isEnabled())
                    .append(",\"commanderType\":\"")
                    .append(a.neuralCommander.isEnabled() ? "nn2" : "rule")
                    .append("\"}");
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
                    String commanderType = obj.has("commanderType")
                            ? obj.get("commanderType").getAsString() : "rule";
                    if ("nn2".equals(commanderType)) {
                        if (!arena.neuralCommander.setEnabled(true)) {
                            arena.commander.setEnabled(true);
                        }
                    } else {
                        arena.commander.setEnabled(true);
                    }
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
            arena.neuralCommander.tick(server);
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
        private final NeuralCommander2 neuralCommander;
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
            this.armWeaponId = resolveArmWeaponId(armWeaponId);
            CommanderScope arenaScope = new CommanderScope(id, dimension, arenaBox(), memberIds);
            this.commander = new RuleCommander(arenaScope);
            this.neuralCommander = new NeuralCommander2(arenaScope);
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
                    id, episode, reason, maidCount, spawned, enemyTypeId, armWeaponId);
        }
    }

    private static boolean isEnemy(LivingEntity e) {
        return e instanceof Enemy || e.getType().getCategory() == MobCategory.MONSTER;
    }

    /** Resolve an optional requested arm id to the default TF gun when omitted. */
    public static ResourceLocation resolveArmWeaponId(ResourceLocation requested) {
        if (requested != null) return requested;
        if (ForgeRegistries.ITEMS.getValue(DEFAULT_ARM_WEAPON) != null) {
            return DEFAULT_ARM_WEAPON;
        }
        return new ResourceLocation("minecraft", "bow");
    }

    /**
     * Secondary ranged weapon for a primary arm: the other damage-class
     * default. A beam primary carries the normal-bullet AK-47; any non-beam
     * primary (including an explicit bow) carries the beam rifle. Returns null
     * when that secondary item is not registered (for example without the
     * optional ResurrectTF jar).
     */
    public static ResourceLocation resolveSecondaryWeaponId(ResourceLocation primaryArmId) {
        ResourceLocation primary = resolveArmWeaponId(primaryArmId);
        boolean beamPrimary = CommanderFeatures.weaponProfileById(primary).damageClass()
                == CommanderFeatures.DamageClass.BEAM;
        ResourceLocation candidate = beamPrimary ? DEFAULT_NORMAL_WEAPON : DEFAULT_ARM_WEAPON;
        if (candidate.equals(primary)) {
            candidate = beamPrimary ? DEFAULT_ARM_WEAPON : DEFAULT_NORMAL_WEAPON;
        }
        if (ForgeRegistries.ITEMS.getValue(candidate) == null) return null;
        return candidate;
    }

    /** ITEM lookup helper for optional ResurrectTF items with a vanilla fallback. */
    public static Item itemOrDefault(ResourceLocation id, Item fallback) {
        Item item = ForgeRegistries.ITEMS.getValue(id);
        return item != null ? item : fallback;
    }

    /** Fresh commander maid: fixed owner, home mode, TF loadout with safe fallbacks. */
    public static EntityMaid spawnMaid(ServerLevel level, Vec3 pos) {
        return spawnMaid(level, pos, null);
    }

    /**
     * Fresh commander maid with an optional arena ranged arm weapon. A null
     * arm weapon selects the default ResurrectTF beam rifle (bow if the
     * optional jar is unavailable). The maid also receives a TF melee weapon,
     * vanilla shield, full TF army armor, bandages, ammo for the arm, and food.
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
        Item meleeWeapon = itemOrDefault(DEFAULT_MELEE_WEAPON, Items.IRON_SWORD);
        maid.setItemSlot(EquipmentSlot.MAINHAND, new ItemStack(meleeWeapon));
        // ResurrectTF has no shield item id; keep the vanilla shield.
        maid.setItemSlot(EquipmentSlot.OFFHAND, new ItemStack(Items.SHIELD));
        List<String> armorIds = equipArmyArmor(maid);
        ResourceLocation effectiveArm = resolveArmWeaponId(armWeaponId);
        Item armWeapon = ForgeRegistries.ITEMS.getValue(effectiveArm);
        if (armWeapon == null) {
            MaidMind.LOGGER.warn("[Arena] unknown arm weapon id {}, falling back to bow",
                    effectiveArm);
            effectiveArm = new ResourceLocation("minecraft", "bow");
            armWeapon = Items.BOW;
        }
        ResourceLocation secondaryArm = resolveSecondaryWeaponId(effectiveArm);
        var inv = maid.getMaidInv();
        int appleSlot = Math.max(0, inv.getSlots() - 1);
        int bandageSlot = Math.max(0, appleSlot - 1);
        StringBuilder ammoLog = new StringBuilder();
        List<String> armLogIds = new ArrayList<>();
        int nextSlot = stockWeapon(inv, 0, bandageSlot, effectiveArm, ammoLog, armLogIds);
        if (secondaryArm != null && !secondaryArm.equals(effectiveArm)) {
            stockWeapon(inv, nextSlot, bandageSlot, secondaryArm, ammoLog, armLogIds);
        }
        String armLogId = armLogIds.isEmpty() ? "none" : armLogIds.get(0);
        String secondaryLogId = armLogIds.size() > 1 ? armLogIds.get(1) : "none";
        String bandageLog = "none";
        Item bandage = ForgeRegistries.ITEMS.getValue(DEFAULT_BANDAGE_ITEM);
        if (bandage != null && bandageSlot > 0) {
            int count = Math.min(BANDAGE_STACK_COUNT, Math.max(1, bandage.getMaxStackSize()));
            inv.insertItem(bandageSlot, new ItemStack(bandage, count), false);
            bandageLog = DEFAULT_BANDAGE_ITEM + "x" + count;
        } else if (bandageSlot > 0) {
            // Safe fallback if the optional ResurrectTF jar is absent.
            inv.insertItem(bandageSlot, new ItemStack(Items.GOLDEN_APPLE, 8), false);
            bandageLog = "minecraft:golden_applex8(fallback)";
        }
        inv.insertItem(appleSlot, new ItemStack(Items.GOLDEN_APPLE, 4), false);
        MaidMind.LOGGER.info(
                "[Arena] maid loadout melee={} offhand={} armor={} arm={} secondary={} ammo=[{}] bandages={} food=minecraft:golden_applex4",
                ForgeRegistries.ITEMS.getKey(meleeWeapon),
                ForgeRegistries.ITEMS.getKey(Items.SHIELD),
                armorIds, armLogId, secondaryLogId, ammoLog, bandageLog);
        level.addFreshEntity(maid);
        MaidWorldData.get(level).addInfo(maid);
        return maid;
    }

    /**
     * Place one weapon and its required ammo into empty inventory slots before
     * {@code reserveStart}. ResurrectTF boxenergy is stocked as several
     * individual copies; all other ammo keeps the existing four-stack count.
     * Returns the next unused slot.
     */
    private static int stockWeapon(net.minecraftforge.items.ItemStackHandler inv, int slot,
                                   int reserveStart, ResourceLocation weaponId,
                                   StringBuilder ammoLog, List<String> weaponLog) {
        Item weapon = ForgeRegistries.ITEMS.getValue(weaponId);
        if (weapon == null || slot >= reserveStart) return slot;
        ItemStack weaponStack = new ItemStack(weapon);
        inv.insertItem(slot++, weaponStack, false);
        weaponLog.add(weaponId.toString());
        for (Item ammo : TfGunSupport.ammoItemsFor(weaponStack)) {
            int count = Math.max(1, Math.min(64, ammo.getMaxStackSize()));
            ResourceLocation ammoId = ForgeRegistries.ITEMS.getKey(ammo);
            boolean isBoxEnergy = ammoId != null
                    && "resurrecttf".equals(ammoId.getNamespace())
                    && "boxenergy".equals(ammoId.getPath());
            // boxenergy is a single-stack item, so stock more copies across
            // several slots; boxrifle and other ammo keep the old stack count.
            int placements = isBoxEnergy ? BOXENERGY_COPIES : ARM_AMMO_STACKS;
            for (int i = 0; i < placements && slot < reserveStart; i++) {
                inv.insertItem(slot++, new ItemStack(ammo, count), false);
                if (ammoLog.length() > 0) ammoLog.append(',');
                ammoLog.append(ammoId).append('x').append(count);
            }
        }
        return slot;
    }

    /** Equip the full ResurrectTF army armor set when present; returns equipped ids. */
    private static List<String> equipArmyArmor(EntityMaid maid) {
        List<String> equipped = new ArrayList<>();
        ResourceLocation[] ids = {
                new ResourceLocation("resurrecttf", "army_helmet"),
                new ResourceLocation("resurrecttf", "army_chestplate"),
                new ResourceLocation("resurrecttf", "army_leggings"),
                new ResourceLocation("resurrecttf", "army_boots")
        };
        EquipmentSlot[] slots = {
                EquipmentSlot.HEAD, EquipmentSlot.CHEST, EquipmentSlot.LEGS, EquipmentSlot.FEET
        };
        for (int i = 0; i < ids.length; i++) {
            Item item = ForgeRegistries.ITEMS.getValue(ids[i]);
            if (item == null) continue;
            maid.setItemSlot(slots[i], new ItemStack(item));
            equipped.add(ids[i].toString());
        }
        return equipped;
    }
}
