package com.bigmoon77.maidmind.commander;

import com.bigmoon77.maidmind.MaidMind;
import com.bigmoon77.maidmind.config.MaidMindConfig;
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
    /** No damage dealt for this long with enemies alive triggers one stall break. */
    private static final long STALL_DAMAGE_TIMEOUT_TICKS = 400;
    /** How long the forced stall-break orders run before the commander resumes. */
    private static final long STALL_REPOSITION_TICKS = 80;
    /** Movement-only arena episode: sequential MOVE legs per maid. */
    private static final int MOVEMENT_LEGS_PER_EPISODE = 3;
    private static final long MOVEMENT_LEG_TIMEOUT_TICKS = 500;
    private static final long MOVEMENT_STUCK_SAMPLE_TICKS = 20;
    private static final double MOVEMENT_STUCK_PROGRESS_THRESHOLD = 0.25;
    private static final int MOVEMENT_STUCK_SKIP_AFTER = 4;
    /** Full ammo stacks given per required ammo item for an arena arm weapon. */
    private static final int ARM_AMMO_STACKS = 16;
    /**
     * Single-item boxenergy ammo copies given to each arena maid. Because the
     * inventory is slot-limited, copies are packed across the available ammo
     * slots while keeping the total copy count at thirty-two.
     */
    private static final int BOXENERGY_COPIES = 32;
    /** Default ranged arm when no weapon argument is supplied. */
    public static final ResourceLocation DEFAULT_ARM_WEAPON =
            new ResourceLocation("resurrecttf", "beam_rifle");
    /** Default normal-bullet secondary carried alongside a beam primary. */
    public static final ResourceLocation DEFAULT_NORMAL_WEAPON =
            new ResourceLocation("resurrecttf", "ak47");
    /** Default TF melee weapon when the optional ResurrectTF jar is present. */
    public static final ResourceLocation DEFAULT_MELEE_WEAPON =
            new ResourceLocation("resurrecttf", "tempered_sword");
    /**
     * Tier-1 ResurrectTF gun-workbench primary/secondary. Both recipes use only
     * the lowest workbench tier (iron ingots, flint and a crafting table) and
     * share the normal-bullet {@code resurrecttf:boxrifle} ammo item.
     */
    public static final ResourceLocation TIER1_PRIMARY_WEAPON =
            new ResourceLocation("resurrecttf", "m16a1");
    public static final ResourceLocation TIER1_SECONDARY_WEAPON =
            new ResourceLocation("resurrecttf", "m1911");
    /** Named arena ranged loadout presets selectable by config or command token. */
    public enum ArenaLoadout {
        DEFAULT("default"),
        TIER1("tier1");

        private final String id;

        ArenaLoadout(String id) { this.id = id; }

        public String id() { return id; }

        public static ArenaLoadout parse(String text, ArenaLoadout fallback) {
            if (text == null) return fallback;
            String normalized = text.trim().toLowerCase(java.util.Locale.ROOT);
            if (normalized.contains(":")) {
                normalized = normalized.substring(normalized.indexOf(':') + 1);
            }
            for (ArenaLoadout value : values()) {
                if (value.id.equals(normalized)) return value;
            }
            return fallback;
        }
    }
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

    /**
     * Scope of the active arena that owns {@code maid}, or null when the maid
     * is not a registered arena combatant (manual commands then keep legacy
     * behavior unchanged).
     */
    public CommanderScope activeScopeFor(EntityMaid maid) {
        if (maid == null) return null;
        for (Arena arena : arenas) {
            if (arena.ownsMaid(maid)) return arena.commander.scope();
        }
        return null;
    }

    public Arena start(ServerLevel level, BlockPos center, ResourceLocation enemyTypeId,
                       int enemyCount, int maidCount) {
        return start(level, center, enemyTypeId, enemyCount, maidCount, null, null);
    }

    /**
     * Start an arena with an optional fixed ranged arm weapon for its maids.
     * {@code armWeaponId} is null for the configured default loadout primary;
     * otherwise the weapon item id is stored in the arena definition and
     * restored with it. The loadout preset is taken from server config.
     */
    public Arena start(ServerLevel level, BlockPos center, ResourceLocation enemyTypeId,
                       int enemyCount, int maidCount, ResourceLocation armWeaponId) {
        return start(level, center, enemyTypeId, enemyCount, maidCount, armWeaponId, null);
    }

    /**
     * Start an arena with an optional primary weapon override and loadout
     * preset name ({@code "tier1"}, {@code "default"}, or null for config).
     */
    public Arena start(ServerLevel level, BlockPos center, ResourceLocation enemyTypeId,
                       int enemyCount, int maidCount, ResourceLocation armWeaponId,
                       String loadoutName) {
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
                enemyTypeId, enemyCount, maidCount, armWeaponId,
                resolveLoadout(loadoutName), false, null);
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

    /**
     * Start a movement-only arena ({@code terrain} is one of flat, cover,
     * steps, natural, nether, end). No enemies are spawned: registered maids
     * receive sequential random-destination MOVE orders and reset per episode.
     */
    public Arena startMovement(ServerLevel level, BlockPos center, String terrain,
                               int maidCount) {
        List<Arena> replaced = new ArrayList<>();
        arenas.removeIf(a -> {
            if (a.dimension.equals(level.dimension()) && a.center.equals(center)) {
                replaced.add(a);
                return true;
            }
            return false;
        });
        Arena arena = new Arena("arena-" + (nextArenaId++), level.dimension(), center,
                null, 0, maidCount, null, ArenaLoadout.DEFAULT, true, terrain);
        arenas.add(arena);
        arena.forceLoadChunks(level);
        arena.resetEpisode(level, "start");
        for (Arena old : replaced) {
            old.commander.setEnabled(false);
            old.neuralCommander.setEnabled(false);
            old.transformerCommander.setEnabled(false);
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
            arena.transformerCommander.setEnabled(false);
            ServerLevel level = server == null ? null : server.getLevel(arena.dimension);
            if (level != null) {
                arena.releaseChunks(level);
            }
        }
        arenas.clear();
        forcedChunkRefs.clear();
        CommanderNn2History.clear();
        CommanderNn2Outcome.clear();
        save();
        CommanderOutcomeStats.INSTANCE.onArenasStopped();
        long tick = server == null ? 0L : server.overworld().getGameTime();
        MovementArenaStats.INSTANCE.onArenasStopped(tick);
    }

    /** auto on/off from debug commands drives every arena's rule commander. */
    public void setCommandersEnabled(boolean enabled) {
        for (Arena arena : arenas) {
            if (arena.movementArena) continue;
            if (enabled) {
                arena.neuralCommander.setEnabled(false);
                arena.transformerCommander.setEnabled(false);
            }
            arena.commander.setEnabled(enabled);
        }
        save();
    }

    /**
     * auto nn2: switch every arena's scoped commander to NN2. Returns false
     * (leaving all arenas on their previous commander) when weights fail to load.
     */
    public boolean setNeural2Enabled(boolean enabled) {
        return setNeural2Enabled(enabled, NeuralCommander2.DEFAULT_DECISION_INTERVAL_TICKS,
                NeuralCommander2.DEFAULT_WEIGHTS_FILE);
    }

    public boolean setNeural2Enabled(boolean enabled, int decisionIntervalTicks, String weightsFile) {
        return setNeural2Enabled(enabled, decisionIntervalTicks, weightsFile, 0.0, 0.0);
    }

    public boolean setNeural2Enabled(boolean enabled, int decisionIntervalTicks, String weightsFile,
                                     double explorationEpsilon) {
        return setNeural2Enabled(enabled, decisionIntervalTicks, weightsFile,
                explorationEpsilon, 0.0);
    }

    public boolean setNeural2Enabled(boolean enabled, int decisionIntervalTicks, String weightsFile,
                                     double explorationEpsilon, double explorationTemperature) {
        return setNeural2Enabled(enabled, decisionIntervalTicks, weightsFile,
                explorationEpsilon, explorationTemperature, -1L);
    }

    /**
     * Enable NN2 on every combat arena. When {@code explorationSeed >= 0},
     * each arena's scoped exploration RNG is seeded deterministically
     * ({@code seed + combatArenaIndex * 1000003}) so arms can pair collection
     * seeds; negative keeps the default time-seeded stream.
     */
    public boolean setNeural2Enabled(boolean enabled, int decisionIntervalTicks, String weightsFile,
                                     double explorationEpsilon, double explorationTemperature,
                                     long explorationSeed) {
        if (!enabled) {
            for (Arena arena : arenas) {
                if (!arena.movementArena) arena.neuralCommander.setEnabled(false);
            }
            save();
            return true;
        }
        boolean ok = true;
        int combatIndex = 0;
        for (Arena arena : arenas) {
            if (arena.movementArena) continue;
            long arenaSeed = explorationSeed >= 0L
                    ? explorationSeed + combatIndex * 1_000_003L : -1L;
            combatIndex++;
            arena.neuralCommander.configure(decisionIntervalTicks, weightsFile,
                    explorationEpsilon, explorationTemperature, arenaSeed);
            if (!arena.neuralCommander.setEnabled(true)) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            for (Arena arena : arenas) {
                if (!arena.movementArena) arena.neuralCommander.setEnabled(false);
            }
            return false;
        }
        for (Arena arena : arenas) {
            if (!arena.movementArena) {
                arena.commander.setEnabled(false);
                arena.transformerCommander.setEnabled(false);
            }
        }
        save();
        return true;
    }

    /** auto tf: switch every arena's scoped commander to the Transformer commander. */
    public boolean setTransformerEnabled(boolean enabled, int decisionIntervalTicks,
                                         String weightsFile) {
        return setTransformerEnabled(enabled, decisionIntervalTicks, weightsFile, 0.0);
    }

    public boolean setTransformerEnabled(boolean enabled, int decisionIntervalTicks,
                                         String weightsFile, double explorationEpsilon) {
        if (!enabled) {
            for (Arena arena : arenas) {
                if (!arena.movementArena) arena.transformerCommander.setEnabled(false);
            }
            save();
            return true;
        }
        boolean ok = true;
        for (Arena arena : arenas) {
            if (arena.movementArena) continue;
            arena.transformerCommander.configure(decisionIntervalTicks, weightsFile, explorationEpsilon);
            if (!arena.transformerCommander.setEnabled(true)) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            for (Arena arena : arenas) {
                if (!arena.movementArena) arena.transformerCommander.setEnabled(false);
            }
            return false;
        }
        for (Arena arena : arenas) {
            if (!arena.movementArena) {
                arena.commander.setEnabled(false);
                arena.neuralCommander.setEnabled(false);
            }
        }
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
                    .append(",\"enemyType\":")
                    .append(a.enemyTypeId == null ? "null"
                            : "\"" + a.enemyTypeId + "\"")
                    .append(",\"enemyCount\":").append(a.enemyCount)
                    .append(",\"maidCount\":").append(a.maidCount)
                    .append(",\"weapon\":")
                    .append(a.armWeaponId == null ? "null"
                            : "\"" + a.armWeaponId + "\"")
                    .append(",\"secondary\":")
                    .append(a.secondaryWeaponId == null ? "null"
                            : "\"" + a.secondaryWeaponId + "\"")
                    .append(",\"loadout\":\"").append(a.loadout.id()).append("\"")
                    .append(",\"mode\":\"").append(a.movementArena ? "move" : "combat")
                    .append("\",\"terrain\":")
                    .append(a.terrain == null ? "null" : "\"" + a.terrain + "\"")
                    .append(",\"episode\":").append(a.episode)
                    .append(",\"commanderEnabled\":").append(
                            a.movementArena ? false
                                    : a.commander.isEnabled() || a.neuralCommander.isEnabled()
                                            || a.transformerCommander.isEnabled())
                    .append(",\"commanderType\":\"")
                    .append(a.transformerCommander.isEnabled() ? "tf"
                            : (a.neuralCommander.isEnabled() ? "nn2" : "rule"))
                    .append("\",\"nn2DecisionTicks\":")
                    .append(a.neuralCommander.decisionIntervalTicks())
                    .append(",\"nn2WeightsFile\":\"")
                    .append(a.neuralCommander.weightsFile().replace("\\", "\\\\").replace("\"", "\\\""))
                    .append("\",\"tfDecisionTicks\":")
                    .append(a.transformerCommander.decisionIntervalTicks())
                    .append(",\"tfWeightsFile\":\"")
                    .append(a.transformerCommander.weightsFile().replace("\\", "\\\\").replace("\"", "\\\""))
                    .append("\",\"nn2ExplorationEpsilon\":")
                    .append(a.neuralCommander.explorationEpsilon())
                    .append(",\"nn2ExplorationTemperature\":")
                    .append(a.neuralCommander.explorationTemperature())
                    .append(",\"tfExplorationEpsilon\":")
                    .append(a.transformerCommander.explorationEpsilon())
                    .append("}");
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
                String mode = obj.has("mode") ? obj.get("mode").getAsString() : "combat";
                boolean movement = "move".equals(mode);
                String terrain = obj.has("terrain") && !obj.get("terrain").isJsonNull()
                        ? obj.get("terrain").getAsString() : null;
                String loadoutName = obj.has("loadout") && !obj.get("loadout").isJsonNull()
                        ? obj.get("loadout").getAsString() : ArenaLoadout.DEFAULT.id();
                ArenaLoadout loadout = ArenaLoadout.parse(loadoutName, ArenaLoadout.DEFAULT);
                Arena arena;
                if (movement) {
                    arena = new Arena(obj.get("id").getAsString(), dimension, center,
                            null, 0, obj.get("maidCount").getAsInt(), null,
                            ArenaLoadout.DEFAULT, true, terrain);
                } else {
                    arena = new Arena(obj.get("id").getAsString(), dimension, center,
                            new ResourceLocation(obj.get("enemyType").getAsString()),
                            obj.get("enemyCount").getAsInt(),
                            obj.get("maidCount").getAsInt(), armWeaponId,
                            loadout, false, null);
                }
                arena.episode = obj.has("episode") ? obj.get("episode").getAsInt() : 0;
                arenas.add(arena);
                arena.forceLoadChunks(level);
                arena.resetEpisode(level, "restore");
                if (!movement && obj.has("commanderEnabled") && obj.get("commanderEnabled").getAsBoolean()) {
                    String commanderType = obj.has("commanderType")
                            ? obj.get("commanderType").getAsString() : "rule";
                    if ("tf".equals(commanderType)) {
                        int tfTicks = obj.has("tfDecisionTicks")
                                ? obj.get("tfDecisionTicks").getAsInt()
                                : TransformerCommander.DEFAULT_DECISION_INTERVAL_TICKS;
                        String tfWeights = obj.has("tfWeightsFile")
                                ? obj.get("tfWeightsFile").getAsString()
                                : TransformerCommander.DEFAULT_WEIGHTS_FILE;
                        double tfEpsilon = obj.has("tfExplorationEpsilon")
                                ? obj.get("tfExplorationEpsilon").getAsDouble() : 0.0;
                        arena.transformerCommander.configure(tfTicks, tfWeights, tfEpsilon);
                        if (!arena.transformerCommander.setEnabled(true)) {
                            arena.commander.setEnabled(true);
                        }
                    } else if ("nn2".equals(commanderType)) {
                        int nn2Ticks = obj.has("nn2DecisionTicks")
                                ? obj.get("nn2DecisionTicks").getAsInt()
                                : NeuralCommander2.DEFAULT_DECISION_INTERVAL_TICKS;
                        String nn2Weights = obj.has("nn2WeightsFile")
                                ? obj.get("nn2WeightsFile").getAsString()
                                : NeuralCommander2.DEFAULT_WEIGHTS_FILE;
                        double nn2Epsilon = obj.has("nn2ExplorationEpsilon")
                                ? obj.get("nn2ExplorationEpsilon").getAsDouble() : 0.0;
                        double nn2Temperature = obj.has("nn2ExplorationTemperature")
                                ? obj.get("nn2ExplorationTemperature").getAsDouble() : 0.0;
                        arena.neuralCommander.configure(nn2Ticks, nn2Weights, nn2Epsilon,
                                nn2Temperature);
                        if (!arena.neuralCommander.setEnabled(true)) {
                            arena.commander.setEnabled(true);
                        }
                    } else {
                        arena.commander.setEnabled(true);
                    }
                }
                MaidMind.LOGGER.info("[Arena {}] restored mode={} terrain={} center={} enemy={}x{} loadout={} weapon={} secondary={} episode={}",
                        arena.id, movement ? "move" : "combat", terrain, center,
                        arena.enemyTypeId, arena.enemyCount, arena.loadout.id(),
                        arena.armWeaponId == null ? "bow" : arena.armWeaponId,
                        arena.secondaryWeaponId == null ? "none" : arena.secondaryWeaponId,
                        arena.episode);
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

    /** Fixed ranged primary arm weapon id for this maid's arena, or null when unset/not arena-owned. */
    public ResourceLocation arenaArmWeaponId(EntityMaid maid) {
        if (maid == null || maid.level().isClientSide) return null;
        for (Arena arena : arenas) {
            if (arena.ownsMaid(maid)) return arena.armWeaponId;
        }
        return null;
    }

    /** Fixed ranged secondary weapon id configured for this maid's arena, or null. */
    public ResourceLocation arenaSecondaryWeaponId(EntityMaid maid) {
        if (maid == null || maid.level().isClientSide) return null;
        for (Arena arena : arenas) {
            if (arena.ownsMaid(maid)) return arena.secondaryWeaponId;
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

    /** Configured enemy entity type id of the arena owning this maid, or null. */
    public String arenaEnemyTypeFor(EntityMaid maid) {
        if (maid == null || maid.level().isClientSide) return null;
        for (Arena arena : arenas) {
            if (arena.ownsMaid(maid)) {
                return arena.enemyTypeId == null ? null : arena.enemyTypeId.toString();
            }
        }
        return null;
    }

    /** Current episode number of the arena owning this maid, or -1. */
    public int episodeFor(EntityMaid maid) {
        if (maid == null || maid.level().isClientSide) return -1;
        for (Arena arena : arenas) {
            if (arena.ownsMaid(maid)) return arena.episode;
        }
        return -1;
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

    /**
     * Record damage dealt by an arena maid to a registered enemy of her arena.
     * Feeds the per-arena stall timer for the commander-layer stall breaker.
     */
    public void onArenaDamageDealt(EntityMaid attacker, LivingEntity victim) {
        if (attacker == null || victim == null) return;
        try {
            long now = victim.level().getGameTime();
            for (Arena arena : arenas) {
                if (arena.maidIds.contains(attacker.getUUID())
                        && arena.enemyIds.contains(victim.getUUID())
                        && arena.dimension.equals(victim.level().dimension())) {
                    arena.recordDamageDealt(now);
                    return;
                }
            }
        } catch (RuntimeException e) {
            MaidMind.LOGGER.warn("[Arena] stall damage tracker failed: {}", e.toString());
        }
    }

    public void tick(MinecraftServer server) {
        if (!restored) restore(server);
        long now = server.overworld().getGameTime();
        for (Arena arena : List.copyOf(arenas)) {
            if (!arena.movementArena && !arena.isStallRepositionActive(now)) {
                arena.commander.tick(server);
                arena.neuralCommander.tick(server);
                arena.transformerCommander.tick(server);
            }
            arena.tick(server);
        }
    }

    /** Configurable commander-layer stall breaker; defaults to OFF. */
    private static boolean stallBreakerEnabled() {
        try {
            return MaidMindConfig.COMMANDER_STALL_BREAKER_ENABLED.get();
        } catch (RuntimeException e) {
            return false;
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
        private final ResourceLocation secondaryWeaponId;
        private final ArenaLoadout loadout;
        private final boolean movementArena;
        private final String terrain;
        private final RuleCommander commander;
        private final NeuralCommander2 neuralCommander;
        private final TransformerCommander transformerCommander;
        private final Set<UUID> maidIds = new HashSet<>();
        private final Set<UUID> enemyIds = new HashSet<>();
        private final Set<UUID> memberIds = new HashSet<>();
        private final Set<net.minecraft.world.level.ChunkPos> forcedChunks = new HashSet<>();
        private int episode;
        private int lastSpawnedEnemies;
        private long episodeStartTick;
        private long resetAtTick = -1;
        // Stall breaker state (combat arenas only).
        private long lastDamageDealtTick;
        private boolean stallBreakIssued;
        private long stallBreakTick = -1;
        private long stallRepositionUntilTick = -1;

        // Movement-only arena live episode state.
        private final Map<UUID, MoveState> moveStates = new HashMap<>();
        private final java.util.Random moveRandom = new java.util.Random();
        private long movementEpisodeStartTick;
        private long movementDeadlineTick;
        private long movementNextLegDelayTick;
        private int movementLegsIssued;
        private int movementLegsArrived;
        private long movementArrivalTicksSum;
        private long movementStuckEvents;
        private long movementFalls;
        private long movementDamageEvents;
        private double movementDamageTaken;
        private boolean movementEpisodeFinished;
        private int movementTrajectoryIndex;

        private static final class MoveState {
            int legsStarted;
            boolean hasActiveLeg;
            Vec3 destination;
            long legIssuedTick;
            double lastProgressDistance;
            int consecutiveStuck;
            long nextLegAtTick;
            long nextProgressSampleTick;
            double lastHealth;
            boolean wasFalling;
            boolean deathRecorded;
        }

        private Arena(String id, ResourceKey<Level> dimension, BlockPos center,
                      ResourceLocation enemyTypeId, int enemyCount, int maidCount,
                      ResourceLocation armWeaponId, ArenaLoadout loadout,
                      boolean movementArena, String terrain) {
            this.id = id;
            this.dimension = dimension;
            this.center = center;
            this.enemyTypeId = enemyTypeId;
            this.enemyCount = enemyCount;
            this.maidCount = maidCount;
            this.loadout = loadout == null ? ArenaLoadout.DEFAULT : loadout;
            this.armWeaponId = movementArena ? null
                    : resolvePrimaryWeaponId(armWeaponId, this.loadout);
            this.secondaryWeaponId = movementArena ? null
                    : resolveSecondaryWeaponId(this.armWeaponId, this.loadout);
            this.movementArena = movementArena;
            this.terrain = terrain;
            CommanderScope arenaScope = new CommanderScope(id, dimension, arenaBox(), memberIds);
            this.commander = new RuleCommander(arenaScope);
            this.neuralCommander = new NeuralCommander2(arenaScope);
            this.transformerCommander = new TransformerCommander(arenaScope);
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
            if (movementArena) {
                tickMovement(level, now);
                return;
            }
            if (now - episodeStartTick < MIN_EPISODE_TICKS) return;
            if (now % 20 == 0) {
                long maids = aliveRegisteredCount(level, maidIds);
                long enemies = aliveRegisteredCount(level, enemyIds);
                if (enemies == 0 || maids == 0) {
                    MaidMind.LOGGER.info("[Arena {}] episode {} ended maids={} enemies={} durationTicks={}",
                            id, episode, maids, enemies, now - episodeStartTick);
                    // Outcome statistics: one episode summary line plus a snapshot refresh.
                    CommanderOutcomeStats.INSTANCE.onEpisodeEnd(id, episode, enemyTypeId.toString(),
                            enemyCount, (int) maids, aliveMaidHealth(level),
                            now - episodeStartTick, enemies == 0 && maids > 0);
                    resetAtTick = now + RESET_DELAY_TICKS;
                    return;
                }
            }
            if (!commander.isEnabled() && !neuralCommander.isEnabled()
                    && !transformerCommander.isEnabled()) return;
            if (!stallBreakerEnabled()) return;
            if (now - lastDamageDealtTick < STALL_DAMAGE_TIMEOUT_TICKS) return;
            long liveMaids = aliveRegisteredCount(level, maidIds);
            long liveEnemies = aliveRegisteredCount(level, enemyIds);
            if (liveMaids == 0 || liveEnemies == 0) return;
            if (!stallBreakIssued) {
                forceStallReposition(level, now, liveEnemies);
                stallBreakIssued = true;
                stallBreakTick = now;
                stallRepositionUntilTick = now + STALL_REPOSITION_TICKS;
                CommanderOutcomeStats.INSTANCE.onStallBreak(id);
            } else if (now - stallBreakTick >= STALL_DAMAGE_TIMEOUT_TICKS) {
                MaidMind.LOGGER.info(
                        "[Arena {}] episode {} ended result=STALEMATE maids={} enemies={} durationTicks={} stallBreakTick={} lastDamageTick={}",
                        id, episode, liveMaids, liveEnemies, now - episodeStartTick,
                        stallBreakTick, lastDamageDealtTick);
                CommanderOutcomeStats.INSTANCE.onEpisodeStalemate(id, episode,
                        enemyTypeId.toString(), enemyCount, (int) liveMaids,
                        aliveMaidHealth(level), now - episodeStartTick);
                stallBreakIssued = false;
                stallRepositionUntilTick = -1;
                resetAtTick = now + RESET_DELAY_TICKS;
            }
        }

        private long aliveRegisteredCount(ServerLevel level, Set<UUID> ids) {
            return ids.stream()
                    .map(level::getEntity)
                    .filter(e -> e != null && e.isAlive() && !e.isRemoved()).count();
        }

        private void recordDamageDealt(long now) {
            lastDamageDealtTick = now;
            // A successful hit ends the current no-damage stall window; any
            // later stall starts a fresh one-reposition attempt.
            if (stallBreakIssued) {
                stallBreakIssued = false;
                stallBreakTick = -1;
                stallRepositionUntilTick = -1;
            }
        }

        private boolean isStallRepositionActive(long now) {
            return stallRepositionUntilTick > now;
        }

        /**
         * Commander-layer stall breaker: give every living maid one forced
         * engage-ranged order (or engage when no usable ranged weapon exists)
         * against her nearest living registered enemy, with the firing
         * destination snapped to a reachable non-edge cell that can see the
         * enemy when possible.
         */
        private void forceStallReposition(ServerLevel level, long now, long liveEnemies) {
            List<EntityMaid> maids = new ArrayList<>();
            for (UUID maidId : maidIds) {
                Entity entity = level.getEntity(maidId);
                if (entity instanceof EntityMaid maid && maid.isAlive() && !maid.isRemoved()) {
                    maids.add(maid);
                }
            }
            List<LivingEntity> enemies = new ArrayList<>();
            for (UUID enemyId : enemyIds) {
                Entity entity = level.getEntity(enemyId);
                if (entity instanceof LivingEntity living && living.isAlive()
                        && !living.isRemoved()) {
                    enemies.add(living);
                }
            }
            if (maids.isEmpty() || enemies.isEmpty()) return;
            maids.sort(java.util.Comparator.comparing(maid -> maid.getUUID().toString()));
            enemies.sort(java.util.Comparator.comparing(living -> living.getUUID().toString()));
            CommanderFeatures.DecisionFeatures features =
                    CommanderFeatures.compute(level, commander.scope(), maids, enemies);
            for (EntityMaid maid : maids) {
                LivingEntity nearest = null;
                double best = Double.POSITIVE_INFINITY;
                for (LivingEntity enemy : enemies) {
                    double dist = maid.distanceToSqr(enemy);
                    if (dist < best) {
                        best = dist;
                        nearest = enemy;
                    }
                }
                if (nearest == null) continue;
                boolean ranged = CommanderFeatures.hasUsableRangedWeapon(maid);
                Vec3 horizontal = maid.position().subtract(nearest.position());
                horizontal = new Vec3(horizontal.x, 0.0, horizontal.z);
                if (horizontal.lengthSqr() < 0.01) horizontal = new Vec3(1.0, 0.0, 0.0);
                Vec3 desired = nearest.position().add(horizontal.normalize().scale(8.0));
                Vec3 destination = features.stallRepositionDestination(maid, nearest, desired);
                CommanderCommand command;
                String role;
                if (ranged) {
                    command = CommanderCommand.attackRanged(maid.getUUID(), nearest.getUUID(),
                            destination, now, STALL_REPOSITION_TICKS).withRole("engage-ranged");
                    role = "engage-ranged";
                } else {
                    command = CommanderCommand.attack(maid.getUUID(), nearest.getUUID(),
                            now, STALL_REPOSITION_TICKS).withRole("engage");
                    role = "engage";
                }
                CommanderController.Status status =
                        CommanderController.INSTANCE.issue(maid, command);
                CommanderOutcomeStats.INSTANCE.onOrderIssued(maid, command);
                double[] baseFeatures = CommanderNn2Features.build(
                        maid, maids, enemies, features, nearest.getUUID());
                CommanderNn2History.recordDecision(maid, role, command.destination(),
                        now, (int) liveEnemies, baseFeatures);
                MaidMind.LOGGER.info(
                        "[Arena {}] episode {} STALL_BREAK maid={} role={} target={} dest=({},{},{}) status={} noDamageTicks={}",
                        id, episode, maid.getUUID(), role, nearest.getUUID(),
                        destination.x, destination.y, destination.z, status,
                        now - lastDamageDealtTick);
            }
        }

        private void resetMovementEpisode(ServerLevel level, String reason, int floorY) {
            long now = level.getGameTime();
            movementEpisodeStartTick = now;
            movementDeadlineTick = now + MOVEMENT_LEGS_PER_EPISODE * MOVEMENT_LEG_TIMEOUT_TICKS + 200;
            movementNextLegDelayTick = now + 10;
            movementLegsIssued = 0;
            movementLegsArrived = 0;
            movementArrivalTicksSum = 0;
            movementStuckEvents = 0;
            movementFalls = 0;
            movementDamageEvents = 0;
            movementDamageTaken = 0.0;
            movementEpisodeFinished = false;
            // Movement spawn pad around the arena center stays flat on every
            // terrain; offset in Z avoids the cover terrain's central pillar.
            double spacing = 2.5;
            for (int i = 0; i < maidCount; i++) {
                double sx = center.getX() + (i - (maidCount - 1) / 2.0) * spacing;
                double sz = center.getZ() + 3.5;
                EntityMaid maid = spawnMaid(level,
                        new Vec3(sx, floorY + 1, sz), null);
                if (maid == null) continue;
                maidIds.add(maid.getUUID());
                memberIds.add(maid.getUUID());
                MoveState state = new MoveState();
                state.lastHealth = maid.getHealth();
                state.nextLegAtTick = movementNextLegDelayTick;
                moveStates.put(maid.getUUID(), state);
            }
            MaidMind.LOGGER.info(
                    "[MoveArena {}] episode {} started reason={} terrain={} maids={} legsPerMaid={}",
                    id, episode, reason, terrain, maidIds.size(), MOVEMENT_LEGS_PER_EPISODE);
        }

        private void tickMovement(ServerLevel level, long now) {
            if (movementEpisodeFinished) return;
            int floorY = center.getY() - 1;
            List<EntityMaid> maids = new ArrayList<>();
            for (UUID maidId : maidIds) {
                Entity entity = level.getEntity(maidId);
                MoveState state = moveStates.get(maidId);
                if (state == null) continue;
                if (!(entity instanceof EntityMaid maid) || !maid.isAlive() || maid.isRemoved()) {
                    if (!state.deathRecorded) {
                        state.deathRecorded = true;
                        state.hasActiveLeg = false;
                        movementDamageEvents++;
                    }
                    continue;
                }
                maids.add(maid);
                double health = maid.getHealth();
                if (health < state.lastHealth - 1.0E-4) {
                    movementDamageEvents++;
                    movementDamageTaken += state.lastHealth - health;
                    state.lastHealth = health;
                }
                if (maid.fallDistance > 2.0F) state.wasFalling = true;
                if (state.wasFalling && maid.onGround()) {
                    movementFalls++;
                    state.wasFalling = false;
                }
                if (state.hasActiveLeg) {
                    var order = CommanderController.INSTANCE.state(maidId).orElse(null);
                    var status = order == null ? null : order.status();
                    boolean terminal = status == CommanderController.Status.COMPLETED
                            || status == CommanderController.Status.EXPIRED
                            || status == CommanderController.Status.CLEARED
                            || status == CommanderController.Status.TARGET_LOST
                            || status == CommanderController.Status.MAID_UNAVAILABLE;
                    if (terminal) {
                        if (status == CommanderController.Status.COMPLETED
                                && state.destination != null
                                && horizontalDistance(maid.position(), state.destination) <= 3.0) {
                            long arrivalTicks = Math.max(0, now - state.legIssuedTick);
                            movementLegsArrived++;
                            movementArrivalTicksSum += arrivalTicks;
                        }
                        state.hasActiveLeg = false;
                        state.nextLegAtTick = now;
                    }
                }
                if (state.hasActiveLeg && now >= state.nextProgressSampleTick) {
                    double dist = horizontalDistance(maid.position(), state.destination);
                    double progress = state.lastProgressDistance - dist;
                    if (progress < MOVEMENT_STUCK_PROGRESS_THRESHOLD) {
                        movementStuckEvents++;
                        state.consecutiveStuck++;
                        if (state.consecutiveStuck >= MOVEMENT_STUCK_SKIP_AFTER) {
                            CommanderController.INSTANCE.issue(maid,
                                    CommanderCommand.clear(maidId, now));
                            state.hasActiveLeg = false;
                            state.nextLegAtTick = now;
                        }
                    } else {
                        state.consecutiveStuck = 0;
                    }
                    state.lastProgressDistance = dist;
                    state.nextProgressSampleTick = now + MOVEMENT_STUCK_SAMPLE_TICKS;
                }
                if (state.hasActiveLeg && now - state.legIssuedTick >= MOVEMENT_LEG_TIMEOUT_TICKS) {
                    CommanderController.INSTANCE.issue(maid,
                            CommanderCommand.clear(maidId, now));
                    state.hasActiveLeg = false;
                    state.nextLegAtTick = now;
                }
                if (!state.hasActiveLeg && state.legsStarted < MOVEMENT_LEGS_PER_EPISODE
                        && now >= state.nextLegAtTick) {
                    Vec3 destination = pickMovementDestination(level, floorY, maid);
                    if (destination == null) {
                        state.nextLegAtTick = now + 20;
                    } else {
                        state.legsStarted++;
                        state.hasActiveLeg = true;
                        state.destination = destination;
                        state.legIssuedTick = now;
                        state.lastProgressDistance = horizontalDistance(maid.position(), destination);
                        state.consecutiveStuck = 0;
                        state.nextProgressSampleTick = now + MOVEMENT_STUCK_SAMPLE_TICKS;
                        CommanderCommand command = CommanderCommand
                                .moveFixed(maidId, destination, now,
                                        MOVEMENT_LEG_TIMEOUT_TICKS + 40)
                                .withRole("move");
                        CommanderController.Status status =
                                CommanderController.INSTANCE.issue(maid, command);
                        movementLegsIssued++;
                        recordMovementTrajectory(level, now, maid, maids, destination, status);
                        if (status == CommanderController.Status.COMPLETED) {
                            // Already at the sampled destination (very close).
                            movementLegsArrived++;
                            state.hasActiveLeg = false;
                            state.nextLegAtTick = now;
                        }
                    }
                }
            }
            boolean allDone = true;
            for (Map.Entry<UUID, MoveState> entry : moveStates.entrySet()) {
                MoveState state = entry.getValue();
                Entity entity = level.getEntity(entry.getKey());
                boolean alive = entity instanceof EntityMaid maid && maid.isAlive() && !maid.isRemoved();
                if (!alive) continue;
                if (state.hasActiveLeg || state.legsStarted < MOVEMENT_LEGS_PER_EPISODE) {
                    allDone = false;
                    break;
                }
            }
            boolean deadline = now >= movementDeadlineTick;
            if (!allDone && !deadline) return;
            finishMovementEpisode(level, now, allDone);
        }

        private void finishMovementEpisode(ServerLevel level, long now, boolean completed) {
            movementEpisodeFinished = true;
            for (UUID maidId : maidIds) {
                Entity entity = level.getEntity(maidId);
                if (entity instanceof EntityMaid maid && maid.isAlive() && !maid.isRemoved()) {
                    CommanderController.INSTANCE.issue(maid,
                            CommanderCommand.clear(maidId, now));
                }
            }
            long duration = Math.max(0, now - movementEpisodeStartTick);
            MovementArenaStats.INSTANCE.onEpisodeEnd(id, terrain, episode,
                    movementLegsIssued, movementLegsArrived, movementArrivalTicksSum,
                    movementStuckEvents, movementFalls, movementDamageEvents,
                    movementDamageTaken, 0.0, movementLegsIssued, duration,
                    completed, now);
            MaidMind.LOGGER.info(
                    "[MoveArena {}] episode {} ended terrain={} completed={} legs={}/{} stuck={} falls={} damageEvents={} damageTaken={} durationTicks={}",
                    id, episode, terrain, completed, movementLegsArrived,
                    movementLegsIssued, movementStuckEvents, movementFalls,
                    movementDamageEvents, movementDamageTaken, duration);
            resetAtTick = now + RESET_DELAY_TICKS;
        }

        private Vec3 pickMovementDestination(ServerLevel level, int floorY, EntityMaid maid) {
            int maxExtra = switch (terrain) {
                case "steps", "natural" -> 3;
                case "nether" -> 1;
                default -> 0;
            };
            int range = HALF - 4;
            Vec3 maidPos = maid.position();
            double maidRelX = maidPos.x - center.getX();
            double maidRelZ = maidPos.z - center.getZ();
            AABB box = arenaBox();
            for (int attempt = 0; attempt < 80; attempt++) {
                int x = moveRandom.nextInt(range * 2 + 1) - range;
                int z = moveRandom.nextInt(range * 2 + 1) - range;
                double destinationX = center.getX() + x + 0.5;
                double destinationZ = center.getZ() + z + 0.5;
                // Arena edge-ring cells cause stuck behavior; never sample them.
                if (CommanderFeatures.isArenaEdgeCell(box, destinationX, destinationZ)) continue;
                double dx = x + 0.5 - maidRelX;
                double dz = z + 0.5 - maidRelZ;
                double distSq = dx * dx + dz * dz;
                if (distSq < 64.0 || distSq > 1024.0) continue;
                int surfaceY = findMovementSurfaceY(level, floorY, x, z, maxExtra);
                if (surfaceY == Integer.MIN_VALUE) continue;
                return new Vec3(destinationX, surfaceY + 1, destinationZ);
            }
            return null;
        }

        private int findMovementSurfaceY(ServerLevel level, int floorY, int dx, int dz,
                                         int maxExtra) {
            for (int y = floorY + maxExtra; y >= floorY; y--) {
                BlockPos pos = new BlockPos(center.getX() + dx, y, center.getZ() + dz);
                var state = level.getBlockState(pos);
                boolean allowed = switch (terrain) {
                    case "flat", "cover" -> state.is(net.minecraft.world.level.block.Blocks.STONE);
                    case "steps" -> state.is(net.minecraft.world.level.block.Blocks.STONE)
                            || state.is(net.minecraft.world.level.block.Blocks.STONE_BRICKS);
                    case "natural" -> state.is(net.minecraft.world.level.block.Blocks.GRASS_BLOCK)
                            || state.is(net.minecraft.world.level.block.Blocks.DIRT)
                            || state.is(net.minecraft.world.level.block.Blocks.SAND);
                    case "nether" -> state.is(net.minecraft.world.level.block.Blocks.NETHERRACK)
                            || state.is(net.minecraft.world.level.block.Blocks.SOUL_SAND)
                            || state.is(net.minecraft.world.level.block.Blocks.BASALT);
                    case "end" -> state.is(net.minecraft.world.level.block.Blocks.END_STONE);
                    default -> false;
                };
                if (!allowed) continue;
                if (!level.getBlockState(pos.above()).isAir()) continue;
                if (!level.getBlockState(pos.above(2)).isAir()) continue;
                return y;
            }
            return Integer.MIN_VALUE;
        }

        private void recordMovementTrajectory(ServerLevel level, long now, EntityMaid maid,
                                              List<EntityMaid> visibleMaids, Vec3 destination,
                                              CommanderController.Status status) {
            try {
                List<EntityMaid> sorted = new ArrayList<>(visibleMaids);
                sorted.sort(java.util.Comparator.comparing(m -> m.getUUID().toString()));
                CommanderScope scope = commander.scope();
                CommanderFeatures.DecisionFeatures features = CommanderFeatures.compute(
                        level, scope, sorted, List.of());
                Vec3 centroid = Vec3.ZERO;
                for (EntityMaid member : sorted) centroid = centroid.add(member.position());
                if (!sorted.isEmpty()) centroid = centroid.scale(1.0 / sorted.size());
                double[] nn2 = CommanderNn2Features.build(maid, sorted, List.of(),
                        features, null);
                StringBuilder record = new StringBuilder();
                record.append("{\"schemaVersion\":2,\"scope\":\"").append(id).append('"')
                        .append(",\"mode\":\"movement\",\"terrain\":\"").append(terrain).append('"')
                        .append(",\"decision\":").append(movementTrajectoryIndex++)
                        .append(",\"tick\":").append(now)
                        .append(",\"dimension\":\"").append(level.dimension().location()).append('"')
                        .append(",\"centroid\":").append(vec(centroid))
                        .append(",\"enemies\":0,\"target\":null,\"maids\":[{")
                        .append("\"uuid\":\"").append(maid.getUUID()).append('"')
                        .append(",\"pos\":").append(vec(maid.position()))
                        .append(",\"health\":").append(maid.getHealth())
                        .append(",\"maxHealth\":").append(maid.getMaxHealth())
                        .append(",\"role\":\"move\"")
                        .append(",\"order\":\"MOVE\"")
                        .append(",\"dest\":").append(vec(destination))
                        .append(",\"status\":\"").append(status).append('"')
                        .append(",\"mask\":").append(features.maskJson(maid.getUUID()))
                        .append(",\"nn2Features\":[");
                for (int f = 0; f < nn2.length; f++) {
                    if (f > 0) record.append(',');
                    record.append(nn2[f]);
                }
                record.append("],\"candidates\":")
                        .append(features.candidatesJson(maid.getUUID()))
                        .append("}],\"enemyFeatures\":[]}");
                java.nio.file.Files.writeString(
                        java.nio.file.Path.of("commander_trajectory.jsonl"),
                        record + System.lineSeparator(),
                        java.nio.charset.StandardCharsets.UTF_8,
                        java.nio.file.StandardOpenOption.CREATE,
                        java.nio.file.StandardOpenOption.APPEND);
            } catch (RuntimeException | java.io.IOException e) {
                MaidMind.LOGGER.warn("[MoveArena {}] trajectory write failed: {}", id, e.toString());
            }
        }

        private static double horizontalDistance(Vec3 a, Vec3 b) {
            double dx = a.x - b.x;
            double dz = a.z - b.z;
            return Math.sqrt(dx * dx + dz * dz);
        }

        private static String vec(Vec3 v) {
            return "[" + v.x + "," + v.y + "," + v.z + "]";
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
            lastDamageDealtTick = episodeStartTick;
            stallBreakIssued = false;
            stallBreakTick = -1;
            stallRepositionUntilTick = -1;
            int floorY = center.getY() - 1;
            AABB box = arenaBox();
            for (UUID id : memberIds) {
                Entity e = level.getEntity(id);
                if (e != null) e.discard();
            }
            maidIds.clear();
            enemyIds.clear();
            memberIds.clear();
            moveStates.clear();
            level.getEntitiesOfClass(Arrow.class, box).forEach(Entity::discard);
            level.getEntitiesOfClass(
                    com.github.tartaricacid.touhoulittlemaid.entity.item.EntityTombstone.class,
                    box).forEach(Entity::discard);
            // Remove unregistered maids/enemies left inside this box from
            // earlier sessions (or otherwise unregistered). Entities registered
            // to another running arena and anything outside the box are untouched.
            discardUnregisteredCombatants(level, box);
            if (movementArena) {
                resetMovementEpisode(level, reason, floorY);
                return;
            }
            double spawnOffset = HALF * 0.625;
            double spawnSpacing = 3.5 * (HALF / 20.0);
            for (int i = 0; i < maidCount; i++) {
                EntityMaid maid = spawnMaid(level, new Vec3(center.getX() - spawnOffset, floorY + 1,
                        center.getZ() + (i - (maidCount - 1) / 2.0) * spawnSpacing),
                        armWeaponId, secondaryWeaponId);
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
            double enemyMaxHealthTotal = 0.0;
            for (UUID enemyId : enemyIds) {
                if (level.getEntity(enemyId) instanceof LivingEntity living) {
                    enemyMaxHealthTotal += Math.max(0.0, living.getMaxHealth());
                }
            }
            double maidMaxHealthTotal = 0.0;
            for (UUID maidId : maidIds) {
                if (level.getEntity(maidId) instanceof EntityMaid maid) {
                    maidMaxHealthTotal += Math.max(0.0, maid.getMaxHealth());
                }
            }
            CommanderOutcomeStats.INSTANCE.onEpisodeStart(
                    id, episode, episodeStartTick, enemyMaxHealthTotal, maidMaxHealthTotal);
            MaidMind.LOGGER.info("[Arena {}] episode {} started reason={} maids={} enemies={} type={} loadout={} weapon={} secondary={}",
                    id, episode, reason, maidCount, spawned, enemyTypeId, loadout.id(),
                    armWeaponId, secondaryWeaponId);
        }
    }

    private static boolean isEnemy(LivingEntity e) {
        return e instanceof Enemy || e.getType().getCategory() == MobCategory.MONSTER;
    }

    /** Configured default arena/debug loadout preset; invalid values fall back to tier1. */
    public static ArenaLoadout configuredLoadout() {
        try {
            return ArenaLoadout.parse(
                    MaidMindConfig.COMMANDER_ARENA_LOADOUT.get(), ArenaLoadout.TIER1);
        } catch (RuntimeException e) {
            return ArenaLoadout.TIER1;
        }
    }

    /** Resolve an explicit loadout name, or the configured default when null/empty. */
    public static ArenaLoadout resolveLoadout(String name) {
        if (name == null || name.trim().isEmpty()) return configuredLoadout();
        return ArenaLoadout.parse(name, configuredLoadout());
    }

    /** Resolve an optional requested arm id to the selected loadout's primary weapon. */
    public static ResourceLocation resolvePrimaryWeaponId(ResourceLocation requested,
                                                           ArenaLoadout loadout) {
        if (requested != null) return requested;
        ArenaLoadout effective = loadout == null ? configuredLoadout() : loadout;
        if (effective == ArenaLoadout.TIER1
                && ForgeRegistries.ITEMS.getValue(TIER1_PRIMARY_WEAPON) != null) {
            return TIER1_PRIMARY_WEAPON;
        }
        if (ForgeRegistries.ITEMS.getValue(DEFAULT_ARM_WEAPON) != null) {
            return DEFAULT_ARM_WEAPON;
        }
        if (ForgeRegistries.ITEMS.getValue(TIER1_PRIMARY_WEAPON) != null) {
            return TIER1_PRIMARY_WEAPON;
        }
        return new ResourceLocation("minecraft", "bow");
    }

    /** Resolve an optional requested arm id to the configured default primary gun. */
    public static ResourceLocation resolveArmWeaponId(ResourceLocation requested) {
        return resolvePrimaryWeaponId(requested, configuredLoadout());
    }

    /**
     * Tier-1 secondary for a tier-1 primary (the other tier-1 gun when the
     * primary is the secondary itself), otherwise the legacy cross-class
     * default. Returns null when the secondary item is not registered.
     */
    public static ResourceLocation resolveSecondaryWeaponId(ResourceLocation primaryArmId,
                                                             ArenaLoadout loadout) {
        ArenaLoadout effective = loadout == null ? configuredLoadout() : loadout;
        ResourceLocation primary = resolvePrimaryWeaponId(primaryArmId, effective);
        if (effective == ArenaLoadout.TIER1) {
            ResourceLocation candidate = TIER1_SECONDARY_WEAPON;
            if (candidate.equals(primary)) candidate = TIER1_PRIMARY_WEAPON;
            if (candidate.equals(primary)
                    || ForgeRegistries.ITEMS.getValue(candidate) == null) return null;
            return candidate;
        }
        boolean beamPrimary = CommanderFeatures.weaponProfileById(primary).damageClass()
                == CommanderFeatures.DamageClass.BEAM;
        ResourceLocation candidate = beamPrimary ? DEFAULT_NORMAL_WEAPON : DEFAULT_ARM_WEAPON;
        if (candidate.equals(primary)) {
            candidate = beamPrimary ? DEFAULT_ARM_WEAPON : DEFAULT_NORMAL_WEAPON;
        }
        if (ForgeRegistries.ITEMS.getValue(candidate) == null) return null;
        return candidate;
    }

    /**
     * Secondary ranged weapon for a legacy/default primary arm: the other
     * damage-class default. A beam primary carries the normal-bullet AK-47;
     * any non-beam primary (including an explicit bow) carries the beam rifle.
     * Returns null when that secondary item is not registered (for example
     * without the optional ResurrectTF jar).
     */
    public static ResourceLocation resolveSecondaryWeaponId(ResourceLocation primaryArmId) {
        return resolveSecondaryWeaponId(primaryArmId, ArenaLoadout.DEFAULT);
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
     * Fresh commander maid with an optional arena ranged primary override.
     * A null primary selects the configured default loadout (tier1 by default);
     * explicit primaries keep the legacy cross-class secondary. The maid also
     * receives a TF melee weapon, vanilla shield, full TF army armor, bandages,
     * ammo for both ranged weapons, and food.
     */
    public static EntityMaid spawnMaid(ServerLevel level, Vec3 pos, ResourceLocation armWeaponId) {
        ArenaLoadout loadout = armWeaponId == null
                ? configuredLoadout() : ArenaLoadout.DEFAULT;
        ResourceLocation primary = resolvePrimaryWeaponId(armWeaponId, loadout);
        return spawnMaid(level, pos, primary, resolveSecondaryWeaponId(primary, loadout));
    }

    /**
     * Fresh commander maid with explicit primary/secondary ranged weapons and
     * the rest of the TF loadout (tempered sword, shield, army armor, bandages,
     * matching ammo and golden apples).
     */
    public static EntityMaid spawnMaid(ServerLevel level, Vec3 pos,
                                       ResourceLocation primaryArmId,
                                       ResourceLocation secondaryArmId) {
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
        ResourceLocation effectiveArm = resolvePrimaryWeaponId(primaryArmId, configuredLoadout());
        Item armWeapon = ForgeRegistries.ITEMS.getValue(effectiveArm);
        if (armWeapon == null) {
            MaidMind.LOGGER.warn("[Arena] unknown arm weapon id {}, falling back to bow",
                    effectiveArm);
            effectiveArm = new ResourceLocation("minecraft", "bow");
            armWeapon = Items.BOW;
        }
        ResourceLocation secondaryArm = secondaryArmId;
        if (secondaryArm != null && secondaryArm.equals(effectiveArm)) secondaryArm = null;
        var inv = maid.getMaidInv();
        int appleSlot = Math.max(0, inv.getSlots() - 1);
        int bandageSlot = Math.max(0, appleSlot - 1);
        StringBuilder ammoLog = new StringBuilder();
        List<String> armLogIds = new ArrayList<>();
        Item secondaryWeapon = secondaryArm == null || secondaryArm.equals(effectiveArm)
                ? null : ForgeRegistries.ITEMS.getValue(secondaryArm);
        int ammoGroups = TfGunSupport.ammoItemsFor(new ItemStack(armWeapon)).size();
        if (secondaryWeapon != null) {
            ammoGroups += TfGunSupport.ammoItemsFor(new ItemStack(secondaryWeapon)).size();
        }
        int weaponSlots = secondaryWeapon == null ? 1 : 2;
        int ammoSlotBudget = Math.max(1,
                (bandageSlot - weaponSlots) / Math.max(1, ammoGroups));
        int nextSlot = stockWeapon(inv, 0, bandageSlot, effectiveArm, ammoLog, armLogIds,
                ammoSlotBudget);
        if (secondaryArm != null && !secondaryArm.equals(effectiveArm)) {
            stockWeapon(inv, nextSlot, bandageSlot, secondaryArm, ammoLog, armLogIds,
                    ammoSlotBudget);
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
     * {@code reserveStart}. Each ammo item receives up to {@code slotBudget}
     * slots: normal ammo gets sixteen full stacks worth of items (boxrifle is
     * a single-item ammo, so sixteen items), while boxenergy gets thirty-two
     * total copies packed across its slots so the slot-limited maid inventory
     * still keeps the dual-weapon loadout. Returns the next unused slot.
     */
    private static int stockWeapon(net.minecraftforge.items.ItemStackHandler inv, int slot,
                                   int reserveStart, ResourceLocation weaponId,
                                   StringBuilder ammoLog, List<String> weaponLog,
                                   int slotBudget) {
        Item weapon = ForgeRegistries.ITEMS.getValue(weaponId);
        if (weapon == null || slot >= reserveStart) return slot;
        ItemStack weaponStack = new ItemStack(weapon);
        inv.insertItem(slot++, weaponStack, false);
        weaponLog.add(weaponId.toString());
        for (Item ammo : TfGunSupport.ammoItemsFor(weaponStack)) {
            int maxStack = Math.max(1, Math.min(64, ammo.getMaxStackSize()));
            ResourceLocation ammoId = ForgeRegistries.ITEMS.getKey(ammo);
            boolean isBoxEnergy = ammoId != null
                    && "resurrecttf".equals(ammoId.getNamespace())
                    && "boxenergy".equals(ammoId.getPath());
            int desiredTotal = isBoxEnergy ? BOXENERGY_COPIES : ARM_AMMO_STACKS * maxStack;
            int placements = Math.min(Math.max(1, slotBudget),
                    isBoxEnergy ? BOXENERGY_COPIES : ARM_AMMO_STACKS);
            int perSlot = (desiredTotal + placements - 1) / placements;
            int remaining = desiredTotal;
            for (int i = 0; i < placements && slot < reserveStart && remaining > 0; i++) {
                int count = Math.min(perSlot, remaining);
                remaining -= count;
                // Direct slot set allows singleton ammo (boxenergy) to be
                // packed across a bounded number of slots without losing the
                // requested total copies.
                inv.setStackInSlot(slot++, new ItemStack(ammo, count));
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
