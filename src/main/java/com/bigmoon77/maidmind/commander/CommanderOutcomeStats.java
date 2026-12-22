package com.bigmoon77.maidmind.commander;

import com.bigmoon77.maidmind.MaidMind;
import com.bigmoon77.maidmind.commander.CommanderFeatures.DamageClass;
import com.github.tartaricacid.touhoulittlemaid.entity.passive.EntityMaid;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.phys.Vec3;
import net.minecraftforge.registries.ForgeRegistries;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.HashSet;
import java.util.UUID;

/**
 * Bounded, online outcome statistics for commander orders.
 *
 * <p>The arena commander re-issues one order per maid every 40 ticks. This
 * class remembers which order role (engage melee / engage ranged / defend /
 * heal / move / guard / retreat / rally-hold) each arena maid was carrying,
 * together with the kinds of 敵 present at decision time and whether her own
 * cell was 物陰 (hidden: no 見られ度 from ranged 敵) or 見られ (seen). Damage,
 * defeats, shield blocks, shots and consumables observed in between are
 * attributed to that key, so the record stays a fixed 8 x 3 x 2 = 48 key
 * table instead of one line per decision. Aggregates are kept in memory
 * (sum/sum-of-squares, so mean and standard deviation are online) and are
 * flushed to JSON files; nothing is ever appended per decision except the
 * 1-in-50 spot-check sample.
 *
 * <p>Files are resolved relative to the server working directory, which the
 * Forge run configuration pins to {@code run/}: {@code run/commander_stats.json}
 * (overwritten), {@code run/commander_episodes.jsonl} (one line per arena
 * episode end) and {@code run/commander_samples.jsonl} (1 in 50 decisions).
 *
 * <p>Observation limits are documented in {@code docs/commander_outcome_stats.md}.
 */
public final class CommanderOutcomeStats {
    /** One raw per-decision sample out of every N decision intervals. */
    public static final int SAMPLE_EVERY = 50;

    private static final String[] ROLES = {
            "engage_melee", "engage_ranged", "defend", "heal",
            "move", "guard", "retreat", "rally_hold"
    };
    private static final String[] ENEMY_KINDS = {"melee", "ranged", "none"};
    private static final String[] VISIBILITY = {"hidden", "seen"};
    private static final int KIND_NONE = 2;
    private static final int KIND_MELEE = 0;
    private static final int KIND_RANGED = 1;
    private static final int VIS_HIDDEN = 0;
    private static final int VIS_SEEN = 1;
    private static final int KEY_COUNT = ROLES.length * ENEMY_KINDS.length * VISIBILITY.length;

    /**
     * Singleton must be declared after the key-table constants above:
     * static fields initialize in textual order, and the constructor sizes
     * {@link #buckets} from {@link #KEY_COUNT}. Declaring it first used to
     * create a zero-length bucket array and crash the first arena order.
     */
    public static final CommanderOutcomeStats INSTANCE = new CommanderOutcomeStats();

    private static final Path EPISODE_FILE = Path.of("commander_episodes.jsonl");
    private static final Path STATS_FILE = Path.of("commander_stats.json");
    private static final Path SAMPLE_FILE = Path.of("commander_samples.jsonl");

    /** Entry cap for the weapon x enemy-type effectiveness table (including overflow). */
    public static final int MAX_WEAPON_TABLE_ENTRIES = 256;
    /** Entry cap for observed damage-received-per-hit stats keyed by enemy entity type. */
    public static final int MAX_ENEMY_DAMAGE_TABLE_ENTRIES = 256;
    private static final String OVERFLOW_WEAPON_ID = "overflow";
    private static final String OVERFLOW_ENEMY_TYPE = "overflow";
    private static final String OVERFLOW_WEAPON_KEY = OVERFLOW_WEAPON_ID + '\u0000' + OVERFLOW_ENEMY_TYPE;

    /**
     * Bounded per weapon-item-id x enemy-entity-type-id effectiveness bucket.
     * Arrows/ammo consumption is not observable on these hit events, so only
     * landed attacks, observed actual damage and kills are accumulated.
     */
    static final class WeaponAggregate {
        private final String weaponId;
        private final String enemyType;
        private long attacks;
        private double actualDamage;
        private long kills;

        private WeaponAggregate(String weaponId, String enemyType) {
            this.weaponId = weaponId;
            this.enemyType = enemyType;
        }

        void addDamage(float amount) {
            if (amount <= 0.0F || Float.isNaN(amount) || Float.isInfinite(amount)) return;
            attacks++;
            actualDamage += amount;
        }

        String toJson() {
            CommanderFeatures.WeaponProfile profile =
                    safeWeaponProfile(weaponId);
            return "{\"weaponId\":\"" + weaponId + "\""
                    + ",\"enemyType\":\"" + enemyType + "\""
                    + ",\"damageClass\":\"" + profile.damageClass().jsonName() + "\""
                    + ",\"hasSpecialAction\":" + profile.hasSpecialAction()
                    + ",\"costPerShot\":\"" + safeJson(profile.costPerShot()) + "\""
                    + ",\"attacks\":" + attacks
                    + ",\"actualDamage\":" + actualDamage
                    + ",\"kills\":" + kills
                    + ",\"meanActualDamagePerHit\":"
                    + (attacks == 0 ? 0.0 : actualDamage / attacks)
                    + '}';
        }
    }

    /** Last observed main-hand item + observed holding-change count per maid. */
    private static final class HoldingState {
        private String lastWeaponId;
        private long switches;

        private HoldingState(String lastWeaponId) {
            this.lastWeaponId = lastWeaponId;
        }
    }

    /** Online sum/sum-of-squares aggregate (mean and sample std-dev). */
    static final class Aggregate {
        private long count;
        private double sum;
        private double sumOfSquares;
        private double minimum = Double.POSITIVE_INFINITY;
        private double maximum = Double.NEGATIVE_INFINITY;

        void add(double value) {
            if (Double.isNaN(value) || Double.isInfinite(value)) return;
            count++;
            sum += value;
            sumOfSquares += value * value;
            minimum = Math.min(minimum, value);
            maximum = Math.max(maximum, value);
        }

        long count() { return count; }
        double sum() { return sum; }
        double mean() { return count == 0 ? 0.0 : sum / count; }

        double stdDev() {
            if (count < 2) return 0.0;
            double mean = mean();
            double variance = (sumOfSquares - count * mean * mean) / (count - 1);
            return Math.sqrt(Math.max(0.0, variance));
        }

        double minimum() { return count == 0 ? 0.0 : minimum; }
        double maximum() { return count == 0 ? 0.0 : maximum; }

        String toJson() {
            return "{\"count\":" + count
                    + ",\"sum\":" + sum
                    + ",\"mean\":" + mean()
                    + ",\"stdDev\":" + stdDev()
                    + ",\"min\":" + minimum()
                    + ",\"max\":" + maximum()
                    + "}";
        }
    }

    /** Per-role horizontal destination offset summary relative to the maid at order issue. */
    static final class RoleDestinationSpread {
        long samples;
        double sumDx;
        double sumDz;
        double sumDx2;
        double sumDz2;

        void add(Vec3 destination, EntityMaid maid) {
            if (destination == null || maid == null) return;
            double dx = destination.x - maid.getX();
            double dz = destination.z - maid.getZ();
            if (!Double.isFinite(dx) || !Double.isFinite(dz)) return;
            samples++;
            sumDx += dx;
            sumDz += dz;
            sumDx2 += dx * dx;
            sumDz2 += dz * dz;
        }

        String toJson(String role) {
            double meanDx = samples == 0 ? 0.0 : sumDx / samples;
            double meanDz = samples == 0 ? 0.0 : sumDz / samples;
            double varX = samples == 0 ? 0.0
                    : Math.max(0.0, sumDx2 / samples - meanDx * meanDx);
            double varZ = samples == 0 ? 0.0
                    : Math.max(0.0, sumDz2 / samples - meanDz * meanDz);
            double rms = samples == 0 ? 0.0
                    : Math.sqrt(Math.max(0.0, (sumDx2 + sumDz2) / samples));
            return "{\"role\":\"" + role + "\",\"samples\":" + samples
                    + ",\"meanOffsetX\":" + meanDx
                    + ",\"meanOffsetZ\":" + meanDz
                    + ",\"stdOffsetX\":" + Math.sqrt(varX)
                    + ",\"stdOffsetZ\":" + Math.sqrt(varZ)
                    + ",\"rmsOffset\":" + rms + '}';
        }
    }

    /** Everything observable for one role x 敵 kind x 見られ度 key. */
    static final class Bucket {
        long intervals;
        long ticks;
        long kills;
        long maidDeaths;
        long shotsFired;
        long shotsHit;
        long foodUsed;
        long bandageUsed;
        final Aggregate damageDealt = new Aggregate();
        final Aggregate damageTaken = new Aggregate();
        final Aggregate shieldBlocked = new Aggregate();

        String toJson(int roleIndex, int kindIndex, int visIndex) {
            return "{\"key\":\"" + keyLabel(roleIndex, kindIndex, visIndex) + "\""
                    + ",\"role\":\"" + ROLES[roleIndex] + "\""
                    + ",\"enemyKind\":\"" + ENEMY_KINDS[kindIndex] + "\""
                    + ",\"visibility\":\"" + VISIBILITY[visIndex] + "\""
                    + ",\"intervals\":" + intervals
                    + ",\"ticks\":" + ticks
                    + ",\"kills\":" + kills
                    + ",\"maidDeaths\":" + maidDeaths
                    + ",\"shotsFired\":" + shotsFired
                    + ",\"shotsHit\":" + shotsHit
                    + ",\"foodUsed\":" + foodUsed
                    + ",\"bandageUsed\":" + bandageUsed
                    + ",\"damageDealt\":" + damageDealt.toJson()
                    + ",\"damageTaken\":" + damageTaken.toJson()
                    + ",\"shieldBlocked\":" + shieldBlocked.toJson()
                    + ",\"meanDamageDealtPerInterval\":"
                    + (intervals == 0 ? 0.0 : damageDealt.sum() / intervals)
                    + ",\"meanDamageTakenPerInterval\":"
                    + (intervals == 0 ? 0.0 : damageTaken.sum() / intervals)
                    + ",\"meanTicksPerInterval\":"
                    + (intervals == 0 ? 0.0 : (double) ticks / intervals)
                    + '}';
        }
    }

    /** Per-maid key assignment between two commander decisions. */
    private record Assignment(String arenaId, int keyIndex) {}

    /** Totals accumulated for the currently running episode of one arena. */
    private static final class EpisodeTotals {
        private final int episode;
        private long startTick;
        private double enemyMaxHealthTotal;
        private double maidMaxHealthTotal;
        private double damageDealt;
        private double damageTaken;
        private long kills;
        private long maidDeaths;
        private long bandagesUsed;
        private long applesUsed;
        // Snapshot taken at the previous commander decision so each trajectory
        // row can carry the reward components for its own decision interval.
        private long lastDecisionTick;
        private double lastDamageDealt;
        private double lastDamageTaken;
        private long lastMaidDeaths;
        private long lastBandagesUsed;
        private long lastApplesUsed;
        private long lastKills;
        // Reward v1 incremental state.
        private final Set<Long> intervalDamageTicks = new HashSet<>();
        private long lastDamageTick = -1L;
        private long episodeDamageTickCount;
        private long lastStagnationReferenceTick;
        private long stagnationWindowsSinceDamage;
        private long totalStagnationWindows;

        private EpisodeTotals(int episode) { this.episode = episode; }

        private void snapshotDecision(long tick) {
            lastDecisionTick = tick;
            lastDamageDealt = damageDealt;
            lastDamageTaken = damageTaken;
            lastMaidDeaths = maidDeaths;
            lastBandagesUsed = bandagesUsed;
            lastApplesUsed = applesUsed;
            lastKills = kills;
            intervalDamageTicks.clear();
        }

        private void recordDamageTick(long tick) {
            intervalDamageTicks.add(tick);
            if (tick != lastDamageTick) {
                episodeDamageTickCount++;
                lastDamageTick = tick;
            }
            // Enemy HP decreased on this tick: restart the stagnation gap.
            lastStagnationReferenceTick = Math.max(lastStagnationReferenceTick, tick);
            stagnationWindowsSinceDamage = 0L;
        }

        /** Count and return newly completed 100-tick no-damage windows. */
        private long accrueStagnation(long tick) {
            if (tick <= lastStagnationReferenceTick) return 0L;
            long windows = (tick - lastStagnationReferenceTick)
                    / CommanderRewardV1.STAGNATION_WINDOW_TICKS;
            if (windows <= stagnationWindowsSinceDamage) return 0L;
            long newly = windows - stagnationWindowsSinceDamage;
            stagnationWindowsSinceDamage = windows;
            totalStagnationWindows += newly;
            return newly;
        }
    }

    private final Bucket[] buckets = new Bucket[KEY_COUNT];
    private final RoleDestinationSpread[] destinationSpreads = new RoleDestinationSpread[ROLES.length];
    private final Map<UUID, Assignment> assignments = new HashMap<>();
    private final Map<String, EpisodeTotals> episodes = new HashMap<>();
    /** Latest per-decision reward v0 components JSON (scope -> components). */
    private final Map<String, String> latestDecisionReward = new HashMap<>();
    /** Latest per-decision reward v1 components JSON (scope -> components). */
    private final Map<String, String> latestDecisionRewardV1 = new HashMap<>();
    private final Map<String, WeaponAggregate> weaponTable = new LinkedHashMap<>();
    /** Observed melee/attack damage received per hit, keyed by enemy entity type id. */
    private final Map<String, Aggregate> damageTakenByEnemyType = new LinkedHashMap<>();
    private final Map<UUID, HoldingState> holdingStates = new HashMap<>();
    private long lastTick;

    private boolean sampling;
    private String pendingScope = "global";
    private long pendingDecision;
    private long pendingTick;
    private final List<String> pendingMaids = new ArrayList<>();

    private long episodesCompleted;
    private long episodeWins;
    private long episodeLosses;
    private long episodeStalemates;
    private long stallBreaks;

    private CommanderOutcomeStats() {
        for (int i = 0; i < buckets.length; i++) buckets[i] = new Bucket();
        for (int i = 0; i < destinationSpreads.length; i++) {
            destinationSpreads[i] = new RoleDestinationSpread();
        }
    }

    // ---------------------------------------------------------------- keying

    private static int roleIndex(String role) {
        if (role == null) return 7;
        return switch (role) {
            case "engage" -> 0;
            case "engage-ranged" -> 1;
            case "defend" -> 2;
            case "heal" -> 3;
            case "move", "manual" -> 4;
            case "guard" -> 5;
            case "retreat" -> 6;
            default -> 7;
        };
    }

    private static int keyIndex(int roleIndex, int kindIndex, int visIndex) {
        return (roleIndex * ENEMY_KINDS.length + kindIndex) * VISIBILITY.length + visIndex;
    }

    private static String keyLabel(int roleIndex, int kindIndex, int visIndex) {
        return ROLES[roleIndex] + '/' + ENEMY_KINDS[kindIndex] + '/' + VISIBILITY[visIndex];
    }

    // ----------------------------------------------------------- decisions

    /**
     * Start recording one commander decision. Only every {@link #SAMPLE_EVERY}th
     * decision keeps a raw per-maid breakdown; the aggregate path is unaffected.
     */
    public void beginDecision(String scopeId, long decisionIndex, long tick) {
        try {
            String scope = scopeId == null ? "global" : scopeId;
            EpisodeTotals totals = episodes.get(scope);
            if (totals != null) {
                long elapsedTicks = Math.max(0L, tick - totals.lastDecisionTick);
                long totalElapsedTicks = elapsedTicks;
                CommanderRewardV0.Components components = CommanderRewardV0.decisionInterval(
                        elapsedTicks,
                        totals.damageDealt - totals.lastDamageDealt,
                        totals.damageTaken - totals.lastDamageTaken,
                        totals.maidDeaths - totals.lastMaidDeaths,
                        (int) Math.max(0L, totals.bandagesUsed - totals.lastBandagesUsed),
                        (int) Math.max(0L, totals.applesUsed - totals.lastApplesUsed),
                        totals.enemyMaxHealthTotal,
                        totals.maidMaxHealthTotal);
                latestDecisionReward.put(scope, components.toJson());
                long stagnationWindows = totals.accrueStagnation(tick);
                CommanderRewardV1.Components v1 = CommanderRewardV1.decisionInterval(
                        totalElapsedTicks,
                        totals.intervalDamageTicks.size(),
                        stagnationWindows,
                        totals.damageDealt - totals.lastDamageDealt,
                        totals.kills - totals.lastKills,
                        totals.damageTaken - totals.lastDamageTaken,
                        totals.maidDeaths - totals.lastMaidDeaths,
                        (int) Math.max(0L, totals.bandagesUsed - totals.lastBandagesUsed),
                        (int) Math.max(0L, totals.applesUsed - totals.lastApplesUsed),
                        totals.enemyMaxHealthTotal,
                        totals.maidMaxHealthTotal);
                latestDecisionRewardV1.put(scope, v1.toJson());
                totals.snapshotDecision(tick);
            }
            sampling = decisionIndex % SAMPLE_EVERY == 0;
            pendingScope = scope;
            pendingDecision = decisionIndex;
            pendingTick = tick;
            pendingMaids.clear();
        } catch (RuntimeException e) {
            reportFailure("beginDecision", e);
        }
    }

    /** Reward v0 components accumulated since the previous decision for one scope. */
    public String latestDecisionRewardJson(String scopeId) {
        String scope = scopeId == null ? "global" : scopeId;
        String value = latestDecisionReward.get(scope);
        return value == null
                ? new CommanderRewardV0.Components(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0).toJson()
                : value;
    }

    /** Reward v1 components accumulated since the previous decision for one scope. */
    public String latestDecisionRewardV1Json(String scopeId) {
        String scope = scopeId == null ? "global" : scopeId;
        String value = latestDecisionRewardV1.get(scope);
        return value == null
                ? new CommanderRewardV1.Components(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0).toJson()
                : value;
    }

    /**
     * Attribute the order just issued to its key. Orders for maids outside a
     * running arena are not recorded: global play is far too noisy to mix into
     * arena statistics (see the docs), so such a maid simply loses her
     * assignment and stops contributing.
     */
    public void onOrderIssued(EntityMaid maid, CommanderCommand command) {
        try {
            if (maid == null || command == null || maid.level().isClientSide()) return;
            String arenaId = ArenaController.INSTANCE.arenaIdFor(maid);
            if (arenaId == null || !(maid.level() instanceof ServerLevel level)) {
                assignments.remove(maid.getUUID());
                holdingStates.remove(maid.getUUID());
                return;
            }
            int[] classification = classify(level, maid);
            int roleIndex = roleIndex(command.role());
            int keyIndex = keyIndex(roleIndex, classification[0], classification[1]);
            if (keyIndex < 0 || keyIndex >= buckets.length) return;
            assignments.put(maid.getUUID(), new Assignment(arenaId, keyIndex));
            destinationSpreads[roleIndex].add(command.destination(), maid);
            traceHolding(maid);
            Bucket bucket = buckets[keyIndex];
            bucket.intervals++;
            if (sampling) {
                pendingMaids.add("{\"uuid\":\"" + maid.getUUID() + "\""
                        + ",\"role\":\"" + ROLES[roleIndex] + "\""
                        + ",\"enemyKind\":\"" + ENEMY_KINDS[classification[0]] + "\""
                        + ",\"visibility\":\"" + VISIBILITY[classification[1]] + "\""
                        + ",\"key\":\"" + keyLabel(roleIndex, classification[0], classification[1]) + "\""
                        + ",\"bucketIntervals\":" + bucket.intervals
                        + ",\"bucketTicks\":" + bucket.ticks
                        + ",\"bucketDamageDealtSum\":" + bucket.damageDealt.sum()
                        + ",\"bucketDamageTakenSum\":" + bucket.damageTaken.sum()
                        + ",\"bucketKills\":" + bucket.kills
                        + ",\"bucketMaidDeaths\":" + bucket.maidDeaths
                        + '}');
            }
        } catch (RuntimeException e) {
            reportFailure("onOrderIssued", e);
        }
    }

    /** Flush the 1-in-50 raw decision sample, if this decision was sampled. */
    public void endDecision() {
        try {
            if (!sampling || pendingMaids.isEmpty()) {
                pendingMaids.clear();
                return;
            }
            StringBuilder line = new StringBuilder();
            line.append("{\"schemaVersion\":1,\"kind\":\"decisionSample\"")
                    .append(",\"scope\":\"").append(pendingScope).append('"')
                    .append(",\"decision\":").append(pendingDecision)
                    .append(",\"tick\":").append(pendingTick)
                    .append(",\"maids\":[");
            for (int i = 0; i < pendingMaids.size(); i++) {
                if (i > 0) line.append(',');
                line.append(pendingMaids.get(i));
            }
            line.append("]}");
            pendingMaids.clear();
            append(SAMPLE_FILE, line.toString());
        } catch (RuntimeException e) {
            pendingMaids.clear();
            reportFailure("endDecision", e);
        }
    }

    /**
     * Enemy kind present and 見られ度 bucket of the maid's own position.
     * 物陰 means no ranged 敵 has 見通し to her; cells from the observation
     * grid use the same rule with {@code rangedExposure == 0}.
     */
    private static int[] classify(ServerLevel level, EntityMaid maid) {
        List<LivingEntity> enemies = ArenaController.INSTANCE.registeredEnemiesFor(maid);
        int rangedTotal = 0;
        int rangedSeen = 0;
        boolean anyEnemy = false;
        Vec3 eye = maid.getEyePosition();
        for (LivingEntity enemy : enemies) {
            anyEnemy = true;
            if (!CommanderFeatures.isRangedEnemy(enemy)) continue;
            rangedTotal++;
            if (CommanderFeatures.hasLineOfSight(level, enemy, eye)) rangedSeen++;
        }
        int kind = rangedTotal > 0 ? KIND_RANGED : anyEnemy ? KIND_MELEE : KIND_NONE;
        int visibility = rangedSeen > 0 ? VIS_SEEN : VIS_HIDDEN;
        return new int[]{kind, visibility};
    }

    // -------------------------------------------------------------- ticking

    /** Count one tick for every arena maid still carrying a live order. */
    public void tick(MinecraftServer server) {
        try {
            if (server == null) return;
            lastTick = server.overworld().getGameTime();
            if (assignments.isEmpty()) return;
            for (Map.Entry<UUID, Assignment> entry : assignments.entrySet()) {
                if (!CommanderController.INSTANCE.hasActiveOrder(entry.getKey())) continue;
                int keyIndex = entry.getValue().keyIndex();
                if (keyIndex < 0 || keyIndex >= buckets.length) continue;
                buckets[keyIndex].ticks++;
                EntityMaid maid = findMaid(server, entry.getKey());
                if (maid != null) traceHolding(maid);
            }
        } catch (RuntimeException e) {
            reportFailure("tick", e);
        }
    }

    // --------------------------------------------------------------- events

    /**
     * Damage this arena maid dealt to a registered arena 敵. The weapon
     * effectiveness table attributes the hit to the attacker's main-hand item
     * at the hurt event and to the target's entity type.
     */
    public void onDamageDealt(EntityMaid attacker, LivingEntity victim, float amount) {
        try {
            if (amount <= 0.0F || attacker == null || victim == null) return;
            if (ArenaController.INSTANCE.isRegisteredArenaEnemy(victim)) {
                ArenaController.INSTANCE.onArenaDamageDealt(attacker, victim);
            }
            Bucket bucket = bucketFor(attacker);
            if (bucket == null || !ArenaController.INSTANCE.isRegisteredArenaEnemy(victim)) return;
            bucket.damageDealt.add(amount);
            EpisodeTotals totals = episodeTotals(attacker);
            if (totals != null) {
                totals.damageDealt += amount;
                totals.recordDamageTick(attacker.level().getGameTime());
            }
            traceHolding(attacker);
            weaponAggregate(weaponId(attacker.getMainHandItem()), enemyTypeId(victim))
                    .addDamage(amount);
        } catch (RuntimeException e) {
            reportFailure("onDamageDealt", e);
        }
    }

    /** Damage this arena maid received from any source. */
    public void onDamageTaken(EntityMaid maid, float amount) {
        onDamageTaken(maid, amount, null);
    }

    /**
     * Damage this arena maid received, optionally attributed to the attacking
     * enemy entity. The order-key table still records all received damage,
     * while the per-enemy-type table records only hits from a hostile attacker
     * so observation features can learn actual per-type hit damage even when
     * the attacker's ATTACK_DAMAGE attribute is absent or misleading.
     */
    public void onDamageTaken(EntityMaid maid, float amount, Entity source) {
        try {
            if (amount <= 0.0F || maid == null) return;
            Bucket bucket = bucketFor(maid);
            if (bucket == null) return;
            bucket.damageTaken.add(amount);
            EpisodeTotals totals = episodeTotals(maid);
            if (totals != null) totals.damageTaken += amount;
            if (source instanceof LivingEntity enemy
                    && ArenaController.INSTANCE.isRegisteredArenaEnemy(enemy)) {
                String type = enemyTypeId(enemy);
                if (damageTakenByEnemyType.size() < MAX_ENEMY_DAMAGE_TABLE_ENTRIES
                        || damageTakenByEnemyType.containsKey(type)) {
                    damageTakenByEnemyType.computeIfAbsent(type, ignored -> new Aggregate())
                            .add(amount);
                }
                CommanderNn2Outcome.recordDamageTakenHit(maid, amount);
            }
        } catch (RuntimeException e) {
            reportFailure("onDamageTaken", e);
        }
    }

    /** Observed damage received per hit for one enemy entity type id. */
    public record EnemyDamageStats(long hits, double mean, double max) {
        static final EnemyDamageStats NONE = new EnemyDamageStats(0L, 0.0, 0.0);
    }

    /**
     * Observation-only statistics of damage received per landed hit from one
     * enemy type. Returns zeroed stats when no hit from that type was observed.
     */
    public EnemyDamageStats enemyDamageStatsFor(String enemyType) {
        try {
            if (enemyType == null || enemyType.isEmpty()) return EnemyDamageStats.NONE;
            Aggregate aggregate = damageTakenByEnemyType.get(enemyType);
            if (aggregate == null || aggregate.count() == 0L) return EnemyDamageStats.NONE;
            return new EnemyDamageStats(aggregate.count(), aggregate.mean(), aggregate.maximum());
        } catch (RuntimeException e) {
            reportFailure("enemyDamageStatsFor", e);
            return EnemyDamageStats.NONE;
        }
    }

    /** Registered arena 敵 defeated by this arena maid as the killing blow. */
    public void onKill(EntityMaid attacker, LivingEntity victim) {
        try {
            if (attacker == null) return;
            Bucket bucket = bucketFor(attacker);
            if (bucket == null) return;
            bucket.kills++;
            EpisodeTotals totals = episodeTotals(attacker);
            if (totals != null) totals.kills++;
            if (victim != null) {
                traceHolding(attacker);
                weaponAggregate(weaponId(attacker.getMainHandItem()), enemyTypeId(victim))
                        .kills++;
            }
        } catch (RuntimeException e) {
            reportFailure("onKill", e);
        }
    }

    /** Registered arena maid died; her assignment ends with her. */
    public void onMaidDeath(EntityMaid maid) {
        try {
            if (maid == null) return;
            Bucket bucket = bucketFor(maid);
            if (bucket != null) {
                bucket.maidDeaths++;
                EpisodeTotals totals = episodeTotals(maid);
                if (totals != null) totals.maidDeaths++;
            }
            assignments.remove(maid.getUUID());
        } catch (RuntimeException e) {
            reportFailure("onMaidDeath", e);
        }
    }

    public void onShieldBlock(EntityMaid maid, float blockedDamage) {
        try {
            if (maid == null || blockedDamage <= 0.0F) return;
            Bucket bucket = bucketFor(maid);
            if (bucket != null) bucket.shieldBlocked.add(blockedDamage);
        } catch (RuntimeException e) {
            reportFailure("onShieldBlock", e);
        }
    }

    public void onShotFired(EntityMaid maid) {
        try {
            if (maid == null) return;
            Bucket bucket = bucketFor(maid);
            if (bucket != null) bucket.shotsFired++;
        } catch (RuntimeException e) {
            reportFailure("onShotFired", e);
        }
    }

    public void onShotHit(EntityMaid maid) {
        try {
            if (maid == null) return;
            Bucket bucket = bucketFor(maid);
            if (bucket != null) bucket.shotsHit++;
        } catch (RuntimeException e) {
            reportFailure("onShotHit", e);
        }
    }

    public void onFoodUsed(EntityMaid maid, ItemStack stack) {
        try {
            if (maid == null || stack == null || !stack.isEdible()) return;
            Bucket bucket = bucketFor(maid);
            if (bucket != null) bucket.foodUsed++;
            if (isAppleItem(stack)) {
                EpisodeTotals totals = episodeTotals(maid);
                if (totals != null) totals.applesUsed++;
            }
        } catch (RuntimeException e) {
            reportFailure("onFoodUsed", e);
        }
    }

    private static boolean isAppleItem(ItemStack stack) {
        if (stack == null || stack.isEmpty()) return false;
        try {
            ResourceLocation id = ForgeRegistries.ITEMS.getKey(stack.getItem());
            return id != null && "minecraft".equals(id.getNamespace())
                    && id.getPath().endsWith("apple");
        } catch (RuntimeException ignored) {
            return false;
        }
    }

    /** A ResurrectTF bandage heal applied by the commander heal order. */
    public void onBandageUsed(EntityMaid maid, ItemStack stack) {
        try {
            if (maid == null || stack == null || stack.isEmpty()) return;
            Bucket bucket = bucketFor(maid);
            if (bucket != null) bucket.bandageUsed++;
            EpisodeTotals totals = episodeTotals(maid);
            if (totals != null) totals.bandagesUsed++;
        } catch (RuntimeException e) {
            reportFailure("onBandageUsed", e);
        }
    }

    private Bucket bucketFor(EntityMaid maid) {
        Assignment assignment = assignments.get(maid.getUUID());
        if (assignment == null) return null;
        int index = assignment.keyIndex();
        if (index < 0 || index >= buckets.length) return null;
        return buckets[index];
    }

    private EpisodeTotals episodeTotals(EntityMaid maid) {
        Assignment assignment = assignments.get(maid.getUUID());
        return assignment == null ? null : episodes.get(assignment.arenaId());
    }

    // --------------------------------------------------------------- weapons

    /**
     * Historical mean actual damage per landed hit against one enemy entity
     * type, grouped by weapon damage class (normal/beam/explosive). Classes
     * with no landed hits yet report -1. Observation-only and never throws.
     */
    public Map<String, Double> weaponClassDamageFor(String enemyType) {
        Map<String, Double> result = new LinkedHashMap<>();
        result.put("normal", -1.0);
        result.put("beam", -1.0);
        result.put("explosive", -1.0);
        try {
            if (enemyType == null || enemyType.isEmpty()) return result;
            Map<DamageClass, double[]> totals = new java.util.EnumMap<>(DamageClass.class);
            for (WeaponAggregate entry : weaponTable.values()) {
                if (!enemyType.equals(entry.enemyType)) continue;
                if (OVERFLOW_WEAPON_ID.equals(entry.weaponId)) continue;
                DamageClass damageClass = safeWeaponProfile(entry.weaponId).damageClass();
                if (damageClass != DamageClass.NORMAL
                        && damageClass != DamageClass.BEAM
                        && damageClass != DamageClass.EXPLOSIVE) {
                    continue;
                }
                double[] totalsForClass = totals.computeIfAbsent(
                        damageClass, ignored -> new double[2]);
                totalsForClass[0] += entry.actualDamage;
                totalsForClass[1] += entry.attacks;
            }
            for (Map.Entry<DamageClass, double[]> entry : totals.entrySet()) {
                String key = entry.getKey().jsonName();
                double[] values = entry.getValue();
                if (values[1] > 0.0) result.put(key, values[0] / values[1]);
            }
        } catch (RuntimeException e) {
            reportFailure("weaponClassDamageFor", e);
        }
        return result;
    }

    private WeaponAggregate weaponAggregate(String weaponId, String enemyType) {
        String safeWeaponId = weaponId == null || weaponId.isEmpty() ? "unknown" : weaponId;
        String safeEnemyType = enemyType == null || enemyType.isEmpty() ? "unknown" : enemyType;
        String key = safeWeaponId + '\u0000' + safeEnemyType;
        WeaponAggregate existing = weaponTable.get(key);
        if (existing != null) return existing;
        // Reserve one slot for the overflow bucket so the table stays capped.
        if (weaponTable.size() < MAX_WEAPON_TABLE_ENTRIES - 1) {
            WeaponAggregate created = new WeaponAggregate(safeWeaponId, safeEnemyType);
            weaponTable.put(key, created);
            return created;
        }
        WeaponAggregate overflow = weaponTable.get(OVERFLOW_WEAPON_KEY);
        if (overflow == null) {
            overflow = new WeaponAggregate(OVERFLOW_WEAPON_ID, OVERFLOW_ENEMY_TYPE);
            weaponTable.put(OVERFLOW_WEAPON_KEY, overflow);
        }
        return overflow;
    }

    private void traceHolding(EntityMaid maid) {
        if (maid == null) return;
        if (!assignments.containsKey(maid.getUUID())) return;
        String current = weaponId(maid.getMainHandItem());
        UUID id = maid.getUUID();
        HoldingState state = holdingStates.get(id);
        if (state == null) {
            holdingStates.put(id, new HoldingState(current));
            return;
        }
        if (!Objects.equals(state.lastWeaponId, current)) {
            state.lastWeaponId = current;
            state.switches++;
        }
    }

    private static String weaponId(ItemStack stack) {
        if (stack == null || stack.isEmpty()) return "empty";
        try {
            ResourceLocation id = ForgeRegistries.ITEMS.getKey(stack.getItem());
            return id == null ? "unknown" : id.toString();
        } catch (RuntimeException ignored) {
            return "unknown";
        }
    }

    private static String enemyTypeId(LivingEntity enemy) {
        if (enemy == null) return "unknown";
        try {
            ResourceLocation id = ForgeRegistries.ENTITY_TYPES.getKey(enemy.getType());
            return id == null ? "unknown" : id.toString();
        } catch (RuntimeException ignored) {
            return "unknown";
        }
    }

    private static CommanderFeatures.WeaponProfile safeWeaponProfile(String weaponId) {
        try {
            ResourceLocation id = weaponId == null ? null : ResourceLocation.tryParse(weaponId);
            return CommanderFeatures.weaponProfileById(id);
        } catch (RuntimeException ignored) {
            return CommanderFeatures.weaponProfileById(null);
        }
    }

    private static String safeJson(String value) {
        if (value == null) return "";
        return value.replace("\\", "\\\\").replace("\"", "\\\"");
    }

    private static EntityMaid findMaid(MinecraftServer server, UUID id) {
        for (ServerLevel level : server.getAllLevels()) {
            Entity entity = level.getEntity(id);
            if (entity instanceof EntityMaid maid) return maid;
        }
        return null;
    }

    // -------------------------------------------------------------- episode

    /** Begin (or restart) the per-episode totals for one arena. */
    public void onEpisodeStart(String arenaId, int episode) {
        onEpisodeStart(arenaId, episode, lastTick, 0.0, 0.0);
    }

    /**
     * Begin an episode with the health pools used to normalize reward v0
     * damage components.
     */
    public void onEpisodeStart(String arenaId, int episode, long startTick,
                               double enemyMaxHealthTotal, double maidMaxHealthTotal) {
        try {
            if (arenaId == null) return;
            EpisodeTotals totals = new EpisodeTotals(episode);
            totals.startTick = startTick;
            totals.enemyMaxHealthTotal = Math.max(0.0, enemyMaxHealthTotal);
            totals.maidMaxHealthTotal = Math.max(0.0, maidMaxHealthTotal);
            totals.lastStagnationReferenceTick = startTick;
            totals.snapshotDecision(startTick);
            episodes.put(arenaId, totals);
            latestDecisionReward.remove(arenaId);
            latestDecisionRewardV1.remove(arenaId);
        } catch (RuntimeException e) {
            reportFailure("onEpisodeStart", e);
        }
    }

    /** One stall-break reposition was forced by the commander-layer stall breaker. */
    public void onStallBreak(String arenaId) {
        try {
            stallBreaks++;
        } catch (RuntimeException e) {
            reportFailure("onStallBreak", e);
        }
    }

    /**
     * One summary line per finished episode: {@code run/commander_episodes.jsonl}.
     * The snapshot is refreshed at the same time.
     */
    public void onEpisodeEnd(String arenaId, int episode, String enemyType, int enemyCount,
                             int maidsAlive, double totalMaidHealth, long durationTicks,
                             boolean win) {
        try {
            recordEpisodeResult(arenaId, episode, enemyType, enemyCount, maidsAlive,
                    totalMaidHealth, durationTicks, win ? "win" : "loss");
        } catch (RuntimeException e) {
            reportFailure("onEpisodeEnd", e);
        }
    }

    /**
     * No damage was dealt for 400 ticks after the forced stall-break
     * reposition: log a separate STALEMATE result (not a win or loss).
     */
    public void onEpisodeStalemate(String arenaId, int episode, String enemyType, int enemyCount,
                                   int maidsAlive, double totalMaidHealth, long durationTicks) {
        try {
            recordEpisodeResult(arenaId, episode, enemyType, enemyCount, maidsAlive,
                    totalMaidHealth, durationTicks, "stalemate");
        } catch (RuntimeException e) {
            reportFailure("onEpisodeStalemate", e);
        }
    }

    private void recordEpisodeResult(String arenaId, int episode, String enemyType,
                                     int enemyCount, int maidsAlive, double totalMaidHealth,
                                     long durationTicks, String result) {
        EpisodeTotals totals = episodes.remove(arenaId);
        if (totals == null) totals = new EpisodeTotals(episode);
        CommanderNn2Outcome.recordEpisodeOutcome(arenaId, enemyType, result,
                (int) totals.maidDeaths, lastTick);
        String grade = CommanderRewardV0.grade(result, totals.maidDeaths, totals.kills);
        CommanderRewardV0.Components reward = CommanderRewardV0.episode(
                result, durationTicks, totals.damageDealt, totals.damageTaken,
                totals.maidDeaths, (int) totals.bandagesUsed, (int) totals.applesUsed,
                totals.enemyMaxHealthTotal, totals.maidMaxHealthTotal);
        long startTick = totals.startTick > 0L ? totals.startTick
                : lastTick - Math.max(0L, durationTicks);
        long endTick = startTick + Math.max(0L, durationTicks);
        totals.accrueStagnation(endTick);
        CommanderRewardV1.Components rewardV1 = CommanderRewardV1.episode(
                result, durationTicks, totals.episodeDamageTickCount,
                totals.totalStagnationWindows, totals.damageDealt, totals.kills,
                totals.damageTaken, totals.maidDeaths,
                (int) totals.bandagesUsed, (int) totals.applesUsed,
                totals.enemyMaxHealthTotal, totals.maidMaxHealthTotal);
        StringBuilder line = new StringBuilder();
        line.append("{\"schemaVersion\":1,\"arena\":\"").append(arenaId).append('"')
                .append(",\"episode\":").append(episode)
                .append(",\"enemyType\":\"").append(enemyType).append('"')
                .append(",\"enemyCount\":").append(enemyCount)
                .append(",\"result\":\"").append(result).append('"')
                .append(",\"grade\":\"").append(grade).append('"')
                .append(",\"durationTicks\":").append(durationTicks)
                .append(",\"startTick\":").append(startTick)
                .append(",\"maidsAlive\":").append(maidsAlive)
                .append(",\"totalMaidHealth\":").append(totalMaidHealth)
                .append(",\"damageDealt\":").append(totals.damageDealt)
                .append(",\"damageTaken\":").append(totals.damageTaken)
                .append(",\"enemyMaxHealthTotal\":").append(totals.enemyMaxHealthTotal)
                .append(",\"maidMaxHealthTotal\":").append(totals.maidMaxHealthTotal)
                .append(",\"bandagesUsed\":").append(totals.bandagesUsed)
                .append(",\"applesUsed\":").append(totals.applesUsed)
                .append(",\"kills\":").append(totals.kills)
                .append(",\"maidDeaths\":").append(totals.maidDeaths)
                .append(",\"reward\":").append(reward.total())
                .append(",\"rewardComponents\":").append(reward.toJson())
                .append(",\"rewardV1\":").append(rewardV1.total())
                .append(",\"rewardV1Components\":").append(rewardV1.toJson())
                .append(",\"tick\":").append(lastTick)
                .append('}');
        append(EPISODE_FILE, line.toString());
        latestDecisionReward.remove(arenaId);
        latestDecisionRewardV1.remove(arenaId);
        episodesCompleted++;
        if ("win".equals(result)) episodeWins++;
        else if ("loss".equals(result)) episodeLosses++;
        else if ("stalemate".equals(result)) episodeStalemates++;
        writeSnapshot();
    }

    /** Arena stop: drop per-episode state, keep aggregates, refresh snapshot. */
    public void onArenasStopped() {
        try {
            episodes.clear();
            assignments.clear();
            writeSnapshot();
            holdingStates.clear();
        } catch (RuntimeException e) {
            reportFailure("onArenasStopped", e);
        }
    }

    /** Server shutdown: persist what has accumulated, then forget live state. */
    public void clear() {
        try {
            writeSnapshot();
            episodes.clear();
            assignments.clear();
            holdingStates.clear();
            pendingMaids.clear();
        } catch (RuntimeException e) {
            reportFailure("clear", e);
        }
    }

    // ------------------------------------------------------------ snapshots

    /** Overwrite {@code run/commander_stats.json} with the current 48-key table. */
    public void writeSnapshot() {
        try {
            StringBuilder json = new StringBuilder();
            json.append("{\"schemaVersion\":1")
                    .append(",\"generatedAtTick\":").append(lastTick)
                    .append(",\"scope\":\"arena-registeredMaidOrdersOnly\"")
                    .append(",\"keyCount\":").append(KEY_COUNT)
                    .append(",\"episodesCompleted\":").append(episodesCompleted)
                    .append(",\"episodeWins\":").append(episodeWins)
                    .append(",\"episodeLosses\":").append(episodeLosses)
                    .append(",\"episodeStalemates\":").append(episodeStalemates)
                    .append(",\"stallBreaks\":").append(stallBreaks)
                    .append(",\"snappedDestinations\":")
                    .append(CommanderFeatures.snappedDestinationCount())
                    .append(",\"keptUnreachableDestinations\":")
                    .append(CommanderFeatures.keptUnreachableDestinationCount())
                    .append(",\"edgeSnappedDestinations\":")
                    .append(CommanderFeatures.edgeSnappedDestinationCount())
                    .append(",\"weaponTableCap\":").append(MAX_WEAPON_TABLE_ENTRIES)
                    .append(",\"weaponCostNote\":\"ammo consumption not observable; attacks recorded\"")
                    .append(",\"weaponTable\":[");
            boolean firstWeapon = true;
            for (WeaponAggregate entry : weaponTable.values()) {
                if (!firstWeapon) json.append(',');
                firstWeapon = false;
                json.append(entry.toJson());
            }
            json.append("],\"weaponSwitchesByMaid\":[");
            List<Map.Entry<UUID, HoldingState>> holdingEntries =
                    new ArrayList<>(holdingStates.entrySet());
            holdingEntries.sort(Comparator.comparing(entry -> entry.getKey().toString()));
            boolean firstHolding = true;
            for (Map.Entry<UUID, HoldingState> entry : holdingEntries) {
                if (!firstHolding) json.append(',');
                firstHolding = false;
                json.append("{\"maid\":\"").append(entry.getKey()).append('"')
                        .append(",\"switches\":").append(entry.getValue().switches)
                        .append(",\"heldWeaponId\":\"")
                        .append(safeJson(entry.getValue().lastWeaponId))
                        .append("\"}");
            }
            json.append("],\"enemyDamageTaken\":[");
            boolean firstEnemyDamage = true;
            for (Map.Entry<String, Aggregate> entry : damageTakenByEnemyType.entrySet()) {
                if (entry.getValue().count() == 0L) continue;
                if (!firstEnemyDamage) json.append(',');
                firstEnemyDamage = false;
                json.append("{\"enemyType\":\"").append(safeJson(entry.getKey()))
                        .append("\",\"hits\":").append(entry.getValue().count())
                        .append(",\"mean\":").append(entry.getValue().mean())
                        .append(",\"max\":").append(entry.getValue().maximum())
                        .append('}');
            }
            json.append("],\"keys\":[");
            boolean first = true;
            for (int roleIndex = 0; roleIndex < ROLES.length; roleIndex++) {
                for (int kindIndex = 0; kindIndex < ENEMY_KINDS.length; kindIndex++) {
                    for (int visIndex = 0; visIndex < VISIBILITY.length; visIndex++) {
                        int keyIndex = keyIndex(roleIndex, kindIndex, visIndex);
                        if (keyIndex < 0 || keyIndex >= buckets.length) continue;
                        if (!first) json.append(',');
                        first = false;
                        json.append(buckets[keyIndex].toJson(roleIndex, kindIndex, visIndex));
                    }
                }
            }
            json.append("],\"roleDestinationSpread\":[");
            for (int roleIndex = 0; roleIndex < ROLES.length; roleIndex++) {
                if (roleIndex > 0) json.append(',');
                json.append(destinationSpreads[roleIndex].toJson(ROLES[roleIndex]));
            }
            json.append("]}");
            overwrite(STATS_FILE, json.toString());
        } catch (RuntimeException e) {
            reportFailure("writeSnapshot", e);
        }
    }

    /**
     * Stats are observation-only analysis material: a failure here must never
     * propagate into a commander decision, a server tick, or a gameplay event.
     */
    private static void reportFailure(String operation, Throwable throwable) {
        MaidMind.LOGGER.warn("[CommanderStats] {} failed, ignoring stats update: {}",
                operation, throwable.toString());
    }

    private static void append(Path path, String line) {
        try {
            Files.writeString(path, line + System.lineSeparator(), StandardCharsets.UTF_8,
                    StandardOpenOption.CREATE, StandardOpenOption.APPEND);
        } catch (IOException exception) {
            MaidMind.LOGGER.warn("[CommanderStats] write failed path={}: {}",
                    path, exception.toString());
        }
    }

    private static void overwrite(Path path, String contents) {
        try {
            Files.writeString(path, contents, StandardCharsets.UTF_8,
                    StandardOpenOption.CREATE, StandardOpenOption.TRUNCATE_EXISTING,
                    StandardOpenOption.WRITE);
        } catch (IOException exception) {
            MaidMind.LOGGER.warn("[CommanderStats] write failed path={}: {}",
                    path, exception.toString());
        }
    }
}
