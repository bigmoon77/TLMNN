package com.bigmoon77.maidmind.integration.tlm;

import com.bigmoon77.maidmind.config.MaidMindConfig;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;
import java.util.LinkedHashSet;
import java.util.UUID;

/**
 * Accumulates value-only combat feedback for each maid.
 *
 * All mutation is expected on the logical server thread. Rewards are accepted
 * only while a maid has an active sequence reward window. beginSequence() opens a
 * fresh accumulator; drain() closes it and returns its immutable reward batch.
 * Reward magnitudes are read from the server config.
 */
public final class CombatRewardTracker {
    public static final CombatRewardTracker INSTANCE = new CombatRewardTracker();

    private final Map<UUID, MutableReward> rewards = new LinkedHashMap<>();
    private final Set<UUID> activeSequences = new LinkedHashSet<>();
    private final Map<UUID, Long> sequenceGenerations = new LinkedHashMap<>();

    private CombatRewardTracker() {
    }

    /** Opens a fresh reward window for one sequence. */
    public void beginSequence(UUID maidUuid) {
        activeSequences.add(maidUuid);
        rewards.put(maidUuid, new MutableReward());
        sequenceGenerations.merge(maidUuid, 1L, Long::sum);
    }

    /** Returns the current reward-window generation, or zero before the first window. */
    public long getSequenceGeneration(UUID maidUuid) {
        return sequenceGenerations.getOrDefault(maidUuid, 0L);
    }

    public boolean isSequenceActive(UUID maidUuid) {
        return activeSequences.contains(maidUuid);
    }

    public void recordDamageDealt(UUID maidUuid, float amount) {
        if (amount <= 0.0F) {
            return;
        }
        MutableReward reward = getActiveReward(maidUuid);
        if (reward == null) {
            return;
        }
        reward.damageDealt += amount;
        reward.totalReward += amount * MaidMindConfig.REWARD_DAMAGE_DEALT_WEIGHT.get();
    }

    /**
     * Rewards active participants when multiple maids selected the same hostile target.
     *
     * @return number of participant sequences that received a reward
     */
    public int recordCoordinatedDamage(UUID targetUuid, UUID attackerUuid, float amount) {
        if (amount <= 0.0F) {
            return 0;
        }
        Set<UUID> targeters = UnifiedCombatSequenceExecutor.INSTANCE.getMaidsTargeting(targetUuid);
        if (targeters.size() < 2) {
            return 0;
        }

        int rewardedMaids = 0;
        for (UUID targeter : targeters) {
            MutableReward reward = getActiveReward(targeter);
            if (reward == null) {
                continue;
            }
            reward.totalReward += amount * MaidMindConfig.REWARD_TEAM_DAMAGE_WEIGHT.get();
            if (!targeter.equals(attackerUuid)) {
                reward.totalReward += amount * MaidMindConfig.REWARD_TEAM_ASSIST_WEIGHT.get();
            }
            rewardedMaids++;
        }
        return rewardedMaids;
    }

    /** Adds a shared defeat bonus when multiple active maids selected the target. */
    public int recordCoordinatedDefeat(UUID targetUuid) {
        Set<UUID> targeters = UnifiedCombatSequenceExecutor.INSTANCE.getMaidsTargeting(targetUuid);
        if (targeters.size() < 2) {
            return 0;
        }

        int rewardedMaids = 0;
        for (UUID targeter : targeters) {
            MutableReward reward = getActiveReward(targeter);
            if (reward == null) {
                continue;
            }
            reward.totalReward += MaidMindConfig.REWARD_TEAM_DEFEAT_BONUS.get();
            rewardedMaids++;
        }
        return rewardedMaids;
    }

    public void recordDamageReceived(UUID maidUuid, float amount) {
        if (amount <= 0.0F) {
            return;
        }
        MutableReward reward = getActiveReward(maidUuid);
        if (reward == null) {
            return;
        }
        reward.damageReceived += amount;
        reward.totalReward += amount * MaidMindConfig.REWARD_DAMAGE_RECEIVED_WEIGHT.get();
    }

    public void recordShieldBlock(UUID maidUuid, float blockedDamage, boolean shieldTakesDamage) {
        if (blockedDamage <= 0.0F) return;
        MutableReward reward = getActiveReward(maidUuid);
        if (reward == null) {
            return;
        }
        reward.shieldBlocks++;
        reward.shieldBlockedDamage += blockedDamage;
        if (shieldTakesDamage) {
            reward.shieldDurabilityDamage++;
            reward.totalReward += MaidMindConfig.REWARD_SHIELD_DURABILITY_PENALTY.get();
        }
        reward.totalReward += MaidMindConfig.REWARD_SHIELD_BLOCK_BONUS.get();
        reward.totalReward += blockedDamage * MaidMindConfig.REWARD_SHIELD_BLOCKED_DAMAGE_WEIGHT.get();
    }

    public void recordDefeat(UUID maidUuid) {
        MutableReward reward = getActiveReward(maidUuid);
        if (reward == null) {
            return;
        }
        reward.defeats++;
        reward.totalReward += MaidMindConfig.REWARD_DEFEAT_BONUS.get();
    }

    public void recordDeath(UUID maidUuid) {
        MutableReward reward = getActiveReward(maidUuid);
        if (reward == null) {
            return;
        }
        reward.deaths++;
        reward.totalReward += MaidMindConfig.REWARD_DEATH_PENALTY.get();
    }

    public void recordSurvivalSecond(UUID maidUuid) {
        MutableReward reward = getActiveReward(maidUuid);
        if (reward == null) {
            return;
        }
        reward.survivalSeconds++;
        reward.totalReward += MaidMindConfig.REWARD_SURVIVAL_PER_SECOND.get();
    }

    /**
     * Applies a capped exponential penalty for remaining far from the owner.
     * The caller samples once per second and only while no hostile is nearby.
     *
     * @return the positive penalty magnitude applied, or zero when no reward
     *         sequence is active or the distance is within the configured threshold
     */
    public double recordOwnerDistancePenalty(UUID maidUuid, double ownerDistance) {
        MutableReward reward = getActiveReward(maidUuid);
        if (reward == null || !Double.isFinite(ownerDistance)) {
            return 0.0;
        }

        double excessDistance = Math.max(
                0.0,
                ownerDistance - MaidMindConfig.REWARD_OWNER_DISTANCE_START.get()
        );
        if (excessDistance <= 0.0) {
            return 0.0;
        }

        double exponent = Math.min(
                20.0,
                excessDistance * MaidMindConfig.REWARD_OWNER_DISTANCE_EXPONENT.get()
        );
        double penalty = Math.min(
                MaidMindConfig.REWARD_OWNER_DISTANCE_MAX_PER_SECOND.get(),
                MaidMindConfig.REWARD_OWNER_DISTANCE_WEIGHT.get() * Math.expm1(exponent)
        );
        reward.totalReward -= penalty;
        return penalty;
    }

    /**
     * Penalizes a MOVE_TO_CELL sample when the horizontal distance to its
     * waypoint has not decreased enough during the latest one-second window.
     *
     * @return the negative reward applied, or zero when progress was sufficient
     */
    public double recordMoveProgressPenalty(UUID maidUuid, double progressBlocks) {
        MutableReward reward = getActiveReward(maidUuid);
        if (reward == null || !Double.isFinite(progressBlocks)) {
            return 0.0;
        }

        if (progressBlocks >= MaidMindConfig.REWARD_MOVE_MIN_PROGRESS_PER_SECOND.get()) {
            return 0.0;
        }

        double penalty = MaidMindConfig.REWARD_MOVE_NO_PROGRESS_PENALTY_PER_SECOND.get();
        reward.totalReward += penalty;
        return penalty;
    }

    /** Rewards reaching a safe detour after a stalled waypoint was detected. */
    public double recordMoveRecovery(UUID maidUuid) {
        MutableReward reward = getActiveReward(maidUuid);
        if (reward == null) {
            return 0.0;
        }
        double bonus = MaidMindConfig.REWARD_MOVE_RECOVERY_BONUS.get();
        reward.totalReward += bonus;
        return bonus;
    }

    /** Applies a small cost for ammunition lost between two server-thread snapshots. */
    public void recordResourceConsumption(MaidSnapshot previous, MaidSnapshot current) {
        if (previous == null || current == null || !previous.uuid().equals(current.uuid())
                || !activeSequences.contains(previous.uuid())) {
            return;
        }
        int consumedArrows = Math.max(0, previous.arrowCount() - current.arrowCount());
        int consumedFireworks = Math.max(0, previous.fireworkRocketCount() - current.fireworkRocketCount());
        if (consumedArrows == 0 && consumedFireworks == 0) {
            return;
        }
        MutableReward reward = getActiveReward(previous.uuid());
        if (reward == null) {
            return;
        }
        reward.arrowsConsumed += consumedArrows;
        reward.fireworksConsumed += consumedFireworks;
        reward.totalReward += consumedArrows * MaidMindConfig.REWARD_ARROW_CONSUMED_PENALTY.get();
        reward.totalReward += consumedFireworks * MaidMindConfig.REWARD_FIREWORK_CONSUMED_PENALTY.get();
    }

    /**
     * Returns a stable, read-only snapshot of accumulated rewards.
     */
    public Map<UUID, CombatReward> snapshot() {
        Map<UUID, CombatReward> result = new LinkedHashMap<>();
        for (Map.Entry<UUID, MutableReward> entry : rewards.entrySet()) {
            result.put(entry.getKey(), entry.getValue().toImmutable());
        }
        return Collections.unmodifiableMap(result);
    }

    /**
     * Removes and returns one maid's accumulated reward.
     */
    public CombatReward drain(UUID maidUuid) {
        activeSequences.remove(maidUuid);
        MutableReward reward = rewards.remove(maidUuid);
        return reward == null ? CombatReward.EMPTY : reward.toImmutable();
    }

    /**
     * Removes and returns all accumulated rewards as an immutable batch.
     */
    public Map<UUID, CombatReward> drainAll() {
        Map<UUID, CombatReward> result = snapshot();
        rewards.clear();
        activeSequences.clear();
        return result;
    }

    /**
     * Rewards progress toward a loose team formation while no hostile entity is
     * visible. Owner distance is the primary anchor; the nearest allied maid
     * provides a weaker cohesion signal so the team does not collapse into one
     * point.
     */
    public static double calculateFormationReward(
            CombatObservation previous,
            CombatObservation current
    ) {
        if (previous == null || current == null
                || containsHostile(previous) || containsHostile(current)) {
            return 0.0;
        }

        double reward = 0.0;
        CombatObservation.EntityObservation previousOwner = findOwner(previous);
        CombatObservation.EntityObservation currentOwner = findOwner(current);
        if (previousOwner != null && currentOwner != null) {
            double targetDistance = MaidMindConfig.REWARD_FORMATION_OWNER_TARGET_DISTANCE.get();
            double previousGap = Math.max(0.0,
                    Math.sqrt(previousOwner.distanceSquared()) - targetDistance);
            double currentGap = Math.max(0.0,
                    Math.sqrt(currentOwner.distanceSquared()) - targetDistance);
            double weight = MaidMindConfig.REWARD_FORMATION_OWNER_WEIGHT.get();
            double maximum = MaidMindConfig.REWARD_FORMATION_OWNER_MAX_ABS.get();
            reward += clamp((previousGap - currentGap) * weight, -maximum, maximum);
        }

        double previousAllyDistance = nearestMaidDistance(previous);
        double currentAllyDistance = nearestMaidDistance(current);
        if (Double.isFinite(previousAllyDistance) && Double.isFinite(currentAllyDistance)) {
            double targetDistance = MaidMindConfig.REWARD_FORMATION_ALLY_TARGET_DISTANCE.get();
            double previousGap = Math.max(0.0, previousAllyDistance - targetDistance);
            double currentGap = Math.max(0.0, currentAllyDistance - targetDistance);
            double weight = MaidMindConfig.REWARD_FORMATION_ALLY_WEIGHT.get();
            double maximum = MaidMindConfig.REWARD_FORMATION_ALLY_MAX_ABS.get();
            reward += clamp((previousGap - currentGap) * weight, -maximum, maximum);
        }
        return reward;
    }

    /**
     * Computes a bounded potential-difference reward for a low-health maid
     * reducing hostile exposure and creating distance from the nearest hostile.
     * The reward is evaluated once when the sequence closes.
     */
    public static double calculateBreakContactReward(
            CombatObservation previous,
            CombatObservation current,
            float damageReceived
    ) {
        if (!MaidMindConfig.REWARD_BREAK_CONTACT_ENABLED.get()
                || previous == null || current == null
                || (!containsHostile(previous) && !containsHostile(current))) {
            return 0.0;
        }

        double previousHealthRatio = healthRatio(previous);
        double currentHealthRatio = healthRatio(current);
        boolean lowHealth = previousHealthRatio <= MaidMindConfig.REWARD_BREAK_CONTACT_LOW_HEALTH_RATIO.get()
                || currentHealthRatio <= MaidMindConfig.REWARD_BREAK_CONTACT_LOW_HEALTH_RATIO.get();
        boolean heavilyDamaged = damageReceived
                >= MaidMindConfig.REWARD_BREAK_CONTACT_DAMAGE_THRESHOLD.get();
        if (!lowHealth && !heavilyDamaged) {
            return 0.0;
        }

        double previousOwnerDistance = ownerDistance(previous);
        double currentOwnerDistance = ownerDistance(current);
        double ownerDistanceLimit = MaidMindConfig.REWARD_OWNER_DISTANCE_START.get();
        if (Double.isFinite(previousOwnerDistance)
                && Double.isFinite(currentOwnerDistance)
                && currentOwnerDistance > ownerDistanceLimit
                && currentOwnerDistance > previousOwnerDistance) {
            return 0.0;
        }

        double reward = 0.0;
        if (previous.terrain().sampledHostileCount() > 0
                && current.terrain().sampledHostileCount() > 0) {
            TerrainObservation.Cell previousCell = previous.terrain().cellAt(0, 0);
            TerrainObservation.Cell currentCell = current.terrain().cellAt(0, 0);
            if (previousCell != null && currentCell != null
                    && previousCell.standable() && currentCell.standable()) {
                reward += (previousCell.hostileExposure() - currentCell.hostileExposure())
                        * MaidMindConfig.REWARD_BREAK_CONTACT_EXPOSURE_WEIGHT.get();
            }
        }

        double previousHostileDistance = nearestHostileDistance(previous);
        double currentHostileDistance = nearestHostileDistance(current);
        if (Double.isFinite(previousHostileDistance)
                && Double.isFinite(currentHostileDistance)) {
            double maximumDistance = MaidMindConfig.REWARD_BREAK_CONTACT_DISTANCE.get();
            double previousDistancePotential = Math.min(previousHostileDistance, maximumDistance);
            double currentDistancePotential = Math.min(currentHostileDistance, maximumDistance);
            reward += (currentDistancePotential - previousDistancePotential)
                    / maximumDistance
                    * MaidMindConfig.REWARD_BREAK_CONTACT_DISTANCE_WEIGHT.get();
        }

        double maximumReward = MaidMindConfig.REWARD_BREAK_CONTACT_MAX_ABS.get();
        return clamp(reward, -maximumReward, maximumReward);
    }

    private static double healthRatio(CombatObservation observation) {
        float maximumHealth = observation.maid().maxHealth();
        return maximumHealth <= 0.0F ? 0.0
                : observation.maid().health() / maximumHealth;
    }

    private static double ownerDistance(CombatObservation observation) {
        CombatObservation.EntityObservation owner = findOwner(observation);
        return owner == null ? Double.NaN : Math.sqrt(owner.distanceSquared());
    }

    private static double nearestHostileDistance(CombatObservation observation) {
        return observation.nearbyEntities().stream()
                .filter(CombatObservation.EntityObservation::hostile)
                .mapToDouble(entity -> Math.sqrt(entity.distanceSquared()))
                .min()
                .orElse(Double.POSITIVE_INFINITY);
    }

    private static boolean containsHostile(CombatObservation observation) {
        return observation.nearbyEntities().stream()
                .anyMatch(CombatObservation.EntityObservation::hostile);
    }

    private static CombatObservation.EntityObservation findOwner(
            CombatObservation observation
    ) {
        return observation.nearbyEntities().stream()
                .filter(CombatObservation.EntityObservation::owner)
                .findFirst()
                .orElse(null);
    }

    private static double nearestMaidDistance(CombatObservation observation) {
        return observation.nearbyEntities().stream()
                .filter(entity -> entity.maid() && !entity.owner())
                .mapToDouble(entity -> Math.sqrt(entity.distanceSquared()))
                .min()
                .orElse(Double.POSITIVE_INFINITY);
    }

    private static double clamp(double value, double minimum, double maximum) {
        return Math.max(minimum, Math.min(maximum, value));
    }

    private MutableReward getActiveReward(UUID maidUuid) {
        if (!activeSequences.contains(maidUuid)) {
            return null;
        }
        return rewards.get(maidUuid);
    }

    public record CombatReward(
            double totalReward,
            float damageDealt,
            float damageReceived,
            int defeats,
            int deaths,
            long survivalSeconds,
            int arrowsConsumed,
            int fireworksConsumed,
            int shieldBlocks,
            float shieldBlockedDamage,
            int shieldDurabilityDamage
    ) {
        public static final CombatReward EMPTY = new CombatReward(0.0, 0.0F, 0.0F, 0, 0, 0, 0, 0, 0, 0, 0);
    }

    private static final class MutableReward {
        private double totalReward;
        private float damageDealt;
        private float damageReceived;
        private int defeats;
        private int deaths;
        private long survivalSeconds;
        private int arrowsConsumed;
        private int fireworksConsumed;
        private int shieldBlocks;
        private float shieldBlockedDamage;
        private int shieldDurabilityDamage;

        private CombatReward toImmutable() {
            return new CombatReward(
                    totalReward,
                    damageDealt,
                    damageReceived,
                    defeats,
                    deaths,
                    survivalSeconds,
                    arrowsConsumed,
                    fireworksConsumed,
                    shieldBlocks,
                    shieldBlockedDamage,
                    shieldDurabilityDamage
            );
        }
    }
}
