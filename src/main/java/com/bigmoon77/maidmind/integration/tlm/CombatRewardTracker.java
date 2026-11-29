package com.bigmoon77.maidmind.integration.tlm;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.UUID;

/**
 * Accumulates value-only combat feedback for each maid.
 *
 * All mutation is expected on the logical server thread. Call drain() at a
 * training-step boundary to obtain an immutable reward batch and reset the
 * accumulated values.
 */
public final class CombatRewardTracker {
    public static final CombatRewardTracker INSTANCE = new CombatRewardTracker();

    public static final double DAMAGE_DEALT_WEIGHT = 1.0;
    public static final double DAMAGE_RECEIVED_WEIGHT = -1.0;
    public static final double DEFEAT_BONUS = 5.0;
    public static final double DEATH_PENALTY = -10.0;
    public static final double SURVIVAL_REWARD_PER_SECOND = 0.01;

    private final Map<UUID, MutableReward> rewards = new LinkedHashMap<>();

    private CombatRewardTracker() {
    }

    public void recordDamageDealt(UUID maidUuid, float amount) {
        if (amount <= 0.0F) {
            return;
        }
        MutableReward reward = getOrCreate(maidUuid);
        reward.damageDealt += amount;
        reward.totalReward += amount * DAMAGE_DEALT_WEIGHT;
    }

    public void recordDamageReceived(UUID maidUuid, float amount) {
        if (amount <= 0.0F) {
            return;
        }
        MutableReward reward = getOrCreate(maidUuid);
        reward.damageReceived += amount;
        reward.totalReward += amount * DAMAGE_RECEIVED_WEIGHT;
    }

    public void recordDefeat(UUID maidUuid) {
        MutableReward reward = getOrCreate(maidUuid);
        reward.defeats++;
        reward.totalReward += DEFEAT_BONUS;
    }

    public void recordDeath(UUID maidUuid) {
        MutableReward reward = getOrCreate(maidUuid);
        reward.deaths++;
        reward.totalReward += DEATH_PENALTY;
    }

    public void recordSurvivalSecond(UUID maidUuid) {
        MutableReward reward = getOrCreate(maidUuid);
        reward.survivalSeconds++;
        reward.totalReward += SURVIVAL_REWARD_PER_SECOND;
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
        MutableReward reward = rewards.remove(maidUuid);
        return reward == null ? CombatReward.EMPTY : reward.toImmutable();
    }

    /**
     * Removes and returns all accumulated rewards as an immutable batch.
     */
    public Map<UUID, CombatReward> drainAll() {
        Map<UUID, CombatReward> result = snapshot();
        rewards.clear();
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
            double previousGap = Math.max(0.0,
                    Math.sqrt(previousOwner.distanceSquared()) - 6.0);
            double currentGap = Math.max(0.0,
                    Math.sqrt(currentOwner.distanceSquared()) - 6.0);
            reward += clamp((previousGap - currentGap) * 0.05, -0.5, 0.5);
        }

        double previousAllyDistance = nearestMaidDistance(previous);
        double currentAllyDistance = nearestMaidDistance(current);
        if (Double.isFinite(previousAllyDistance) && Double.isFinite(currentAllyDistance)) {
            double previousGap = Math.max(0.0, previousAllyDistance - 4.0);
            double currentGap = Math.max(0.0, currentAllyDistance - 4.0);
            reward += clamp((previousGap - currentGap) * 0.025, -0.25, 0.25);
        }
        return reward;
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

    private MutableReward getOrCreate(UUID maidUuid) {
        return rewards.computeIfAbsent(maidUuid, ignored -> new MutableReward());
    }

    public record CombatReward(
            double totalReward,
            float damageDealt,
            float damageReceived,
            int defeats,
            int deaths,
            long survivalSeconds
    ) {
        public static final CombatReward EMPTY = new CombatReward(0.0, 0.0F, 0.0F, 0, 0, 0);
    }

    private static final class MutableReward {
        private double totalReward;
        private float damageDealt;
        private float damageReceived;
        private int defeats;
        private int deaths;
        private long survivalSeconds;

        private CombatReward toImmutable() {
            return new CombatReward(
                    totalReward,
                    damageDealt,
                    damageReceived,
                    defeats,
                    deaths,
                    survivalSeconds
            );
        }
    }
}
