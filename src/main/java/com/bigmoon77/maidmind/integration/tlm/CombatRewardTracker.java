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
