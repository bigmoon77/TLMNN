package com.bigmoon77.maidmind.commander;

/**
 * Reward v0 for commander RL data collection.
 *
 * <p>Episode-level components: win {@code +10}, loss {@code -10},
 * damage dealt {@code +5 * clamp01(damageDealt / sumEnemyMaxHealth)},
 * damage taken {@code -5 * clamp01(damageTaken / sumMaidMaxHealth)},
 * maid death {@code -3} each, time {@code -0.005} per tick, bandage
 * {@code -0.15} each and apple {@code -0.5} each. Roles themselves carry no
 * reward ({@code role = 0}). Per-decision rows log the same component shape
 * for the outcome deltas observed since the previous decision; the win/loss
 * outcome and the final partial interval are recorded on the episode line so
 * a decision row plus episode terminal reward sums to the episode reward.
 */
public final class CommanderRewardV0 {
    public static final String VERSION = "v0";
    public static final double WIN = 10.0;
    public static final double LOSS = -10.0;
    public static final double DAMAGE_DEALT_WEIGHT = 5.0;
    public static final double DAMAGE_TAKEN_WEIGHT = -5.0;
    public static final double MAID_DEATH_WEIGHT = -3.0;
    public static final double TIME_PER_TICK = -0.005;
    public static final double BANDAGE_WEIGHT = -0.15;
    public static final double APPLE_WEIGHT = -0.5;
    public static final double ROLE_WEIGHT = 0.0;

    private CommanderRewardV0() {}

    public static double clamp01(double value) {
        if (Double.isNaN(value) || value <= 0.0) return 0.0;
        if (value >= 1.0) return 1.0;
        return value;
    }

    public record Components(
            double outcome,
            double damageDealt,
            double damageTaken,
            double maidDeaths,
            double time,
            double bandage,
            double apple,
            double role) {
        public double total() {
            return outcome + damageDealt + damageTaken + maidDeaths + time + bandage + apple + role;
        }

        public String toJson() {
            return "{\"version\":\"" + VERSION + "\""
                    + ",\"outcome\":" + finite(outcome)
                    + ",\"damage_dealt\":" + finite(damageDealt)
                    + ",\"damage_taken\":" + finite(damageTaken)
                    + ",\"maid_deaths\":" + finite(maidDeaths)
                    + ",\"time\":" + finite(time)
                    + ",\"bandage\":" + finite(bandage)
                    + ",\"apple\":" + finite(apple)
                    + ",\"role\":" + finite(role)
                    + ",\"total\":" + finite(total())
                    + '}';
        }
    }

    private static String finite(double value) {
        return Double.isFinite(value) ? Double.toString(value) : "0.0";
    }

    private static double damageDealtReward(double damage, double enemyMaxHealthTotal) {
        double denominator = Math.max(1.0, enemyMaxHealthTotal);
        return DAMAGE_DEALT_WEIGHT * clamp01(damage / denominator);
    }

    private static double damageTakenReward(double damage, double maidMaxHealthTotal) {
        double denominator = Math.max(1.0, maidMaxHealthTotal);
        return DAMAGE_TAKEN_WEIGHT * clamp01(damage / denominator);
    }

    /**
     * Components observed between two commander decisions: no terminal
     * outcome yet and no role reward.
     */
    public static Components decisionInterval(
            long ticks, double damageDealt, double damageTaken,
            double maidDeaths, int bandages, int apples,
            double enemyMaxHealthTotal, double maidMaxHealthTotal) {
        return new Components(
                0.0,
                damageDealtReward(damageDealt, enemyMaxHealthTotal),
                damageTakenReward(damageTaken, maidMaxHealthTotal),
                MAID_DEATH_WEIGHT * Math.max(0.0, maidDeaths),
                TIME_PER_TICK * Math.max(0L, ticks),
                BANDAGE_WEIGHT * Math.max(0, bandages),
                APPLE_WEIGHT * Math.max(0, apples),
                ROLE_WEIGHT);
    }

    /** Full episode components including the terminal win/loss outcome. */
    public static Components episode(
            String result, long durationTicks, double damageDealt, double damageTaken,
            long maidDeaths, int bandages, int apples,
            double enemyMaxHealthTotal, double maidMaxHealthTotal) {
        double outcome = "win".equals(result) ? WIN : ("loss".equals(result) ? LOSS : 0.0);
        return new Components(
                outcome,
                damageDealtReward(damageDealt, enemyMaxHealthTotal),
                damageTakenReward(damageTaken, maidMaxHealthTotal),
                MAID_DEATH_WEIGHT * Math.max(0L, maidDeaths),
                TIME_PER_TICK * Math.max(0L, durationTicks),
                BANDAGE_WEIGHT * Math.max(0, bandages),
                APPLE_WEIGHT * Math.max(0, apples),
                ROLE_WEIGHT);
    }

    /**
     * Episode grade: S = win without maid deaths, A = win with deaths,
     * B = loss with at least one kill, C = other loss/stalemate.
     */
    public static String grade(String result, long maidDeaths, long kills) {
        if ("win".equals(result)) return maidDeaths == 0L ? "S" : "A";
        if ("loss".equals(result)) return kills > 0L ? "B" : "C";
        return "C";
    }
}
