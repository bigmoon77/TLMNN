package com.bigmoon77.maidmind.commander;

/**
 * Reward v1 for arena PPO collection.
 *
 * <p>Episode-level components: win {@code +15}, loss {@code -8},
 * timeout-stalemate {@code -5}, damage dealt
 * {@code +8 * clamp01(damageDealt / enemyMaxHealthTotal)}, kill bonus
 * {@code +2} per defeated enemy, damage taken
 * {@code -3 * clamp01(damageTaken / maidMaxHealthTotal)}, maid death
 * {@code -3} each, time {@code -0.002} per tick (waived on ticks where enemy
 * HP decreased), stagnation {@code -0.1} per completed 100-tick window with
 * living enemies and no damage dealt, bandage and golden apple {@code -0.02}
 * each, and role reward {@code 0}. Decision-interval rows carry the delta
 * components observed since the previous decision, including the per-interval
 * time waiver, completed stagnation windows, and item penalties.
 */
public final class CommanderRewardV1 {
    public static final String VERSION = "v1";
    public static final double WIN = 15.0;
    public static final double LOSS = -8.0;
    public static final double STALEMATE = -5.0;
    public static final double DAMAGE_DEALT_WEIGHT = 8.0;
    public static final double KILL_BONUS = 2.0;
    public static final double DAMAGE_TAKEN_WEIGHT = -3.0;
    public static final double MAID_DEATH_WEIGHT = -3.0;
    public static final double TIME_PER_TICK = -0.002;
    public static final long STAGNATION_WINDOW_TICKS = 100L;
    public static final double STAGNATION_PENALTY = -0.1;
    public static final double BANDAGE_WEIGHT = -0.02;
    public static final double APPLE_WEIGHT = -0.02;
    public static final double ROLE_WEIGHT = 0.0;

    private CommanderRewardV1() {}

    public static double clamp01(double value) {
        if (Double.isNaN(value) || value <= 0.0) return 0.0;
        if (value >= 1.0) return 1.0;
        return value;
    }

    public record Components(
            double outcome,
            double damageDealt,
            double killBonus,
            double damageTaken,
            double maidDeaths,
            double time,
            double stagnation,
            double bandage,
            double apple,
            double role) {
        public double total() {
            return outcome + damageDealt + killBonus + damageTaken + maidDeaths
                    + time + stagnation + bandage + apple + role;
        }

        public String toJson() {
            return "{\"version\":\"" + VERSION + "\""
                    + ",\"outcome\":" + finite(outcome)
                    + ",\"damage_dealt\":" + finite(damageDealt)
                    + ",\"kill_bonus\":" + finite(killBonus)
                    + ",\"damage_taken\":" + finite(damageTaken)
                    + ",\"maid_deaths\":" + finite(maidDeaths)
                    + ",\"time\":" + finite(time)
                    + ",\"stagnation\":" + finite(stagnation)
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
     * outcome yet. {@code damageTicks} is the number of ticks in the interval
     * where enemy HP decreased; those ticks are waived from the time penalty.
     * {@code stagnationWindows} is the number of newly completed 100-tick
     * no-damage windows while enemies were alive.
     */
    public static Components decisionInterval(
            long ticks, long damageTicks, long stagnationWindows,
            double damageDealt, double kills, double damageTaken,
            double maidDeaths, int bandages, int apples,
            double enemyMaxHealthTotal, double maidMaxHealthTotal) {
        long totalTicks = Math.max(0L, ticks);
        long waived = Math.max(0L, Math.min(totalTicks, damageTicks));
        return new Components(
                0.0,
                damageDealtReward(damageDealt, enemyMaxHealthTotal),
                KILL_BONUS * Math.max(0.0, kills),
                damageTakenReward(damageTaken, maidMaxHealthTotal),
                MAID_DEATH_WEIGHT * Math.max(0.0, maidDeaths),
                TIME_PER_TICK * (totalTicks - waived),
                STAGNATION_PENALTY * Math.max(0L, stagnationWindows),
                BANDAGE_WEIGHT * Math.max(0, bandages),
                APPLE_WEIGHT * Math.max(0, apples),
                ROLE_WEIGHT);
    }

    /** Full episode components including the terminal outcome. */
    public static Components episode(
            String result, long durationTicks, long damageTicks,
            long stagnationWindows, double damageDealt, long kills,
            double damageTaken, long maidDeaths, int bandages, int apples,
            double enemyMaxHealthTotal, double maidMaxHealthTotal) {
        double outcome = "win".equals(result) ? WIN
                : ("loss".equals(result) ? LOSS : STALEMATE);
        long totalTicks = Math.max(0L, durationTicks);
        long waived = Math.max(0L, Math.min(totalTicks, damageTicks));
        return new Components(
                outcome,
                damageDealtReward(damageDealt, enemyMaxHealthTotal),
                KILL_BONUS * Math.max(0L, kills),
                damageTakenReward(damageTaken, maidMaxHealthTotal),
                MAID_DEATH_WEIGHT * Math.max(0L, maidDeaths),
                TIME_PER_TICK * (totalTicks - waived),
                STAGNATION_PENALTY * Math.max(0L, stagnationWindows),
                BANDAGE_WEIGHT * Math.max(0, bandages),
                APPLE_WEIGHT * Math.max(0, apples),
                ROLE_WEIGHT);
    }

    /** Episode grade: S = win without maid deaths, A = win with deaths, B = loss with kills, C = other. */
    public static String grade(String result, long maidDeaths, long kills) {
        if ("win".equals(result)) return maidDeaths == 0L ? "S" : "A";
        if ("loss".equals(result)) return kills > 0L ? "B" : "C";
        return "C";
    }
}
