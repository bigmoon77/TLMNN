package com.bigmoon77.maidmind.commander;

import com.github.tartaricacid.touhoulittlemaid.entity.passive.EntityMaid;

import java.util.ArrayDeque;
import java.util.HashMap;
import java.util.Iterator;
import java.util.Map;

/**
 * Per-arena recent outcome context for the NN2 v6 feature block.
 *
 * <p>All state is kept in memory on the logical server thread and keyed by
 * arena id plus the arena's configured enemy entity type. It records the
 * result and maid deaths of the most recently completed episode, the number
 * of completed episodes against that enemy type, and the largest single-hit
 * damage taken from a registered arena enemy within the recent time window.
 * The four-value block is mirrored by {@code tools/commander/export_dataset.py}
 * and recorded directly in trajectory rows as {@code nn2OutcomeFeatures}.</p>
 */
public final class CommanderNn2Outcome {
    public static final int FEATURE_COUNT = 4;
    public static final String[] FEATURE_NAMES = {
            "last_episode_result_vs_enemy_type",
            "last_episode_maid_deaths",
            "recent_max_damage_taken_per_hit",
            "episodes_vs_enemy_type"
    };

    private static final double DAMAGE_SCALE = 200.0;
    private static final double DEATH_SCALE = 3.0;
    private static final double EPISODE_SCALE = 32.0;
    private static final long RECENT_DAMAGE_WINDOW_TICKS = 1200L;
    private static final int MAX_RECENT_HITS = 64;
    private static final int MAX_ARENA_STATES = 256;

    private static final class Hit {
        final long tick;
        final double amount;

        Hit(long tick, double amount) {
            this.tick = tick;
            this.amount = amount;
        }
    }

    private static final class ArenaOutcomeState {
        int episodes;
        String lastResult;
        int lastMaidDeaths;
        final ArrayDeque<Hit> recentHits = new ArrayDeque<>();
        long lastSeenTick;
    }

    /** Immutable values read before a decision. */
    public static final class Snapshot {
        public final double[] features;
        public final String lastEpisodeResult;
        public final int lastEpisodeMaidDeaths;
        public final double recentMaxDamageTakenPerHit;
        public final int episodesVsEnemyType;
        public final long recentWindowTicks;

        private Snapshot(double[] features, String lastEpisodeResult,
                         int lastEpisodeMaidDeaths, double recentMaxDamageTakenPerHit,
                         int episodesVsEnemyType) {
            this.features = features;
            this.lastEpisodeResult = lastEpisodeResult;
            this.lastEpisodeMaidDeaths = lastEpisodeMaidDeaths;
            this.recentMaxDamageTakenPerHit = recentMaxDamageTakenPerHit;
            this.episodesVsEnemyType = episodesVsEnemyType;
            this.recentWindowTicks = RECENT_DAMAGE_WINDOW_TICKS;
        }
    }

    private static final Map<String, ArenaOutcomeState> STATES = new HashMap<>();

    private CommanderNn2Outcome() {}

    public static synchronized void clear() {
        STATES.clear();
    }

    public static synchronized void recordEpisodeOutcome(String arenaId, String enemyType,
                                                         String result, int maidDeaths,
                                                         long tick) {
        if (arenaId == null) return;
        String key = key(arenaId, enemyType);
        ArenaOutcomeState state = stateFor(key, tick);
        if (state == null) return;
        state.episodes++;
        state.lastResult = result == null ? null : result;
        state.lastMaidDeaths = Math.max(0, maidDeaths);
        state.lastSeenTick = tick;
    }

    public static synchronized void recordDamageTakenHit(EntityMaid maid, float amount) {
        if (maid == null || !(amount > 0.0F) || Float.isNaN(amount) || Float.isInfinite(amount)) {
            return;
        }
        String key = keyFor(maid);
        if (key == null) return;
        long now = maid.level().getGameTime();
        ArenaOutcomeState state = stateFor(key, now);
        if (state == null) return;
        pruneHits(state, now);
        state.recentHits.addLast(new Hit(now, amount));
        while (state.recentHits.size() > MAX_RECENT_HITS) {
            state.recentHits.removeFirst();
        }
        state.lastSeenTick = now;
    }

    /** Read the four-value outcome context block without mutating stored state. */
    public static synchronized Snapshot snapshot(EntityMaid maid) {
        double[] out = new double[FEATURE_COUNT];
        out[0] = 0.5;
        if (maid == null) {
            return new Snapshot(out, null, 0, 0.0, 0);
        }
        String key = keyFor(maid);
        ArenaOutcomeState state = key == null ? null : STATES.get(key);
        if (state == null) {
            return new Snapshot(out, null, 0, 0.0, 0);
        }
        long now = maid.level().getGameTime();
        pruneHits(state, now);
        double recentMax = 0.0;
        for (Hit hit : state.recentHits) {
            recentMax = Math.max(recentMax, hit.amount);
        }
        out[0] = resultScalar(state.lastResult);
        out[1] = clamp01(state.lastMaidDeaths / DEATH_SCALE);
        out[2] = clamp01(recentMax / DAMAGE_SCALE);
        out[3] = clamp01(state.episodes / EPISODE_SCALE);
        return new Snapshot(out, state.lastResult, state.lastMaidDeaths,
                recentMax, state.episodes);
    }

    private static double resultScalar(String result) {
        if ("win".equals(result)) return 1.0;
        if ("loss".equals(result)) return 0.0;
        return 0.5;
    }

    private static String keyFor(EntityMaid maid) {
        String arenaId = ArenaController.INSTANCE.arenaIdFor(maid);
        if (arenaId == null) return null;
        String enemyType = ArenaController.INSTANCE.arenaEnemyTypeFor(maid);
        return key(arenaId, enemyType);
    }

    private static String key(String arenaId, String enemyType) {
        return arenaId + '\u0000' + (enemyType == null ? "" : enemyType);
    }

    private static ArenaOutcomeState stateFor(String key, long now) {
        ArenaOutcomeState state = STATES.get(key);
        if (state != null) return state;
        if (STATES.size() >= MAX_ARENA_STATES) {
            Iterator<Map.Entry<String, ArenaOutcomeState>> iterator =
                    STATES.entrySet().iterator();
            while (iterator.hasNext() && STATES.size() >= MAX_ARENA_STATES) {
                ArenaOutcomeState candidate = iterator.next().getValue();
                if (candidate.lastSeenTick > 0 && now - candidate.lastSeenTick > RECENT_DAMAGE_WINDOW_TICKS) {
                    iterator.remove();
                } else {
                    break;
                }
            }
            if (STATES.size() >= MAX_ARENA_STATES) return null;
        }
        state = new ArenaOutcomeState();
        state.lastSeenTick = now;
        STATES.put(key, state);
        return state;
    }

    private static void pruneHits(ArenaOutcomeState state, long now) {
        long cutoff = now - RECENT_DAMAGE_WINDOW_TICKS;
        while (!state.recentHits.isEmpty() && state.recentHits.peekFirst().tick < cutoff) {
            state.recentHits.removeFirst();
        }
    }

    private static double clamp01(double value) {
        if (Double.isNaN(value) || value <= 0.0) return 0.0;
        if (value >= 1.0) return 1.0;
        return value;
    }
}
