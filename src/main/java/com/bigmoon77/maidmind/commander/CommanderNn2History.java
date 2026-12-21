package com.bigmoon77.maidmind.commander;

import com.github.tartaricacid.touhoulittlemaid.entity.passive.EntityMaid;
import net.minecraft.world.phys.Vec3;

import java.util.HashMap;
import java.util.Iterator;
import java.util.Map;
import java.util.UUID;

/**
 * Per-maid previous-decision history for the NN2 v4 feature block.
 *
 * <p>All state is kept on the logical server thread and keyed by maid UUID.
 * The block is fixed at 16 values: previous role one-hot (8 roles), ticks
 * since the previous role changed, previous destination offset (2), HP delta
 * since the previous decision, damage dealt since the previous decision,
 * damage taken since the previous decision, enemy count delta, and the
 * previous target distance bucket. The same definitions are mirrored by
 * {@code tools/commander/export_dataset.py}, which reconstructs the block in
 * decision order from {@code commander_trajectory.jsonl}.</p>
 */
public final class CommanderNn2History {
    public static final int FEATURE_COUNT = 16;
    public static final String[] ROLES = {
            "engage", "engage-ranged", "retreat", "rally",
            "defend", "guard", "heal", "move"
    };
    public static final String[] FEATURE_NAMES = {
            "prev_role_engage",
            "prev_role_engage_ranged",
            "prev_role_retreat",
            "prev_role_rally",
            "prev_role_defend",
            "prev_role_guard",
            "prev_role_heal",
            "prev_role_move",
            "ticks_since_role_change",
            "prev_dest_offset_x",
            "prev_dest_offset_z",
            "hp_delta_since_last_decision",
            "damage_dealt_since_last_decision",
            "damage_taken_since_last_decision",
            "enemy_count_delta",
            "previous_target_distance"
    };

    /** Raw event damage is normalized by this scale in the feature vector. */
    private static final double DAMAGE_SCALE = 24.0;
    private static final int MAX_TRACKED_MAIDS = 4096;
    private static final long STALE_TICKS = 2400;

    private static final class State {
        boolean hasPrevious;
        String lastRole;
        long roleChangedTick;
        Vec3 previousPosition;
        Vec3 previousDestination;
        float previousHealth;
        float previousMaxHealth;
        int previousEnemyCount;
        double previousTargetDistanceNorm = 1.0;
        double pendingDamageDealt;
        double pendingDamageTaken;
        long lastSeenTick;
    }

    /** Immutable values read before a decision; recordDecision resets the counters. */
    public static final class Snapshot {
        public final double[] features;
        public final String previousRole;
        public final int ticksSinceRoleChange;
        public final double previousDestOffsetXBlocks;
        public final double previousDestOffsetZBlocks;
        public final double hpDelta;
        public final double damageDealtSinceLastDecision;
        public final double damageTakenSinceLastDecision;
        public final int enemyCountDelta;
        public final double previousTargetDistanceNorm;

        private Snapshot(double[] features, String previousRole, int ticksSinceRoleChange,
                         double previousDestOffsetXBlocks, double previousDestOffsetZBlocks,
                         double hpDelta, double damageDealtSinceLastDecision,
                         double damageTakenSinceLastDecision, int enemyCountDelta,
                         double previousTargetDistanceNorm) {
            this.features = features;
            this.previousRole = previousRole;
            this.ticksSinceRoleChange = ticksSinceRoleChange;
            this.previousDestOffsetXBlocks = previousDestOffsetXBlocks;
            this.previousDestOffsetZBlocks = previousDestOffsetZBlocks;
            this.hpDelta = hpDelta;
            this.damageDealtSinceLastDecision = damageDealtSinceLastDecision;
            this.damageTakenSinceLastDecision = damageTakenSinceLastDecision;
            this.enemyCountDelta = enemyCountDelta;
            this.previousTargetDistanceNorm = previousTargetDistanceNorm;
        }
    }

    private static final Map<UUID, State> STATES = new HashMap<>();

    private CommanderNn2History() {}

    public static synchronized void clear() {
        STATES.clear();
    }

    public static synchronized void recordDamageDealt(EntityMaid maid, float amount) {
        if (maid == null || !(amount > 0.0F) || Float.isNaN(amount) || Float.isInfinite(amount)) return;
        if (ArenaController.INSTANCE.arenaIdFor(maid) == null) return;
        State state = stateFor(maid.getUUID());
        state.pendingDamageDealt += amount;
    }

    public static synchronized void recordDamageTaken(EntityMaid maid, float amount) {
        if (maid == null || !(amount > 0.0F) || Float.isNaN(amount) || Float.isInfinite(amount)) return;
        if (ArenaController.INSTANCE.arenaIdFor(maid) == null) return;
        State state = stateFor(maid.getUUID());
        state.pendingDamageTaken += amount;
    }

    private static State stateFor(UUID maidId) {
        State state = STATES.get(maidId);
        if (state == null) {
            state = new State();
            STATES.put(maidId, state);
        }
        return state;
    }

    private static void prune(long now) {
        if (STATES.size() <= MAX_TRACKED_MAIDS) return;
        Iterator<Map.Entry<UUID, State>> iterator = STATES.entrySet().iterator();
        while (iterator.hasNext()) {
            State state = iterator.next().getValue();
            if (state.lastSeenTick > 0 && now - state.lastSeenTick > STALE_TICKS) {
                iterator.remove();
            }
        }
    }

    /** Read the history block without mutating the stored previous-decision state. */
    public static synchronized Snapshot snapshot(EntityMaid maid, long now, int livingEnemyCount) {
        double[] out = new double[FEATURE_COUNT];
        if (maid == null) return defaults(out);
        State state = STATES.get(maid.getUUID());
        if (state == null || !state.hasPrevious) return defaults(out);

        for (int i = 0; i < ROLES.length; i++) {
            if (ROLES[i].equals(state.lastRole)) {
                out[i] = 1.0;
                break;
            }
        }
        int ticksSince = (int) Math.max(0L, Math.min(200L, now - state.roleChangedTick));
        out[8] = clamp01(ticksSince / 200.0);
        double dx = 0.0;
        double dz = 0.0;
        if (state.previousPosition != null && state.previousDestination != null) {
            dx = state.previousDestination.x - state.previousPosition.x;
            dz = state.previousDestination.z - state.previousPosition.z;
        }
        out[9] = clamp01(0.5 + 0.5 * clampSigned((dx / 16.0) / 1.0, 1.0));
        out[10] = clamp01(0.5 + 0.5 * clampSigned((dz / 16.0) / 1.0, 1.0));
        double maxHealth = Math.max(1.0, state.previousMaxHealth);
        double hpDelta = (maid.getHealth() - state.previousHealth) / maxHealth;
        out[11] = clamp01(0.5 + 0.5 * clampSigned(hpDelta, 1.0));
        out[12] = clamp01(state.pendingDamageDealt / DAMAGE_SCALE);
        out[13] = clamp01(state.pendingDamageTaken / DAMAGE_SCALE);
        int delta = livingEnemyCount - state.previousEnemyCount;
        out[14] = clamp01(0.5 + 0.5 * clampSigned(delta / 8.0, 1.0));
        out[15] = clamp01(state.previousTargetDistanceNorm);
        return new Snapshot(out, state.lastRole, ticksSince,
                dx, dz, (maid.getHealth() - state.previousHealth),
                state.pendingDamageDealt, state.pendingDamageTaken, delta,
                clamp01(state.previousTargetDistanceNorm));
    }

    private static Snapshot defaults(double[] out) {
        // No earlier decision for this maid: neutral values, previous role all zero.
        out[8] = 1.0;
        out[9] = 0.5;
        out[10] = 0.5;
        out[11] = 0.5;
        out[12] = 0.0;
        out[13] = 0.0;
        out[14] = 0.5;
        out[15] = 1.0;
        return new Snapshot(out, null, 200, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 1.0);
    }

    /**
     * Record the just-issued decision as the new "previous step" and reset the
     * between-decision damage counters.
     */
    public static synchronized void recordDecision(EntityMaid maid, String role, Vec3 destination,
                                                   long now, int livingEnemyCount,
                                                   double[] baseFeatures) {
        if (maid == null) return;
        prune(now);
        State state = stateFor(maid.getUUID());
        if (state.hasPrevious && role != null && !role.equals(state.lastRole)) {
            state.roleChangedTick = now;
        } else if (!state.hasPrevious) {
            state.roleChangedTick = now;
        }
        state.hasPrevious = true;
        state.lastRole = role;
        state.previousPosition = maid.position();
        state.previousDestination = destination;
        state.previousHealth = maid.getHealth();
        state.previousMaxHealth = maid.getMaxHealth();
        state.previousEnemyCount = livingEnemyCount;
        if (baseFeatures != null && baseFeatures.length > 81) {
            state.previousTargetDistanceNorm = clamp01(baseFeatures[81]);
        } else {
            state.previousTargetDistanceNorm = 1.0;
        }
        state.pendingDamageDealt = 0.0;
        state.pendingDamageTaken = 0.0;
        state.lastSeenTick = now;
    }

    private static double clampSigned(double value, double limit) {
        if (Double.isNaN(value) || value <= -limit) return -limit;
        if (value >= limit) return limit;
        return value;
    }

    private static double clamp01(double value) {
        if (Double.isNaN(value) || value <= 0.0) return 0.0;
        if (value >= 1.0) return 1.0;
        return value;
    }
}
