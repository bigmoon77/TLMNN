package com.bigmoon77.maidmind.integration.tlm;

import com.google.gson.annotations.SerializedName;

/**
 * Immutable, validated Command Schema v1 payload for one maid.
 *
 * Enum wire values are explicitly serialized in lowercase so the Java runtime
 * and Python command encoder share one stable vocabulary. Java callers construct
 * this typed record, so unknown wire fields cannot enter through the runtime API;
 * Python independently rejects unknown JSON keys at ingestion boundaries.
 */
public record CommandFollowingCommand(
        @SerializedName("command_schema_version") int commandSchemaVersion,
        @SerializedName("role") Role role,
        @SerializedName("objective") Objective objective,
        @SerializedName("target_kind") TargetKind targetKind,
        @SerializedName("target_slot") int targetSlot,
        @SerializedName("goal_dx") double goalDx,
        @SerializedName("goal_dz") double goalDz,
        @SerializedName("approach") Approach approach,
        @SerializedName("engagement") Engagement engagement,
        @SerializedName("allow_melee") boolean allowMelee,
        @SerializedName("retreat_health_ratio") double retreatHealthRatio,
        @SerializedName("priority") double priority,
        @SerializedName("duration_ticks") int durationTicks
) {
    public static final int SCHEMA_VERSION = 1;
    public static final int MAX_TARGET_SLOT = 31;
    public static final double MAX_GOAL_OFFSET = 16.0;
    public static final int MAX_DURATION_TICKS = 72_000;

    public CommandFollowingCommand {
        if (commandSchemaVersion != SCHEMA_VERSION) {
            throw new IllegalArgumentException("Unsupported command schema version");
        }
        if (role == null || objective == null || targetKind == null
                || approach == null || engagement == null) {
            throw new IllegalArgumentException("Command enum fields must not be null");
        }
        if (targetSlot < -1 || targetSlot > MAX_TARGET_SLOT) {
            throw new IllegalArgumentException("targetSlot must be -1 or between 0 and 31");
        }
        if (!Double.isFinite(goalDx) || Math.abs(goalDx) > MAX_GOAL_OFFSET
                || !Double.isFinite(goalDz) || Math.abs(goalDz) > MAX_GOAL_OFFSET) {
            throw new IllegalArgumentException("Command goal offsets must be finite and within +/-16");
        }
        if (!Double.isFinite(retreatHealthRatio) || retreatHealthRatio < 0.0
                || retreatHealthRatio > 1.0
                || !Double.isFinite(priority) || priority < 0.0 || priority > 1.0) {
            throw new IllegalArgumentException("Command ratios and priority must be between 0 and 1");
        }
        if (durationTicks < 1 || durationTicks > MAX_DURATION_TICKS) {
            throw new IllegalArgumentException("durationTicks must be between 1 and 72000");
        }
        if ((targetKind == TargetKind.NONE || targetKind == TargetKind.POSITION) && targetSlot != -1) {
            throw new IllegalArgumentException("targetSlot must be -1 for NONE or POSITION targets");
        }
        if ((targetKind == TargetKind.HOSTILE || targetKind == TargetKind.ALLY) && targetSlot == -1) {
            throw new IllegalArgumentException("entity targets require a valid targetSlot");
        }
        if (objective == Objective.ATTACK_TARGET && targetKind != TargetKind.HOSTILE) {
            throw new IllegalArgumentException("ATTACK_TARGET requires a HOSTILE target");
        }
        if (objective == Objective.MOVE_TO_POINT && targetKind != TargetKind.POSITION) {
            throw new IllegalArgumentException("MOVE_TO_POINT requires a POSITION target");
        }
        if (objective == Objective.PROTECT_ALLY && targetKind != TargetKind.ALLY) {
            throw new IllegalArgumentException("PROTECT_ALLY requires an ALLY target");
        }
    }

    public static CommandFollowingCommand none() {
        return new CommandFollowingCommand(
                SCHEMA_VERSION,
                Role.NONE,
                Objective.NONE,
                TargetKind.NONE,
                -1,
                0.0,
                0.0,
                Approach.NONE,
                Engagement.NONE,
                false,
                0.0,
                0.0,
                1
        );
    }

    public enum Role {
        @SerializedName("none") NONE,
        @SerializedName("assault") ASSAULT,
        @SerializedName("flanker") FLANKER,
        @SerializedName("guard") GUARD
    }

    public enum Objective {
        @SerializedName("none") NONE,
        @SerializedName("attack_target") ATTACK_TARGET,
        @SerializedName("move_to_point") MOVE_TO_POINT,
        @SerializedName("protect_ally") PROTECT_ALLY
    }

    public enum TargetKind {
        @SerializedName("none") NONE,
        @SerializedName("hostile") HOSTILE,
        @SerializedName("ally") ALLY,
        @SerializedName("position") POSITION
    }

    public enum Approach {
        @SerializedName("none") NONE,
        @SerializedName("direct") DIRECT,
        @SerializedName("left_flank") LEFT_FLANK,
        @SerializedName("right_flank") RIGHT_FLANK,
        @SerializedName("retreat") RETREAT,
        @SerializedName("hold") HOLD
    }

    public enum Engagement {
        @SerializedName("none") NONE,
        @SerializedName("free") FREE,
        @SerializedName("ranged_preferred") RANGED_PREFERRED,
        @SerializedName("melee_only") MELEE_ONLY,
        @SerializedName("avoid_combat") AVOID_COMBAT
    }
}
