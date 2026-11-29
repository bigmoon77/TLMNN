package com.bigmoon77.maidmind.integration.tlm;

/**
 * Result of validating and applying one combat action request.
 */
public enum CombatActionResult {
    ACCEPTED,
    MAID_UNAVAILABLE,
    MAID_CANNOT_MOVE,
    TARGET_REQUIRED,
    TARGET_NOT_FOUND,
    TARGET_INVALID,
    ACTION_NOT_SUPPORTED_BY_TASK,
    EXPERIENCE_STEP_ALREADY_PENDING,
    NO_SAFE_RETREAT_POSITION
}
