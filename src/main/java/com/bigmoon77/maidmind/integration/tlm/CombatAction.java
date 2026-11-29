package com.bigmoon77.maidmind.integration.tlm;

/**
 * Stable action-space identifiers for the first combat controller.
 *
 * Keep explicit IDs stable after experience data has been persisted.
 */
public enum CombatAction {
    HOLD(0),
    APPROACH_TARGET(1),
    RETREAT_FROM_TARGET(2),
    ATTACK_TARGET(3);

    private final int id;

    CombatAction(int id) {
        this.id = id;
    }

    public int id() {
        return id;
    }

    public static CombatAction fromId(int id) {
        for (CombatAction action : values()) {
            if (action.id == id) {
                return action;
            }
        }
        throw new IllegalArgumentException("Unknown combat action id: " + id);
    }
}
