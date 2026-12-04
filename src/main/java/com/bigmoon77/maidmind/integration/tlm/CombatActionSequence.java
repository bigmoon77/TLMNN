package com.bigmoon77.maidmind.integration.tlm;

import java.util.List;
import java.util.Objects;

/**
 * One ordered action sequence emitted by the unified combat policy.
 *
 * A sequence is the policy output unit: movement and attacks share one
 * ordered token stream and are never delegated to separate policies.
 */
public record CombatActionSequence(List<ActionStep> steps) {
    // Experiment (branch experiment/short-sequence-2): at most 2 non-END
    // actions plus the final END_SEQUENCE token, i.e. 3 tokens total.
    // Short sequences force frequent replanning from fresh observations
    // (inference runs every 5 ticks, only when no sequence is executing).
    // 32-token datasets and checkpoints are incompatible with this branch.
    public static final int MAX_STEPS = 3;
    public static final int GRID_RADIUS = 8;
    public static final int GRID_WIDTH = GRID_RADIUS * 2 + 1;
    public static final int MAX_ENTITY_TARGETS = 32;
    public static final int MAX_WAIT_TICKS = 200;

    public CombatActionSequence {
        Objects.requireNonNull(steps, "steps");
        steps = List.copyOf(steps);
        if (steps.isEmpty()) {
            throw new IllegalArgumentException("An action sequence must contain at least one step");
        }
        if (steps.size() > MAX_STEPS) {
            throw new IllegalArgumentException("An action sequence cannot exceed " + MAX_STEPS + " tokens");
        }
        if (steps.get(steps.size() - 1).actionType() != ActionType.END_SEQUENCE) {
            throw new IllegalArgumentException("An action sequence must end with END_SEQUENCE");
        }
        for (int index = 0; index < steps.size() - 1; index++) {
            if (steps.get(index).actionType() == ActionType.END_SEQUENCE) {
                throw new IllegalArgumentException("END_SEQUENCE must be the final token");
            }
        }
    }

    public enum ActionType {
        MOVE_TO_CELL(0),
        ATTACK_TARGET(1),
        WAIT(2),
        END_SEQUENCE(3),
        RAISE_SHIELD(4),
        LOWER_SHIELD(5);

        private final int id;

        ActionType(int id) {
            this.id = id;
        }

        public int id() {
            return id;
        }

        public static ActionType fromId(int id) {
            for (ActionType type : values()) {
                if (type.id == id) {
                    return type;
                }
            }
            throw new IllegalArgumentException("Unknown sequence action type id: " + id);
        }
    }

    /**
     * One token in the shared movement-and-combat sequence.
     *
     * MOVE_TO_CELL uses grid offsets relative to the observation's maid
     * position. ATTACK_TARGET refers to the nearest-first entity slot in the
     * same observation. WAIT uses durationTicks; RAISE_SHIELD and LOWER_SHIELD
     * change native shield item use without additional arguments.
     */
    public record ActionStep(
            ActionType actionType,
            int gridX,
            int gridZ,
            int targetIndex,
            int durationTicks
    ) {
        public ActionStep {
            Objects.requireNonNull(actionType, "actionType");

            switch (actionType) {
                case MOVE_TO_CELL -> {
                    if (gridX < -GRID_RADIUS || gridX > GRID_RADIUS
                            || gridZ < -GRID_RADIUS || gridZ > GRID_RADIUS) {
                        throw new IllegalArgumentException("Movement cell is outside the 17x17 observation grid");
                    }
                    if (targetIndex != -1 || durationTicks != 0) {
                        throw new IllegalArgumentException("MOVE_TO_CELL cannot specify a target or duration");
                    }
                }
                case ATTACK_TARGET -> {
                    if (gridX != 0 || gridZ != 0
                            || targetIndex < 0 || targetIndex >= MAX_ENTITY_TARGETS
                            || durationTicks != 0) {
                        throw new IllegalArgumentException("Invalid ATTACK_TARGET arguments");
                    }
                }
                case WAIT -> {
                    if (gridX != 0 || gridZ != 0 || targetIndex != -1
                            || durationTicks < 1 || durationTicks > MAX_WAIT_TICKS) {
                        throw new IllegalArgumentException("Invalid WAIT arguments");
                    }
                }
                case RAISE_SHIELD, LOWER_SHIELD -> {
                    if (gridX != 0 || gridZ != 0 || targetIndex != -1 || durationTicks != 0) {
                        throw new IllegalArgumentException("Shield actions cannot specify arguments");
                    }
                }
                case END_SEQUENCE -> {
                    if (gridX != 0 || gridZ != 0 || targetIndex != -1 || durationTicks != 0) {
                        throw new IllegalArgumentException("Invalid END_SEQUENCE arguments");
                    }
                }
            }
        }

        public static ActionStep moveToCell(int gridX, int gridZ) {
            return new ActionStep(ActionType.MOVE_TO_CELL, gridX, gridZ, -1, 0);
        }

        public static ActionStep attackTarget(int targetIndex) {
            return new ActionStep(ActionType.ATTACK_TARGET, 0, 0, targetIndex, 0);
        }

        public static ActionStep waitTicks(int durationTicks) {
            return new ActionStep(ActionType.WAIT, 0, 0, -1, durationTicks);
        }

        public static ActionStep raiseShield() {
            return new ActionStep(ActionType.RAISE_SHIELD, 0, 0, -1, 0);
        }

        public static ActionStep lowerShield() {
            return new ActionStep(ActionType.LOWER_SHIELD, 0, 0, -1, 0);
        }

        public static ActionStep endSequence() {
            return new ActionStep(ActionType.END_SEQUENCE, 0, 0, -1, 0);
        }
    }
}
