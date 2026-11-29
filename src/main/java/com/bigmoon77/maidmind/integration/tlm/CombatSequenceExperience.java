package com.bigmoon77.maidmind.integration.tlm;

import java.util.List;
import java.util.Objects;
import java.util.UUID;

/**
 * Training sample whose label is a complete ordered movement-and-combat
 * sequence generated from one environment observation.
 */
public record CombatSequenceExperience(
        UUID maidUuid,
        long gameTime,
        CombatObservation observation,
        List<CombatActionSequence.ActionStep> actions,
        double reward,
        CombatObservation nextObservation,
        boolean terminal
) {
    public CombatSequenceExperience {
        Objects.requireNonNull(maidUuid, "maidUuid");
        Objects.requireNonNull(observation, "observation");
        Objects.requireNonNull(actions, "actions");
        actions = List.copyOf(actions);

        if (!maidUuid.equals(observation.maid().uuid())) {
            throw new IllegalArgumentException("maidUuid must match observation maid UUID");
        }
        if (gameTime != observation.gameTime()) {
            throw new IllegalArgumentException("gameTime must match observation game time");
        }
        if (!Double.isFinite(reward)) {
            throw new IllegalArgumentException("reward must be finite");
        }
        new CombatActionSequence(actions);
        int previousX = 0;
        int previousZ = 0;
        for (CombatActionSequence.ActionStep action : actions) {
            if (action.actionType() == CombatActionSequence.ActionType.MOVE_TO_CELL) {
                TerrainObservation.Cell cell = observation.terrain().cellAt(
                        action.gridX(),
                        action.gridZ()
                );
                if (cell == null || !cell.hasGround() || !cell.standable()) {
                    throw new IllegalArgumentException("Movement sequence contains a non-standable cell");
                }
                int deltaX = Math.abs(action.gridX() - previousX);
                int deltaZ = Math.abs(action.gridZ() - previousZ);
                if (deltaX > 1 || deltaZ > 1 || (deltaX == 0 && deltaZ == 0)) {
                    throw new IllegalArgumentException("Movement waypoints must form an adjacent-cell route");
                }
                previousX = action.gridX();
                previousZ = action.gridZ();
            } else if (action.actionType() == CombatActionSequence.ActionType.ATTACK_TARGET) {
                if (action.targetIndex() >= observation.nearbyEntities().size()) {
                    throw new IllegalArgumentException("Attack target index is outside the observation entity list");
                }
                CombatObservation.EntityObservation target =
                        observation.nearbyEntities().get(action.targetIndex());
                if (target.allied() || target.health() <= 0.0f) {
                    throw new IllegalArgumentException("Attack target must be a living non-allied entity");
                }
            }
        }
        if (!terminal && nextObservation == null) {
            throw new IllegalArgumentException("non-terminal experience requires nextObservation");
        }
        if (nextObservation != null) {
            if (!maidUuid.equals(nextObservation.maid().uuid())) {
                throw new IllegalArgumentException("nextObservation must belong to the same maid");
            }
            if (nextObservation.gameTime() < gameTime) {
                throw new IllegalArgumentException("nextObservation cannot precede observation");
            }
        }
    }
}
