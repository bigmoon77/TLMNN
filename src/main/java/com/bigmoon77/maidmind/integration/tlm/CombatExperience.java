package com.bigmoon77.maidmind.integration.tlm;

import java.util.Objects;
import java.util.UUID;

/**
 * One immutable state/action/reward/next-state transition for off-thread training.
 *
 * The action id is interpreted by the action-space definition used by the
 * policy. The action-space mapping must remain stable for every stored sample.
 */
public record CombatExperience(
        UUID maidUuid,
        long gameTime,
        CombatObservation observation,
        int actionId,
        double reward,
        CombatObservation nextObservation,
        boolean terminal
) {
    public CombatExperience {
        Objects.requireNonNull(maidUuid, "maidUuid");
        Objects.requireNonNull(observation, "observation");

        if (!maidUuid.equals(observation.maid().uuid())) {
            throw new IllegalArgumentException("maidUuid must match observation maid UUID");
        }
        if (actionId < 0) {
            throw new IllegalArgumentException("actionId must not be negative");
        }
        if (!Double.isFinite(reward)) {
            throw new IllegalArgumentException("reward must be finite");
        }
        if (gameTime != observation.gameTime()) {
            throw new IllegalArgumentException("gameTime must match observation game time");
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
