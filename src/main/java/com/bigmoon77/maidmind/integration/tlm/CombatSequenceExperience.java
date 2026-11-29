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
