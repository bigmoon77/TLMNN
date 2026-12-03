package com.bigmoon77.maidmind.integration.tlm;

import com.bigmoon77.maidmind.MaidMind;

import java.util.Objects;

/**
 * Validates, encodes, and persists a completed unified-policy sequence sample.
 *
 * The runtime policy calls record only after its complete output sequence has
 * finished executing. The reward therefore belongs to the whole sequence,
 * not to an independently trained movement or attack sub-policy.
 */
public final class CombatSequenceRecorder {
    public static final CombatSequenceRecorder INSTANCE = new CombatSequenceRecorder();

    private static final CombatObservationEncoder OBSERVATION_ENCODER =
            CombatObservationEncoder.defaultEncoder();

    private CombatSequenceRecorder() {
    }

    public void record(CombatSequenceExperience experience) {
        Objects.requireNonNull(experience, "experience");

        CombatObservationEncoder.EncodedCombatObservation observation =
                OBSERVATION_ENCODER.encode(experience.observation());
        CombatObservationEncoder.EncodedCombatObservation nextObservation =
                experience.nextObservation() == null
                        ? null
                        : OBSERVATION_ENCODER.encode(experience.nextObservation());

        validate(observation);
        if (nextObservation != null) {
            validate(nextObservation);
        }

        CombatSequenceExperienceStorage.append(
                experience,
                observation,
                nextObservation
        );
        RecentSequenceHistory.record(experience, observation);

        MaidMind.LOGGER.info(
                "[CombatSequence] Stored: maid={} steps={} reward={} terminal={} inputSize={} schemaFingerprint={}",
                experience.maidUuid(),
                experience.actions().size(),
                experience.reward(),
                experience.terminal(),
                observation.size(),
                observation.schemaFingerprint()
        );
    }

    private void validate(
            CombatObservationEncoder.EncodedCombatObservation observation
    ) {
        for (double value : observation.values()) {
            if (!Double.isFinite(value)) {
                throw new IllegalStateException(
                        "Combat observation encoder produced a non-finite value"
                );
            }
        }
    }
}
