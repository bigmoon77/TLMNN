package com.bigmoon77.maidmind.integration.tlm;

import com.bigmoon77.maidmind.MaidMind;
import com.github.tartaricacid.touhoulittlemaid.entity.passive.EntityMaid;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.UUID;

/**
 * Joins an executed action with the reward and observation collected during
 * its fixed-duration step. All world access is performed on the server thread.
 */
public final class CombatExperienceRecorder {
    public static final CombatExperienceRecorder INSTANCE = new CombatExperienceRecorder();

    public static final int DEFAULT_STEP_DURATION_TICKS = 20;

    private static final CombatObservationEncoder OBSERVATION_ENCODER =
            CombatObservationEncoder.defaultEncoder();

    private final Map<UUID, PendingStep> pendingSteps = new LinkedHashMap<>();
    private int stepDurationTicks = DEFAULT_STEP_DURATION_TICKS;

    private CombatExperienceRecorder() {
    }

    /**
     * Starts a transition after its action has been successfully applied.
     */
    public boolean begin(EntityMaid maid, CombatObservation observation, CombatAction action) {
        UUID maidUuid = maid.getUUID();
        if (pendingSteps.containsKey(maidUuid)) {
            return false;
        }

        CombatRewardTracker.INSTANCE.drain(maidUuid);
        pendingSteps.put(maidUuid, new PendingStep(
                maid,
                observation,
                action.id(),
                maid.level().getGameTime()
        ));
        return true;
    }

    /**
     * Completes steps whose fixed action window has elapsed.
     */
    public void tick() {
        for (Map.Entry<UUID, PendingStep> entry : Map.copyOf(pendingSteps).entrySet()) {
            UUID maidUuid = entry.getKey();
            PendingStep pending = entry.getValue();
            EntityMaid maid = pending.maid();
            if (maid.isRemoved() || !maid.isAlive()) {
                finish(maidUuid, pending, null, true);
                continue;
            }

            long currentGameTime = maid.level().getGameTime();
            if (currentGameTime - pending.gameTime() < stepDurationTicks) {
                continue;
            }

            CombatObservation nextObservation = CombatObservation.capture(maid);
            finish(maidUuid, pending, nextObservation, false);
        }
    }

    /**
     * Closes an active transition when its maid dies.
     *
     * Call after the death reward has been recorded.
     */
    public void onMaidDeath(UUID maidUuid) {
        PendingStep pending = pendingSteps.get(maidUuid);
        if (pending != null) {
            finish(maidUuid, pending, null, true);
        }
    }

    private void finish(
            UUID maidUuid,
            PendingStep pending,
            CombatObservation nextObservation,
            boolean terminal
    ) {
        if (pendingSteps.get(maidUuid) != pending) {
            return;
        }

        CombatRewardTracker.CombatReward reward =
                CombatRewardTracker.INSTANCE.drain(maidUuid);
        CombatExperience experience = new CombatExperience(
                maidUuid,
                pending.observation().gameTime(),
                pending.observation(),
                pending.actionId(),
                reward.totalReward(),
                nextObservation,
                terminal
        );

        CombatObservationEncoder.EncodedCombatObservation encodedObservation =
                OBSERVATION_ENCODER.encode(experience.observation());
        CombatObservationEncoder.EncodedCombatObservation encodedNextObservation =
                nextObservation == null ? null : OBSERVATION_ENCODER.encode(nextObservation);
        validateEncodedObservation(encodedObservation);
        if (encodedNextObservation != null) {
            validateEncodedObservation(encodedNextObservation);
        }

        CombatExperienceBuffer.INSTANCE.add(experience);
        CombatExperienceStorage.append(experience, encodedObservation, encodedNextObservation);
        pendingSteps.remove(maidUuid);

        MaidMind.LOGGER.info(
                "[CombatExperience] Stored: maid={} action={} reward={} terminal={} durationTicks={} bufferSize={} schemaVersion={} inputSize={} schemaFingerprint={}",
                maidUuid,
                CombatAction.fromId(pending.actionId()),
                reward.totalReward(),
                terminal,
                terminal ? "terminal" : nextObservation.gameTime() - pending.gameTime(),
                CombatExperienceBuffer.INSTANCE.size(maidUuid),
                encodedObservation.schemaVersion(),
                encodedObservation.size(),
                encodedObservation.schemaFingerprint()
        );
    }

    private void validateEncodedObservation(
            CombatObservationEncoder.EncodedCombatObservation encodedObservation
    ) {
        for (double value : encodedObservation.values()) {
            if (!Double.isFinite(value)) {
                throw new IllegalStateException("Combat observation encoder produced a non-finite value");
            }
        }
    }

    /**
     * Cancels an unfinished transition when a maid unloads without dying.
     */
    public void cancel(UUID maidUuid) {
        pendingSteps.remove(maidUuid);
    }

    public boolean hasPendingStep(UUID maidUuid) {
        return pendingSteps.containsKey(maidUuid);
    }

    public int getPendingStepCount() {
        return pendingSteps.size();
    }

    private record PendingStep(
            EntityMaid maid,
            CombatObservation observation,
            int actionId,
            long gameTime
    ) {
    }
}
