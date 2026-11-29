package com.bigmoon77.maidmind.integration.tlm;

import com.bigmoon77.maidmind.MaidMind;

/**
 * Holds the server-session learning mode selected through /maidmind.
 */
public final class LearningModeController {
    private static volatile LearningMode mode = LearningMode.INFERENCE_ONLY;

    private LearningModeController() {
    }

    public static LearningMode getMode() {
        return mode;
    }

    public static void setMode(LearningMode nextMode) {
        if (nextMode == null) {
            throw new IllegalArgumentException("Learning mode cannot be null");
        }
        LearningMode previousMode = mode;
        mode = nextMode;
        MaidMind.LOGGER.info(
                "[Learning] Mode changed: previous={} current={}",
                previousMode.id(),
                nextMode.id()
        );
    }

    public static void reset() {
        mode = LearningMode.INFERENCE_ONLY;
    }

    public static String getModeDescription(LearningMode selectedMode) {
        return switch (selectedMode) {
            case INFERENCE_ONLY ->
                    "Uses the loaded policy without updating model weights.";
            case CONTINUOUS ->
                    "Selected for continuous background training; the training backend is not connected yet, so inference remains active.";
            case BATCH ->
                    "Selected for deferred batch training; the training backend is not connected yet, so inference remains active.";
        };
    }
}
