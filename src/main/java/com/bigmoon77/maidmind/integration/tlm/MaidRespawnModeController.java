package com.bigmoon77.maidmind.integration.tlm;

import com.bigmoon77.maidmind.MaidMind;

/**
 * Holds the server-session respawn mode, independently from learning mode.
 */
public final class MaidRespawnModeController {
    private static volatile MaidRespawnMode mode = MaidRespawnMode.DISABLED;

    private MaidRespawnModeController() {
    }

    public static MaidRespawnMode getMode() {
        return mode;
    }

    public static void setMode(MaidRespawnMode nextMode) {
        if (nextMode == null) {
            throw new IllegalArgumentException("Maid respawn mode cannot be null");
        }

        MaidRespawnMode previousMode = mode;
        mode = nextMode;
        MaidMind.LOGGER.info(
                "[リスポーン] モードを変更しました: 変更前={} 変更後={}",
                previousMode.id(),
                nextMode.id()
        );
    }

    public static void reset() {
        mode = MaidRespawnMode.DISABLED;
    }
}
