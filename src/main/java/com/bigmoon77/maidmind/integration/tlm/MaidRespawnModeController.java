package com.bigmoon77.maidmind.integration.tlm;

import com.bigmoon77.maidmind.MaidMind;
import net.minecraft.server.MinecraftServer;

/**
 * Exposes the world-persistent respawn mode independently from learning mode.
 */
public final class MaidRespawnModeController {
    private static volatile MaidRespawnMode mode = MaidRespawnMode.DISABLED;
    private static volatile MaidMindWorldData worldData;

    private MaidRespawnModeController() {
    }

    public static void initialize(MinecraftServer server) {
        worldData = MaidMindWorldData.get(server);
        mode = worldData.getRespawnMode();
        MaidMind.LOGGER.info("[リスポーン] 保存済みモードを読み込みました: {}", mode.id());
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
        MaidMindWorldData data = worldData;
        if (data != null) {
            data.setRespawnMode(nextMode);
        }
        MaidMind.LOGGER.info(
                "[リスポーン] モードを変更しました: 変更前={} 変更後={}",
                previousMode.id(),
                nextMode.id()
        );
    }

    public static void clear() {
        worldData = null;
        mode = MaidRespawnMode.DISABLED;
    }
}
