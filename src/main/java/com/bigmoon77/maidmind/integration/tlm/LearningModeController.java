package com.bigmoon77.maidmind.integration.tlm;

import com.bigmoon77.maidmind.MaidMind;
import net.minecraft.server.MinecraftServer;

/**
 * Exposes the world-persistent learning mode selected through /maidmind.
 */
public final class LearningModeController {
    private static volatile LearningMode mode = LearningMode.INFERENCE_ONLY;
    private static volatile MaidMindWorldData worldData;

    private LearningModeController() {
    }

    public static void initialize(MinecraftServer server) {
        worldData = MaidMindWorldData.get(server);
        mode = worldData.getLearningMode();
        MaidMind.LOGGER.info("[学習] 保存済みモードを読み込みました: {}", mode.id());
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
        MaidMindWorldData data = worldData;
        if (data != null) {
            data.setLearningMode(nextMode);
        }
        MaidMind.LOGGER.info(
                "[学習] モードを変更しました: 変更前={} 変更後={}",
                previousMode.id(),
                nextMode.id()
        );
    }

    public static void clear() {
        worldData = null;
        mode = LearningMode.INFERENCE_ONLY;
    }

    public static String getModeDescription(LearningMode selectedMode) {
        return switch (selectedMode) {
            case INFERENCE_ONLY ->
                    "読み込み済みモデルで推論します。モデルの重みは更新しません。";
            case CONTINUOUS ->
                    "経験データが設定件数に達するたび方策をバックグラウンド学習します。Episodic背景学習・評価は learning_episodic_background_enabled が有効で、前回試行から設定件数が増えた場合だけ実行します。";
            case BATCH ->
                    "経験データを蓄積します。/maidmind learning train で方策を学習します。/maidmind learning train episodic はEpisodic学習・評価も一回限り明示実行します。";
        };
    }
}
