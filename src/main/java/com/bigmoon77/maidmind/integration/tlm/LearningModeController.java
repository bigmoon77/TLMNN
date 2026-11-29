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
                "[学習] モードを変更しました: 変更前={} 変更後={}",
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
                    "読み込み済みモデルで推論します。モデルの重みは更新しません。";
            case CONTINUOUS ->
                    "経験データが設定件数に達するたび、バックグラウンドで強化学習を実行し、検証済み候補を安全なタイミングで反映します。";
            case BATCH ->
                    "経験データを蓄積します。/maidmind learning train で一括学習を開始します。";
        };
    }
}
