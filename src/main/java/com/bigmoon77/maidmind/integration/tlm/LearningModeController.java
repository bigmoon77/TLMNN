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
                    "常時学習モードを選択中です。学習機能は未接続のため、現在は推論のみ実行します。";
            case BATCH ->
                    "バッチ学習モードを選択中です。学習機能は未接続のため、現在は推論のみ実行します。";
        };
    }
}
