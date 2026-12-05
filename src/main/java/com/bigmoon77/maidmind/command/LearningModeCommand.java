package com.bigmoon77.maidmind.command;

import com.bigmoon77.maidmind.integration.tlm.LearningMode;
import com.bigmoon77.maidmind.integration.tlm.LearningModeController;
import com.bigmoon77.maidmind.integration.tlm.LearningTrainingManager;
import com.mojang.brigadier.arguments.StringArgumentType;
import net.minecraft.commands.CommandSourceStack;
import net.minecraft.commands.Commands;
import net.minecraft.commands.SharedSuggestionProvider;
import net.minecraft.network.chat.Component;
import net.minecraftforge.event.RegisterCommandsEvent;

import java.util.Arrays;

public final class LearningModeCommand {
    private LearningModeCommand() {
    }

    public static void register(RegisterCommandsEvent event) {
        event.getDispatcher().register(
                Commands.literal("maidmind")
                        .requires(source -> source.hasPermission(2))
                        .then(Commands.literal("learning")
                                .then(Commands.literal("status")
                                        .executes(context -> showStatus(context.getSource())))
                                .then(Commands.literal("train")
                                        .executes(context -> startBatchTraining(context.getSource(), false))
                                        .then(Commands.literal("episodic")
                                                .executes(context -> startBatchTraining(context.getSource(), true))))
                                .then(Commands.literal("mode")
                                        .then(Commands.argument("mode", StringArgumentType.word())
                                                .suggests((context, builder) ->
                                                        SharedSuggestionProvider.suggest(
                                                                Arrays.stream(LearningMode.values())
                                                                        .map(LearningMode::id),
                                                                builder
                                                        )
                                                )
                                                .executes(context -> setMode(
                                                        context.getSource(),
                                                        StringArgumentType.getString(context, "mode")
                                                ))
                                        )
                                )
                        )
        );
    }

    private static int showStatus(CommandSourceStack source) {
        LearningMode mode = LearningModeController.getMode();
        source.sendSuccess(
                () -> Component.literal("現在の学習モード: " + mode.getDisplayName() + " (" + mode.id() + ")。"
                        + LearningModeController.getModeDescription(mode)
                        + " 学習状態: " + LearningTrainingManager.INSTANCE.getStatus()),
                false
        );
        return 1;
    }

    private static int startBatchTraining(CommandSourceStack source, boolean forceEpisodic) {
        if (LearningModeController.getMode() != LearningMode.BATCH) {
            source.sendFailure(Component.literal(
                    "先に /maidmind learning mode batch を実行してください。"
            ));
            return 0;
        }
        boolean started = forceEpisodic
                ? LearningTrainingManager.INSTANCE.requestBatchTrainingWithEpisodic()
                : LearningTrainingManager.INSTANCE.requestBatchTraining();
        if (!started) {
            source.sendFailure(Component.literal(
                    "バッチ学習を開始できません。経験データが2件未満、学習中、または設定パスに問題があります。"
            ));
            return 0;
        }
        source.sendSuccess(
                () -> Component.literal(forceEpisodic
                        ? "バッチ強化学習とEpisodic学習・評価を一回限りで開始しました。"
                        : "バッチ強化学習をバックグラウンドで開始しました。"),
                true
        );
        return 1;
    }

    private static int setMode(CommandSourceStack source, String modeId) {
        LearningMode mode;
        try {
            mode = LearningMode.fromId(modeId);
        } catch (IllegalArgumentException exception) {
            source.sendFailure(Component.literal(
                    "不明な学習モードです。使用可能なモード: inference_only, continuous, batch"
            ));
            return 0;
        }

        LearningModeController.setMode(mode);
        source.sendSuccess(
                () -> Component.literal("学習モードを「" + mode.getDisplayName() + " (" + mode.id() + ")」に変更しました。"
                        + LearningModeController.getModeDescription(mode)
                        + " このワールドに保存しました。"),
                true
        );
        return 1;
    }
}
