package com.bigmoon77.maidmind.command;

import com.bigmoon77.maidmind.integration.tlm.MaidRespawnMode;
import com.bigmoon77.maidmind.integration.tlm.MaidRespawnModeController;
import com.mojang.brigadier.arguments.StringArgumentType;
import net.minecraft.commands.CommandSourceStack;
import net.minecraft.commands.Commands;
import net.minecraft.commands.SharedSuggestionProvider;
import net.minecraft.network.chat.Component;
import com.mojang.brigadier.context.CommandContext;
import net.minecraftforge.event.RegisterCommandsEvent;

import java.util.Arrays;

/**
 * Registers commands for the independent maid respawn setting.
 */
public final class MaidRespawnCommand {
    private MaidRespawnCommand() {
    }

    public static void register(RegisterCommandsEvent event) {
        event.getDispatcher().register(
                Commands.literal("maidmind")
                        .requires(source -> source.hasPermission(2))
                        .then(Commands.literal("respawn")
                                .then(Commands.literal("status")
                                        .executes(context -> showStatus(context.getSource())))
                                .then(Commands.literal("mode")
                                        .then(Commands.argument("mode", StringArgumentType.word())
                                                .suggests((context, builder) ->
                                                        SharedSuggestionProvider.suggest(
                                                                Arrays.stream(MaidRespawnMode.values())
                                                                        .map(MaidRespawnMode::id),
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

    private static int showStatus(CommandContext<CommandSourceStack> context) {
        MaidRespawnMode mode = MaidRespawnModeController.getMode();
        context.getSource().sendSuccess(
                () -> Component.literal("現在のメイド復活モード: " + mode.getDisplayName() + " (" + mode.id() + ")。"
                        + getDescription(mode)),
                false
        );
        return 1;
    }

    private static int setMode(CommandSourceStack source, String modeId) {
        MaidRespawnMode mode;
        try {
            mode = MaidRespawnMode.fromId(modeId);
        } catch (IllegalArgumentException exception) {
            source.sendFailure(Component.literal(
                    "不明な復活モードです。使用可能なモード: disabled, automatic"
            ));
            return 0;
        }

        MaidRespawnModeController.setMode(mode);
        source.sendSuccess(
                () -> Component.literal("メイド復活モードを「" + mode.getDisplayName()
                        + " (" + mode.id() + ")」に変更しました。" + getDescription(mode)),
                true
        );
        return 1;
    }

    private static String getDescription(MaidRespawnMode mode) {
        return switch (mode) {
            case DISABLED -> "死亡時は自動復活しません。";
            case AUTOMATIC -> "所有者のいるメイドが死亡すると、安全な近傍座標を探して復活させます。";
        };
    }
}
