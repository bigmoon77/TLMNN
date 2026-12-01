package com.bigmoon77.maidmind.integration.tlm;

import net.minecraft.network.chat.Component;
import net.minecraft.server.MinecraftServer;

/**
 * Sends learning lifecycle notifications to the in-game server chat.
 */
public final class LearningChatNotifier {
    private static final String MESSAGE_PREFIX = "[MaidMind] ";

    private LearningChatNotifier() {
    }

    public static void broadcast(MinecraftServer server, String message) {
        if (server == null || message == null || message.isBlank()) {
            return;
        }

        server.execute(() -> server.getPlayerList().broadcastSystemMessage(
                Component.literal(MESSAGE_PREFIX + message),
                false
        ));
    }
}
