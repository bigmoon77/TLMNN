package com.bigmoon77.maidmind.command;

import com.bigmoon77.maidmind.commander.CommanderCommand;
import com.bigmoon77.maidmind.commander.CommanderController;
import com.bigmoon77.maidmind.commander.NeuralCommander;
import com.bigmoon77.maidmind.commander.RuleCommander;
import com.github.tartaricacid.touhoulittlemaid.entity.passive.EntityMaid;
import com.mojang.brigadier.arguments.DoubleArgumentType;
import com.mojang.brigadier.arguments.LongArgumentType;
import net.minecraft.commands.CommandSourceStack;
import net.minecraft.commands.Commands;
import net.minecraft.network.chat.Component;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;
import net.minecraftforge.event.RegisterCommandsEvent;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.world.entity.EntityType;
import net.minecraftforge.registries.ForgeRegistries;
import com.github.tartaricacid.touhoulittlemaid.world.data.MaidWorldData;
import java.util.UUID;

import java.util.Comparator;

/** Phase 0 debug entry point: fixed orders to the nearest maid, no NN. */
public final class CommanderDebugCommand {
    private CommanderDebugCommand() {}

    public static void register(RegisterCommandsEvent event) {
        event.getDispatcher().register(Commands.literal("maidmind")
                .requires(source -> source.hasPermission(2))
                .then(Commands.literal("commander")
                        .then(Commands.literal("move")
                                .then(Commands.argument("dx", DoubleArgumentType.doubleArg())
                                .then(Commands.argument("dy", DoubleArgumentType.doubleArg())
                                                .then(Commands.argument("dz", DoubleArgumentType.doubleArg())
                                                        .executes(ctx -> move(ctx.getSource(),
                                                                DoubleArgumentType.getDouble(ctx, "dx"),
                                                                DoubleArgumentType.getDouble(ctx, "dy"),
                                                                DoubleArgumentType.getDouble(ctx, "dz"), 200))
                                                        .then(Commands.argument("durationTicks", LongArgumentType.longArg(1, 72000))
                                                                .executes(ctx -> move(ctx.getSource(),
                                                                        DoubleArgumentType.getDouble(ctx, "dx"),
                                                                        DoubleArgumentType.getDouble(ctx, "dy"),
                                                                        DoubleArgumentType.getDouble(ctx, "dz"),
                                                                        LongArgumentType.getLong(ctx, "durationTicks"))))))))
                        .then(Commands.literal("hold").executes(ctx -> hold(ctx.getSource())))
                        .then(Commands.literal("clear").executes(ctx -> clear(ctx.getSource())))
                        .then(Commands.literal("status").executes(ctx -> status(ctx.getSource())))
                        .then(Commands.literal("spawn").executes(ctx -> spawn(ctx.getSource())))
                        .then(Commands.literal("auto")
                                .then(Commands.literal("on").executes(ctx -> auto(ctx.getSource(), true)))
                                .then(Commands.literal("nn").executes(ctx -> autoNn(ctx.getSource())))
                                .then(Commands.literal("off").executes(ctx -> auto(ctx.getSource(), false))))));
    }

    @SuppressWarnings("unchecked")
    private static int spawn(CommandSourceStack source) {
        ServerLevel level = source.getLevel();
        EntityType<?> type = ForgeRegistries.ENTITY_TYPES.getValue(
                new ResourceLocation("touhou_little_maid", "maid"));
        if (type == null) { source.sendFailure(Component.literal("maid entity type not found")); return 0; }
        EntityMaid maid = (EntityMaid) type.create(level);
        if (maid == null) { source.sendFailure(Component.literal("maid creation failed")); return 0; }
        Vec3 pos = source.getPosition();
        maid.setPos(pos.x + 0.5, pos.y, pos.z + 0.5);
        maid.setOwnerUUID(UUID.fromString("00000000-0000-0000-0000-000000000001"));
        maid.setHomeModeEnable(true);
        maid.setPersistenceRequired();
        level.addFreshEntity(maid);
        MaidWorldData.get(level).addInfo(maid);
        source.sendSuccess(() -> Component.literal("[Commander] spawned maid=" + maid.getUUID()
                + " pos=" + maid.position()), false);
        return 1;
    }

    private static int autoNn(CommandSourceStack source) {
        RuleCommander.INSTANCE.setEnabled(false);
        boolean ok = NeuralCommander.INSTANCE.setEnabled(true);
        source.sendSuccess(() -> Component.literal(
                "[NeuralCommander] enabled=" + ok
                        + " decisions=" + NeuralCommander.INSTANCE.decisionIndex()), false);
        return ok ? 1 : 0;
    }

    private static int auto(CommandSourceStack source, boolean enabled) {
        if (enabled) NeuralCommander.INSTANCE.setEnabled(false);
        RuleCommander.INSTANCE.setEnabled(enabled);
        source.sendSuccess(() -> Component.literal(
                "[RuleCommander] enabled=" + enabled
                        + " decisions=" + RuleCommander.INSTANCE.decisionIndex()), false);
        return 1;
    }

    private static EntityMaid nearestMaid(CommandSourceStack source) {
        ServerLevel level = source.getLevel();
        Vec3 pos = source.getPosition();
        return level.getEntitiesOfClass(EntityMaid.class, new AABB(pos, pos).inflate(64.0),
                        maid -> maid.isAlive() && !maid.isRemoved())
                .stream().min(Comparator.comparingDouble(maid -> maid.distanceToSqr(pos))).orElse(null);
    }

    private static int move(CommandSourceStack source, double dx, double dy, double dz, long duration) {
        EntityMaid maid = nearestMaid(source);
        if (maid == null) { source.sendFailure(Component.literal("近くにメイドがいない")); return 0; }
        long now = source.getLevel().getGameTime();
        Vec3 destination = maid.position().add(dx, dy, dz);
        CommanderController.Status status = CommanderController.INSTANCE.issue(maid,
                CommanderCommand.moveFixed(maid.getUUID(), destination, now, duration));
        source.sendSuccess(() -> Component.literal("[Commander] MOVE maid=" + maid.getUUID()
                + " dest=" + destination + " status=" + status), false);
        return 1;
    }

    private static int hold(CommandSourceStack source) {
        EntityMaid maid = nearestMaid(source);
        if (maid == null) { source.sendFailure(Component.literal("近くにメイドがいない")); return 0; }
        long now = source.getLevel().getGameTime();
        CommanderController.Status status = CommanderController.INSTANCE.issue(maid,
                CommanderCommand.hold(maid.getUUID(), now, 200));
        source.sendSuccess(() -> Component.literal("[Commander] HOLD maid=" + maid.getUUID() + " status=" + status), false);
        return 1;
    }

    private static int clear(CommandSourceStack source) {
        EntityMaid maid = nearestMaid(source);
        if (maid == null) { source.sendFailure(Component.literal("近くにメイドがいない")); return 0; }
        long now = source.getLevel().getGameTime();
        CommanderController.Status status = CommanderController.INSTANCE.issue(maid,
                CommanderCommand.clear(maid.getUUID(), now));
        source.sendSuccess(() -> Component.literal("[Commander] CLEAR maid=" + maid.getUUID() + " status=" + status), false);
        return 1;
    }

    private static int status(CommandSourceStack source) {
        var states = CommanderController.INSTANCE.states();
        if (states.isEmpty()) {
            source.sendSuccess(() -> Component.literal("[Commander] orders: none"), false);
            return 1;
        }
        states.forEach((uuid, state) -> source.sendSuccess(() -> Component.literal(
                "[Commander] maid=" + uuid + " type=" + state.command().type()
                        + " status=" + state.status()
                        + " expires=" + state.command().expiresTick()
                        + " interruptions=" + state.interruptions()), false));
        return 1;
    }
}
