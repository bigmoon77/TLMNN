package com.bigmoon77.maidmind.command;

import com.bigmoon77.maidmind.commander.ArenaController;
import com.bigmoon77.maidmind.commander.CommanderCommand;
import com.bigmoon77.maidmind.commander.CommanderController;
import com.bigmoon77.maidmind.commander.NeuralCommander;
import com.bigmoon77.maidmind.commander.RuleCommander;
import com.github.tartaricacid.touhoulittlemaid.entity.passive.EntityMaid;
import com.mojang.brigadier.arguments.DoubleArgumentType;
import com.mojang.brigadier.arguments.IntegerArgumentType;
import com.mojang.brigadier.arguments.LongArgumentType;
import net.minecraft.commands.arguments.ResourceLocationArgument;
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

import java.util.Comparator;
import net.minecraft.core.BlockPos;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.entity.EntityType;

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
                        .then(Commands.literal("defend").executes(ctx -> simple(ctx.getSource(), "defend")))
                        .then(Commands.literal("guard").executes(ctx -> simple(ctx.getSource(), "guard")))
                        .then(Commands.literal("heal").executes(ctx -> simple(ctx.getSource(), "heal")))
                        .then(Commands.literal("holdfire")
                                .then(Commands.literal("on").executes(ctx -> holdFire(ctx.getSource(), true)))
                                .then(Commands.literal("off").executes(ctx -> holdFire(ctx.getSource(), false))))
                        .then(Commands.literal("clear").executes(ctx -> clear(ctx.getSource())))
                        .then(Commands.literal("status").executes(ctx -> status(ctx.getSource())))
                        .then(Commands.literal("spawn").executes(ctx -> spawn(ctx.getSource())))
                        .then(Commands.literal("arena")
                                .executes(ctx -> arena(ctx.getSource(), "minecraft:zombie", 2))
                                .then(Commands.literal("stop").executes(ctx -> arenaStop(ctx.getSource())))
                                .then(Commands.argument("enemy", ResourceLocationArgument.id())
                                        .executes(ctx -> arena(ctx.getSource(),
                                                ResourceLocationArgument.getId(ctx, "enemy").toString(), 2))
                                        .then(Commands.argument("count", IntegerArgumentType.integer(1, 16))
                                                .executes(ctx -> arena(ctx.getSource(),
                                                        ResourceLocationArgument.getId(ctx, "enemy").toString(),
                                                        IntegerArgumentType.getInteger(ctx, "count")))
                                                .then(Commands.argument("weaponItemId", ResourceLocationArgument.id())
                                                        .executes(ctx -> arena(ctx.getSource(),
                                                                ResourceLocationArgument.getId(ctx, "enemy").toString(),
                                                                IntegerArgumentType.getInteger(ctx, "count"),
                                                                ResourceLocationArgument.getId(ctx, "weaponItemId").toString()))))))
                        .then(Commands.literal("auto")
                                .then(Commands.literal("on").executes(ctx -> auto(ctx.getSource(), true)))
                                .then(Commands.literal("nn").executes(ctx -> autoNn(ctx.getSource())))
                                .then(Commands.literal("off").executes(ctx -> auto(ctx.getSource(), false))))));
    }

    private static int spawn(CommandSourceStack source) {
        Vec3 pos = source.getPosition();
        EntityMaid maid = ArenaController.spawnMaid(source.getLevel(),
                new Vec3(pos.x + 0.5, pos.y, pos.z + 0.5));
        if (maid == null) { source.sendFailure(Component.literal("maid creation failed")); return 0; }
        source.sendSuccess(() -> Component.literal("[Commander] spawned maid=" + maid.getUUID()
                + " pos=" + maid.position()), false);
        return 1;
    }

    /** Enclosed flat arena around the command source: floor, glass walls,
     *  3 maids vs 2 zombies, night. For contained combat verification. */
    private static int arena(CommandSourceStack source, String enemy, int enemyCount) {
        return arena(source, enemy, enemyCount, null);
    }

    private static int arena(CommandSourceStack source, String enemy, int enemyCount, String weapon) {
        ServerLevel level = source.getLevel();
        BlockPos center = BlockPos.containing(source.getPosition());
        int half = ArenaController.HALF;
        int floorY = center.getY() - 1;
        for (int x = -half; x <= half; x++) {
            for (int z = -half; z <= half; z++) {
                level.setBlock(new BlockPos(center.getX() + x, floorY, center.getZ() + z),
                        Blocks.STONE.defaultBlockState(), 3);
                for (int y = 1; y <= 4; y++) {
                    BlockPos pos = new BlockPos(center.getX() + x, floorY + y, center.getZ() + z);
                    boolean wall = Math.abs(x) == half || Math.abs(z) == half;
                    level.setBlock(pos, wall ? Blocks.GLASS.defaultBlockState()
                            : Blocks.AIR.defaultBlockState(), 3);
                }
            }
        }
        // Cover: staggered stone-brick walls with gaps, symmetric so
        // neither side gets a structural advantage.
        int[][] coverWalls = {
            // x, zStart, zEnd
            {-8, -10, -3}, {-8, 3, 10},
            {8, -10, -3}, {8, 3, 10},
            {0, -14, -8}, {0, 8, 14},
            {-14, -2, 2}, {14, -2, 2},
        };
        for (int[] wall : coverWalls) {
            for (int z = wall[1]; z <= wall[2]; z++) {
                for (int y = 1; y <= 3; y++) {
                    level.setBlock(new BlockPos(center.getX() + wall[0], floorY + y,
                            center.getZ() + z), Blocks.STONE_BRICKS.defaultBlockState(), 3);
                }
            }
        }
        // Free-standing pillars as partial cover.
        int[][] pillars = {{-4, -6}, {-4, 6}, {4, -6}, {4, 6}, {0, 0}};
        for (int[] pillar : pillars) {
            for (int y = 1; y <= 3; y++) {
                level.setBlock(new BlockPos(center.getX() + pillar[0], floorY + y,
                        center.getZ() + pillar[1]), Blocks.STONE_BRICKS.defaultBlockState(), 3);
            }
        }
        level.setDayTime(13000);
        ResourceLocation enemyId = ResourceLocation.tryParse(
                enemy.contains(":") ? enemy : "minecraft:" + enemy);
        if (enemyId == null || ForgeRegistries.ENTITY_TYPES.getValue(enemyId) == null) {
            source.sendFailure(Component.literal("unknown enemy type: " + enemy));
            return 0;
        }
        ResourceLocation weaponId = null;
        if (weapon != null) {
            weaponId = ResourceLocation.tryParse(weapon.contains(":") ? weapon : "minecraft:" + weapon);
            if (weaponId == null || ForgeRegistries.ITEMS.getValue(weaponId) == null) {
                source.sendFailure(Component.literal("unknown weapon item: " + weapon));
                return 0;
            }
        }
        final ResourceLocation armWeaponId = weaponId;
        ArenaController.INSTANCE.start(level, center, enemyId, enemyCount, 3, armWeaponId);
        source.sendSuccess(() -> Component.literal(
                "[Commander] arena ready center=" + center + " size=" + (half * 2 + 1)
                        + " maids=3 enemy=" + enemyId + "x" + enemyCount
                        + " weapon=" + (armWeaponId == null ? "bow" : armWeaponId)
                        + " episode loop on (arena stop to end). Use: maidmind commander auto on"), false);
        return 1;
    }

    private static int arenaStop(CommandSourceStack source) {
        ArenaController.INSTANCE.stop();
        source.sendSuccess(() -> Component.literal(
                "[Commander] arena episode loop stopped at episode "
                        + ArenaController.INSTANCE.episode()), false);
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
        if (ArenaController.INSTANCE.isActive()) {
            ArenaController.INSTANCE.setCommandersEnabled(enabled);
        } else {
            RuleCommander.INSTANCE.setEnabled(enabled);
        }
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

    private static int simple(CommandSourceStack source, String kind) {
        EntityMaid maid = nearestMaid(source);
        if (maid == null) { source.sendFailure(Component.literal("近くにメイドがいない")); return 0; }
        long now = source.getLevel().getGameTime();
        CommanderCommand command = switch (kind) {
            case "defend" -> CommanderCommand.defend(maid.getUUID(), null, now, 200);
            case "guard" -> CommanderCommand.guard(maid.getUUID(), maid.position(), now, 1200);
            default -> CommanderCommand.heal(maid.getUUID(), now, 600);
        };
        CommanderController.Status status = CommanderController.INSTANCE.issue(maid, command);
        source.sendSuccess(() -> Component.literal("[Commander] " + kind.toUpperCase()
                + " maid=" + maid.getUUID() + " status=" + status), false);
        return 1;
    }

    private static int holdFire(CommandSourceStack source, boolean value) {
        EntityMaid maid = nearestMaid(source);
        if (maid == null) { source.sendFailure(Component.literal("近くにメイドがいない")); return 0; }
        var state = CommanderController.INSTANCE.state(maid.getUUID());
        if (state.isEmpty()) { source.sendFailure(Component.literal("命令がない")); return 0; }
        CommanderController.INSTANCE.issue(maid, state.get().command().withHoldFire(value));
        source.sendSuccess(() -> Component.literal("[Commander] holdFire=" + value
                + " maid=" + maid.getUUID()), false);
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
