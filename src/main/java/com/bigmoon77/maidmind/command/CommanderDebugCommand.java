package com.bigmoon77.maidmind.command;

import com.bigmoon77.maidmind.commander.ArenaController;
import com.bigmoon77.maidmind.commander.ArenaTerrainBuilder;
import com.bigmoon77.maidmind.commander.CommanderCommand;
import com.bigmoon77.maidmind.commander.CommanderController;
import com.bigmoon77.maidmind.commander.CommanderFeatures;
import com.bigmoon77.maidmind.commander.CommanderScope;
import com.bigmoon77.maidmind.commander.NeuralCommander;
import com.bigmoon77.maidmind.commander.NeuralCommander2;
import com.bigmoon77.maidmind.commander.RuleCommander;
import com.bigmoon77.maidmind.commander.TransformerCommander;
import com.github.tartaricacid.touhoulittlemaid.entity.passive.EntityMaid;
import com.mojang.brigadier.arguments.DoubleArgumentType;
import com.mojang.brigadier.arguments.IntegerArgumentType;
import com.mojang.brigadier.arguments.LongArgumentType;
import com.mojang.brigadier.arguments.StringArgumentType;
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

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import net.minecraft.core.BlockPos;
import net.minecraft.world.level.block.Blocks;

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
                                .then(Commands.literal("move")
                                        .executes(ctx -> moveArena(ctx.getSource(), "flat"))
                                        .then(Commands.literal("row")
                                                .executes(ctx -> moveArenaRow(ctx.getSource())))
                                        .then(Commands.argument("terrain",
                                                        StringArgumentType.word())
                                                .executes(ctx -> moveArena(ctx.getSource(),
                                                        StringArgumentType.getString(ctx, "terrain")))))
                                .then(Commands.literal("row")
                                        .executes(ctx -> arenaRow(ctx.getSource(), null,
                                                ARENA_ROW_ENEMIES, "row"))
                                        .then(Commands.argument("weaponItemId", ResourceLocationArgument.id())
                                                .executes(ctx -> arenaRow(ctx.getSource(),
                                                        ResourceLocationArgument.getId(ctx, "weaponItemId").toString(),
                                                        ARENA_ROW_ENEMIES, "row"))))
                                .then(Commands.literal("row5")
                                        .executes(ctx -> arenaRow(ctx.getSource(), null,
                                                ARENA_ROW_ENEMIES_LEGACY_FIVE, "row5"))
                                        .then(Commands.argument("weaponItemId", ResourceLocationArgument.id())
                                                .executes(ctx -> arenaRow(ctx.getSource(),
                                                        ResourceLocationArgument.getId(ctx, "weaponItemId").toString(),
                                                        ARENA_ROW_ENEMIES_LEGACY_FIVE, "row5"))))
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
                                .then(Commands.literal("nn2")
                                        .executes(ctx -> autoNn2(ctx.getSource(),
                                                NeuralCommander2.DEFAULT_DECISION_INTERVAL_TICKS,
                                                NeuralCommander2.DEFAULT_WEIGHTS_FILE))
                                        .then(Commands.argument("decisionTicks",
                                                        IntegerArgumentType.integer(1, 200))
                                                .executes(ctx -> autoNn2(ctx.getSource(),
                                                        IntegerArgumentType.getInteger(ctx, "decisionTicks"),
                                                        NeuralCommander2.DEFAULT_WEIGHTS_FILE))
                                                .then(Commands.argument("weightsFile",
                                                                StringArgumentType.word())
                                                        .executes(ctx -> autoNn2(ctx.getSource(),
                                                                IntegerArgumentType.getInteger(ctx, "decisionTicks"),
                                                                StringArgumentType.getString(ctx, "weightsFile")))
                                                        .then(Commands.argument("explorationEpsilon",
                                                                        DoubleArgumentType.doubleArg(0.0, 1.0))
                                                                .executes(ctx -> autoNn2(ctx.getSource(),
                                                                        IntegerArgumentType.getInteger(ctx, "decisionTicks"),
                                                                        StringArgumentType.getString(ctx, "weightsFile"),
                                                                        DoubleArgumentType.getDouble(ctx, "explorationEpsilon")))
                                                                .then(Commands.argument("explorationTemperature",
                                                                                DoubleArgumentType.doubleArg(0.0, 10.0))
                                                                        .executes(ctx -> autoNn2(ctx.getSource(),
                                                                                IntegerArgumentType.getInteger(ctx, "decisionTicks"),
                                                                                StringArgumentType.getString(ctx, "weightsFile"),
                                                                                DoubleArgumentType.getDouble(ctx, "explorationEpsilon"),
                                                                                DoubleArgumentType.getDouble(ctx, "explorationTemperature")))
                                                                        .then(Commands.argument("explorationSeed",
                                                                                        LongArgumentType.longArg(0L))
                                                                                .executes(ctx -> autoNn2(ctx.getSource(),
                                                                                        IntegerArgumentType.getInteger(ctx, "decisionTicks"),
                                                                                        StringArgumentType.getString(ctx, "weightsFile"),
                                                                                        DoubleArgumentType.getDouble(ctx, "explorationEpsilon"),
                                                                                        DoubleArgumentType.getDouble(ctx, "explorationTemperature"),
                                                                                        LongArgumentType.getLong(ctx, "explorationSeed")))))))))
                                .then(Commands.literal("tf")
                                        .executes(ctx -> autoTf(ctx.getSource(),
                                                TransformerCommander.DEFAULT_DECISION_INTERVAL_TICKS,
                                                TransformerCommander.DEFAULT_WEIGHTS_FILE))
                                        .then(Commands.argument("decisionTicks",
                                                        IntegerArgumentType.integer(1, 200))
                                                .executes(ctx -> autoTf(ctx.getSource(),
                                                        IntegerArgumentType.getInteger(ctx, "decisionTicks"),
                                                        TransformerCommander.DEFAULT_WEIGHTS_FILE))
                                                .then(Commands.argument("weightsFile",
                                                                StringArgumentType.word())
                                                        .executes(ctx -> autoTf(ctx.getSource(),
                                                                IntegerArgumentType.getInteger(ctx, "decisionTicks"),
                                                                StringArgumentType.getString(ctx, "weightsFile")))
                                                        .then(Commands.argument("explorationEpsilon",
                                                                        DoubleArgumentType.doubleArg(0.0, 1.0))
                                                                .executes(ctx -> autoTf(ctx.getSource(),
                                                                        IntegerArgumentType.getInteger(ctx, "decisionTicks"),
                                                                        StringArgumentType.getString(ctx, "weightsFile"),
                                                                        DoubleArgumentType.getDouble(ctx, "explorationEpsilon")))))))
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

    /**
     * Original five tm08-tm32 arena row enemies, kept available as
     * {@code arena row5} for quick runs.
     */
    private static final List<String> ARENA_ROW_ENEMIES_LEGACY_FIVE = List.of(
            "resurrecttf:tm11",
            "resurrecttf:tm18",
            "resurrecttf:tm26a",
            "resurrecttf:tm26b",
            "resurrecttf:tm26c");

    /**
     * Every non-boss ResurrectTF hostile mob entity type in the jar. Bosses
     * (the seven ServerBossEvent types in GenericGunMobEntity, including
     * savinya1, t_s_fzui and both tyrannus forms) are excluded, as are
     * projectiles, placed bomb/shield entities, swordbit parts, vehicles and
     * allied/tameable/trader creature entities. Each entry gets one arena.
     */
    private static final List<String> ARENA_ROW_ENEMIES = List.of(
            "resurrecttf:tm04",
            "resurrecttf:tm05",
            "resurrecttf:tm07",
            "resurrecttf:tm11",
            "resurrecttf:tm18",
            "resurrecttf:tm26a",
            "resurrecttf:tm26b",
            "resurrecttf:tm26c",
            "resurrecttf:tm45a",
            "resurrecttf:assalt_wolf",
            "resurrecttf:cheingirl",
            "resurrecttf:heli",
            "resurrecttf:heli2",
            "resurrecttf:launcher_spider",
            "resurrecttf:meca_cannon",
            "resurrecttf:meca_fencer",
            "resurrecttf:meca_sword",
            "resurrecttf:roflauncher",
            "resurrecttf:t_s_f1",
            "resurrecttf:t_s_f2",
            "resurrecttf:t_s_f3",
            "resurrecttf:t_s_f_sky1",
            "resurrecttf:t_s_f_sky2",
            "resurrecttf:t_s_f_sky3",
            "resurrecttf:t_s_ffloat",
            "resurrecttf:t_s_fkinzhal",
            "resurrecttf:t_s_ftake2",
            "resurrecttf:t_s_ftake3",
            "resurrecttf:t_s_ftank",
            "resurrecttf:t_s_fwada",
            "resurrecttf:takao",
            "resurrecttf:tank1",
            "resurrecttf:tank2");
    /** Gap in blocks between adjacent arena outer walls in a row. */
    private static final int ARENA_ROW_GAP = 9;
    /**
     * Block flags for bulk arena construction: sync to clients, skip neighbor
     * and shape updates. The shell is a closed static structure, so avoiding
     * neighbor updates keeps large builds bounded on the server thread.
     */
    private static final int ARENA_BUILD_FLAGS = 2 | 16;

    private static int arena(CommandSourceStack source, String enemy, int enemyCount, String weapon) {
        ServerLevel level = source.getLevel();
        BlockPos center = BlockPos.containing(source.getPosition());
        int half = ArenaController.HALF;
        ResourceLocation enemyId = ResourceLocation.tryParse(
                enemy.contains(":") ? enemy : "minecraft:" + enemy);
        if (enemyId == null || ForgeRegistries.ENTITY_TYPES.getValue(enemyId) == null) {
            source.sendFailure(Component.literal("unknown enemy type: " + enemy));
            return 0;
        }
        WeaponSelection selection = parseWeaponSelection(weapon);
        if (selection == null) {
            source.sendFailure(Component.literal("unknown weapon item or loadout: " + weapon));
            return 0;
        }
        ArenaController.ArenaLoadout loadout = ArenaController.resolveLoadout(selection.loadoutName());
        final ResourceLocation resolvedWeaponId = ArenaController.resolvePrimaryWeaponId(
                selection.weaponId(), loadout);
        final ResourceLocation resolvedSecondaryId = ArenaController.resolveSecondaryWeaponId(
                resolvedWeaponId, loadout);
        long buildMs = buildArena(level, center, half);
        level.setDayTime(13000);
        ArenaController.Arena arena = ArenaController.INSTANCE.start(
                level, center, enemyId, enemyCount, 3,
                selection.weaponId(), selection.loadoutName());
        int spawned = arena.spawnedEnemies();
        if (spawned < enemyCount) {
            source.sendFailure(Component.literal("[Commander] arena enemy spawn failed: "
                    + enemyId + " spawned=" + spawned + "/" + enemyCount));
        }
        final ResourceLocation armWeaponId = resolvedWeaponId;
        final ResourceLocation secondaryWeaponId = resolvedSecondaryId;
        source.sendSuccess(() -> Component.literal(
                "[Commander] arena ready center=" + center + " size=" + (half * 2 + 1)
                        + " height=" + ArenaController.WALL_HEIGHT + " buildMs=" + buildMs
                        + " maids=3 enemy=" + enemyId + "x" + spawned
                        + " loadout=" + loadout.id()
                        + " weapon=" + armWeaponId
                        + " secondary=" + (secondaryWeaponId == null ? "none" : secondaryWeaponId)
                        + " episode loop on (arena stop to end). Use: maidmind commander auto on"), false);
        return spawned > 0 ? 1 : 0;
    }

    /**
     * Build a row of arenas along +X, one per supplied TF enemy type. Each
     * arena owns its own scoped commander and episode loop; the existing arena
     * save/restore persists every entry in the row, and chunk force-load
     * references are shared/ref-counted across the whole row.
     */
    private static int arenaRow(CommandSourceStack source, String weapon,
                                List<String> enemyTypes, String rowName) {
        ServerLevel level = source.getLevel();
        BlockPos base = BlockPos.containing(source.getPosition());
        WeaponSelection selection = parseWeaponSelection(weapon);
        if (selection == null) {
            source.sendFailure(Component.literal("unknown weapon item or loadout: " + weapon));
            return 0;
        }
        ArenaController.ArenaLoadout loadout = ArenaController.resolveLoadout(selection.loadoutName());
        final ResourceLocation resolvedWeaponId = ArenaController.resolvePrimaryWeaponId(
                selection.weaponId(), loadout);
        final ResourceLocation resolvedSecondaryId = ArenaController.resolveSecondaryWeaponId(
                resolvedWeaponId, loadout);
        int half = ArenaController.HALF;
        int arenaSize = half * 2 + 1;
        int stride = arenaSize + ARENA_ROW_GAP;
        List<String> centers = new ArrayList<>();
        List<String> failures = new ArrayList<>();
        long totalBuildMs = 0;
        int created = 0;
        for (int i = 0; i < enemyTypes.size(); i++) {
            ResourceLocation enemyId = ResourceLocation.tryParse(enemyTypes.get(i));
            if (enemyId == null || ForgeRegistries.ENTITY_TYPES.getValue(enemyId) == null) {
                failures.add(enemyId + " missing entity type");
                continue;
            }
            BlockPos center = base.offset(i * stride, 0, 0);
            totalBuildMs += buildArena(level, center, half);
            ArenaController.Arena arena = ArenaController.INSTANCE.start(
                    level, center, enemyId, 2, 3,
                    selection.weaponId(), selection.loadoutName());
            int spawned = arena.spawnedEnemies();
            if (spawned < 2) {
                failures.add(enemyId + " spawned=" + spawned + "/2");
            }
            centers.add(enemyId + "@" + center);
            created++;
        }
        if (created > 0) level.setDayTime(13000);
        final ResourceLocation armWeaponId = resolvedWeaponId;
        final ResourceLocation secondaryWeaponId = resolvedSecondaryId;
        final long buildMs = totalBuildMs;
        final int arenaCount = created;
        final String failureText = failures.isEmpty() ? "" : " failures=" + failures;
        if (created == 0) {
            source.sendFailure(Component.literal("[Commander] arena " + rowName
                    + " created 0 arenas" + failureText));
            return 0;
        }
        source.sendSuccess(() -> Component.literal(
                "[Commander] arena " + rowName + " ready count=" + arenaCount + " centers=" + centers
                        + " size=" + arenaSize + " height=" + ArenaController.WALL_HEIGHT
                        + " stride=" + stride + " buildMs=" + buildMs
                        + " maids=3 enemyCount=2 per arena"
                        + " loadout=" + loadout.id()
                        + " weapon=" + armWeaponId
                        + " secondary=" + (secondaryWeaponId == null ? "none" : secondaryWeaponId)
                        + failureText
                        + " episode loops on (arena stop to end). Use: maidmind commander auto on"), false);
        return 1;
    }

    /** Parsed arena weapon argument: loadout token, explicit item, or null = config default. */
    private record WeaponSelection(ResourceLocation weaponId, String loadoutName) {}

    private static WeaponSelection parseWeaponSelection(String weapon) {
        if (weapon == null) return new WeaponSelection(null, null);
        String normalized = weapon.trim();
        String path = normalized.contains(":")
                ? normalized.substring(normalized.indexOf(':') + 1) : normalized;
        String lower = path.toLowerCase(java.util.Locale.ROOT);
        if ("tier1".equals(lower) || "default".equals(lower)) {
            return new WeaponSelection(null, lower);
        }
        ResourceLocation id = parseWeaponId(weapon);
        if (id == null) return null;
        return new WeaponSelection(id, null);
    }

    private static ResourceLocation parseWeaponId(String weapon) {
        if (weapon == null) return null;
        ResourceLocation id = ResourceLocation.tryParse(
                weapon.contains(":") ? weapon : "minecraft:" + weapon);
        if (id == null || ForgeRegistries.ITEMS.getValue(id) == null) return null;
        return id;
    }

    /**
     * Direct block-set construction of an enclosed 81x81 arena: stone floor,
     * 60-block glass walls, glass ceiling and scaled symmetric cover.
     *
     * @return elapsed construction time in milliseconds
     */
    private static long buildArena(ServerLevel level, BlockPos center, int half) {
        long startNanos = System.nanoTime();
        int floorY = center.getY() - 1;
        int wallHeight = ArenaController.WALL_HEIGHT;
        var stone = Blocks.STONE.defaultBlockState();
        var glass = Blocks.GLASS.defaultBlockState();
        var air = Blocks.AIR.defaultBlockState();
        var bricks = Blocks.STONE_BRICKS.defaultBlockState();
        for (int x = -half; x <= half; x++) {
            for (int z = -half; z <= half; z++) {
                level.setBlock(new BlockPos(center.getX() + x, floorY, center.getZ() + z),
                        stone, ARENA_BUILD_FLAGS);
                boolean perimeter = Math.abs(x) == half || Math.abs(z) == half;
                if (perimeter) {
                    for (int y = 1; y < wallHeight; y++) {
                        level.setBlock(new BlockPos(center.getX() + x, floorY + y,
                                center.getZ() + z), glass, ARENA_BUILD_FLAGS);
                    }
                } else {
                    for (int y = 1; y < wallHeight; y++) {
                        BlockPos pos = new BlockPos(center.getX() + x, floorY + y,
                                center.getZ() + z);
                        if (!level.getBlockState(pos).isAir()) {
                            level.setBlock(pos, air, ARENA_BUILD_FLAGS);
                        }
                    }
                }
                level.setBlock(new BlockPos(center.getX() + x, floorY + wallHeight,
                        center.getZ() + z), glass, ARENA_BUILD_FLAGS);
            }
        }
        // Cover scales with arena size: staggered stone-brick walls with gaps,
        // symmetric so neither side gets a structural advantage.
        int scale = Math.max(1, half / 20);
        int[][] coverWalls = {
            // x, zStart, zEnd
            {-8, -10, -3}, {-8, 3, 10},
            {8, -10, -3}, {8, 3, 10},
            {0, -14, -8}, {0, 8, 14},
            {-14, -2, 2}, {14, -2, 2},
        };
        for (int[] wall : coverWalls) {
            int wallX = wall[0] * scale;
            int zStart = wall[1] * scale;
            int zEnd = wall[2] * scale;
            for (int z = zStart; z <= zEnd; z++) {
                for (int y = 1; y <= 3; y++) {
                    level.setBlock(new BlockPos(center.getX() + wallX, floorY + y,
                            center.getZ() + z), bricks, ARENA_BUILD_FLAGS);
                }
            }
        }
        // Free-standing pillars as partial cover.
        int[][] pillars = {{-4, -6}, {-4, 6}, {4, -6}, {4, 6}, {0, 0}};
        for (int[] pillar : pillars) {
            for (int y = 1; y <= 3; y++) {
                level.setBlock(new BlockPos(center.getX() + pillar[0] * scale, floorY + y,
                        center.getZ() + pillar[1] * scale), bricks, ARENA_BUILD_FLAGS);
            }
        }
        long elapsedMs = (System.nanoTime() - startNanos) / 1_000_000L;
        com.bigmoon77.maidmind.MaidMind.LOGGER.info(
                "[Arena] built size={} height={} center={} in {} ms",
                half * 2 + 1, wallHeight, center, elapsedMs);
        return elapsedMs;
    }

    /** Movement-only arena on one terrain: no enemies, sequential random MOVE tasks. */
    private static int moveArena(CommandSourceStack source, String terrain) {
        if (!ArenaTerrainBuilder.isTerrain(terrain)) {
            source.sendFailure(Component.literal("[Commander] unknown movement terrain: " + terrain
                    + " (use flat, cover, steps, natural, nether, end)"));
            return 0;
        }
        ServerLevel level = source.getLevel();
        BlockPos center = BlockPos.containing(source.getPosition());
        int half = ArenaController.HALF;
        long buildMs = ArenaTerrainBuilder.buildMovementArena(level, center, half, terrain);
        level.setDayTime(1000);
        ArenaController.Arena arena = ArenaController.INSTANCE.startMovement(
                level, center, terrain, 3);
        source.sendSuccess(() -> Component.literal(
                "[Commander] move arena ready id=" + arena.id() + " terrain=" + terrain
                        + " center=" + center + " size=" + (half * 2 + 1)
                        + " height=" + ArenaController.WALL_HEIGHT + " buildMs=" + buildMs
                        + " maids=3 enemies=0 legsPerMaid=3"
                        + " episode loop on (arena stop to end)"), false);
        return 1;
    }

    /** Six movement-only arenas side by side along +X, one per terrain type. */
    private static int moveArenaRow(CommandSourceStack source) {
        ServerLevel level = source.getLevel();
        BlockPos base = BlockPos.containing(source.getPosition());
        int half = ArenaController.HALF;
        int arenaSize = half * 2 + 1;
        int stride = arenaSize + ARENA_ROW_GAP;
        List<String> centers = new ArrayList<>();
        long totalBuildMs = 0;
        int created = 0;
        for (int i = 0; i < ArenaTerrainBuilder.TERRAINS.length; i++) {
            String terrain = ArenaTerrainBuilder.TERRAINS[i];
            BlockPos center = base.offset(i * stride, 0, 0);
            totalBuildMs += ArenaTerrainBuilder.buildMovementArena(level, center, half, terrain);
            ArenaController.INSTANCE.startMovement(level, center, terrain, 3);
            centers.add(terrain + "@" + center);
            created++;
        }
        level.setDayTime(1000);
        final int arenaCount = created;
        final long buildMs = totalBuildMs;
        final String centerText = String.join(", ", centers);
        source.sendSuccess(() -> Component.literal(
                "[Commander] move arena row ready count=" + arenaCount
                        + " terrains=" + String.join(",", ArenaTerrainBuilder.TERRAINS)
                        + " centers=[" + centerText + "]"
                        + " size=" + arenaSize + " height=" + ArenaController.WALL_HEIGHT
                        + " stride=" + stride + " buildMs=" + buildMs
                        + " maids=3 enemies=0 legsPerMaid=3 per arena"
                        + " episode loops on (arena stop to end)"), false);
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

    private static int autoNn2(CommandSourceStack source, int decisionTicks, String weightsFile) {
        return autoNn2(source, decisionTicks, weightsFile, 0.0, 0.0);
    }

    private static int autoNn2(CommandSourceStack source, int decisionTicks, String weightsFile,
                               double explorationEpsilon) {
        return autoNn2(source, decisionTicks, weightsFile, explorationEpsilon, 0.0);
    }

    private static int autoNn2(CommandSourceStack source, int decisionTicks, String weightsFile,
                               double explorationEpsilon, double explorationTemperature) {
        return autoNn2(source, decisionTicks, weightsFile, explorationEpsilon,
                explorationTemperature, -1L);
    }

    private static int autoNn2(CommandSourceStack source, int decisionTicks, String weightsFile,
                               double explorationEpsilon, double explorationTemperature,
                               long explorationSeed) {
        RuleCommander.INSTANCE.setEnabled(false);
        NeuralCommander.INSTANCE.setEnabled(false);
        boolean ok;
        long decisions;
        TransformerCommander.INSTANCE.setEnabled(false);
        if (ArenaController.INSTANCE.isActive()) {
            ok = ArenaController.INSTANCE.setNeural2Enabled(
                    true, decisionTicks, weightsFile, explorationEpsilon,
                    explorationTemperature, explorationSeed);
            decisions = -1;
        } else {
            NeuralCommander2.INSTANCE.setEnabled(false);
            NeuralCommander2.INSTANCE.configure(decisionTicks, weightsFile,
                    explorationEpsilon, explorationTemperature, explorationSeed);
            ok = NeuralCommander2.INSTANCE.setEnabled(true);
            decisions = NeuralCommander2.INSTANCE.decisionIndex();
        }
        final boolean success = ok;
        final long decisionCount = decisions;
        if (success) {
            source.sendSuccess(() -> Component.literal(
                    "[NeuralCommander2] enabled=true decisions=" + decisionCount
                            + " interval=" + decisionTicks + " weights=" + weightsFile
                            + " explorationEpsilon=" + explorationEpsilon
                            + " explorationTemperature=" + explorationTemperature
                            + " explorationSeed=" + explorationSeed), false);
            return 1;
        }
        source.sendFailure(Component.literal(
                "[NeuralCommander2] weights load failed: " + weightsFile));
        return 0;
    }

    private static int autoTf(CommandSourceStack source, int decisionTicks, String weightsFile) {
        return autoTf(source, decisionTicks, weightsFile, 0.0);
    }

    private static int autoTf(CommandSourceStack source, int decisionTicks, String weightsFile,
                              double explorationEpsilon) {
        RuleCommander.INSTANCE.setEnabled(false);
        NeuralCommander.INSTANCE.setEnabled(false);
        NeuralCommander2.INSTANCE.setEnabled(false);
        boolean ok;
        long decisions;
        if (ArenaController.INSTANCE.isActive()) {
            ok = ArenaController.INSTANCE.setTransformerEnabled(
                    true, decisionTicks, weightsFile, explorationEpsilon);
            decisions = -1;
        } else {
            TransformerCommander.INSTANCE.setEnabled(false);
            TransformerCommander.INSTANCE.configure(decisionTicks, weightsFile, explorationEpsilon);
            ok = TransformerCommander.INSTANCE.setEnabled(true);
            decisions = TransformerCommander.INSTANCE.decisionIndex();
        }
        final boolean success = ok;
        final long decisionCount = decisions;
        if (success) {
            boolean sidecar = com.bigmoon77.maidmind.commander.TransformerSidecarClient.sidecarEnabled();
            source.sendSuccess(() -> Component.literal(
                    "[TransformerCommander] enabled=true decisions=" + decisionCount
                            + " interval=" + decisionTicks + " weights=" + weightsFile
                            + " sidecar=" + sidecar
                            + " explorationEpsilon=" + explorationEpsilon), false);
            return 1;
        }
        source.sendFailure(Component.literal(
                "[TransformerCommander] weights load failed: " + weightsFile));
        return 0;
    }

    private static int auto(CommandSourceStack source, boolean enabled) {
        if (enabled) {
            NeuralCommander.INSTANCE.setEnabled(false);
            NeuralCommander2.INSTANCE.setEnabled(false);
            TransformerCommander.INSTANCE.setEnabled(false);
        }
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
        CommanderScope manualScope = ArenaController.INSTANCE.activeScopeFor(maid);
        if (manualScope != null) {
            destination = CommanderFeatures.snapDestination(source.getLevel(), manualScope,
                    maid, "manual", destination);
        }
        final Vec3 resolvedDestination = destination;
        CommanderController.Status status = CommanderController.INSTANCE.issue(maid,
                CommanderCommand.moveFixed(maid.getUUID(), destination, now, duration));
        source.sendSuccess(() -> Component.literal("[Commander] MOVE maid=" + maid.getUUID()
                + " dest=" + resolvedDestination + " status=" + status), false);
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
