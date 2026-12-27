package com.bigmoon77.maidmind.commander;

import com.bigmoon77.maidmind.MaidMind;
import net.minecraft.core.BlockPos;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;

import java.util.LinkedHashSet;
import java.util.Set;

/**
 * Direct block-set construction of the 81x81 movement-only arenas. All six
 * terrains share the same glass shell (60-block-high perimeter walls plus a
 * glass ceiling), force-loaded by {@link ArenaController}. Neighbor updates
 * are skipped for the static shell so large builds stay bounded on the server
 * thread; each terrain keeps a flat spawn pad around the arena center.
 */
public final class ArenaTerrainBuilder {
    /** Ordered terrain list used by the move row command. */
    public static final String[] TERRAINS = {
            "flat", "cover", "steps", "natural", "nether", "end"
    };
    private static final Set<String> TERRAIN_SET = new LinkedHashSet<>(java.util.List.of(TERRAINS));
    private static final int BUILD_FLAGS = 2 | 16;

    private ArenaTerrainBuilder() {}

    public static boolean isTerrain(String terrain) {
        return terrain != null && TERRAIN_SET.contains(terrain);
    }

    public static long buildMovementArena(ServerLevel level, BlockPos center, int half,
                                          String terrain) {
        long startNanos = System.nanoTime();
        int floorY = center.getY() - 1;
        int wallHeight = ArenaController.WALL_HEIGHT;
        var glass = Blocks.GLASS.defaultBlockState();
        var air = Blocks.AIR.defaultBlockState();
        BlockState baseFloor = switch (terrain) {
            case "natural" -> Blocks.GRASS_BLOCK.defaultBlockState();
            case "nether" -> Blocks.NETHERRACK.defaultBlockState();
            case "end" -> Blocks.END_STONE.defaultBlockState();
            default -> Blocks.STONE.defaultBlockState();
        };
        for (int x = -half; x <= half; x++) {
            for (int z = -half; z <= half; z++) {
                level.setBlock(new BlockPos(center.getX() + x, floorY, center.getZ() + z),
                        baseFloor, BUILD_FLAGS);
                boolean perimeter = Math.abs(x) == half || Math.abs(z) == half;
                if (perimeter) {
                    for (int y = 1; y < wallHeight; y++) {
                        level.setBlock(new BlockPos(center.getX() + x, floorY + y,
                                center.getZ() + z), glass, BUILD_FLAGS);
                    }
                } else {
                    for (int y = 1; y < wallHeight; y++) {
                        BlockPos pos = new BlockPos(center.getX() + x, floorY + y,
                                center.getZ() + z);
                        if (!level.getBlockState(pos).isAir()) {
                            level.setBlock(pos, air, BUILD_FLAGS);
                        }
                    }
                }
                level.setBlock(new BlockPos(center.getX() + x, floorY + wallHeight,
                        center.getZ() + z), glass, BUILD_FLAGS);
            }
        }
        switch (terrain) {
            case "flat" -> { /* plain floor, no cover */ }
            case "cover" -> buildCover(level, center, half, floorY);
            case "steps" -> buildSteps(level, center, floorY);
            case "natural" -> buildNatural(level, center, half, floorY);
            case "nether" -> buildNether(level, center, half, floorY);
            case "end" -> buildEnd(level, center, half, floorY);
            default -> throw new IllegalArgumentException("unknown terrain " + terrain);
        }
        long elapsedMs = (System.nanoTime() - startNanos) / 1_000_000L;
        MaidMind.LOGGER.info("[MoveArena] built terrain={} size={} height={} center={} in {} ms",
                terrain, half * 2 + 1, wallHeight, center, elapsedMs);
        return elapsedMs;
    }

    private static void set(ServerLevel level, BlockPos center, int floorY,
                            int dx, int dy, int dz, BlockState state) {
        level.setBlock(new BlockPos(center.getX() + dx, floorY + dy, center.getZ() + dz),
                state, BUILD_FLAGS);
    }

    private static void buildCover(ServerLevel level, BlockPos center, int half, int floorY) {
        var bricks = Blocks.STONE_BRICKS.defaultBlockState();
        int scale = Math.max(1, half / 20);
        int[][] coverWalls = {
                {-8, -10, -3}, {-8, 3, 10},
                {8, -10, -3}, {8, 3, 10},
                {0, -14, -8}, {0, 8, 14},
                {-14, -2, 2}, {14, -2, 2},
        };
        for (int[] wall : coverWalls) {
            int wallX = wall[0] * scale;
            for (int z = wall[1] * scale; z <= wall[2] * scale; z++) {
                for (int y = 1; y <= 3; y++) set(level, center, floorY, wallX, y, z, bricks);
            }
        }
        int[][] pillars = {{-4, -6}, {-4, 6}, {4, -6}, {4, 6}, {0, 0}};
        for (int[] pillar : pillars) {
            for (int y = 1; y <= 3; y++) {
                set(level, center, floorY, pillar[0] * scale, y, pillar[1] * scale, bricks);
            }
        }
    }

    private static void buildSteps(ServerLevel level, BlockPos center, int floorY) {
        var stone = Blocks.STONE.defaultBlockState();
        var bricks = Blocks.STONE_BRICKS.defaultBlockState();
        int[][] mounds = {{16, 16}, {-16, 16}, {16, -16}, {-16, -16}};
        for (int x = -36; x <= 36; x++) {
            for (int z = -36; z <= 36; z++) {
                if (Math.abs(x) <= 6 && Math.abs(z) <= 6) continue;
                int height = 0;
                for (int[] mound : mounds) {
                    double dx = x - mound[0];
                    double dz = z - mound[1];
                    double dist = Math.sqrt(dx * dx + dz * dz);
                    if (dist < 13.0) {
                        int h = Math.min(3, 1 + (int) ((13.0 - dist) / 3.0));
                        height = Math.max(height, h);
                    }
                }
                for (int y = 1; y <= height; y++) {
                    set(level, center, floorY, x, y, z, y == height ? bricks : stone);
                }
            }
        }
    }

    private static int naturalHillHeight(int x, int z) {
        // Keep the pond and spawn pad flat.
        if (x * x + z * z <= 64) return 0;
        int pondDx = x + 24;
        int pondDz = z + 2;
        if (pondDx * pondDx + pondDz * pondDz <= 49) return 0;
        int[][] hills = {{18, 18}, {-18, 10}, {10, -22}, {-14, -18}};
        int height = 0;
        for (int[] hill : hills) {
            double dx = x - hill[0];
            double dz = z - hill[1];
            double dist = Math.sqrt(dx * dx + dz * dz);
            if (dist < 12.0) {
                int h = Math.min(3, (int) ((12.0 - dist) / 3.0));
                height = Math.max(height, h);
            }
        }
        return height;
    }

    private static void buildNatural(ServerLevel level, BlockPos center, int half, int floorY) {
        var grass = Blocks.GRASS_BLOCK.defaultBlockState();
        var dirt = Blocks.DIRT.defaultBlockState();
        var water = Blocks.WATER.defaultBlockState();
        var sand = Blocks.SAND.defaultBlockState();
        var log = Blocks.OAK_LOG.defaultBlockState();
        var leaves = Blocks.OAK_LEAVES.defaultBlockState();
        int limit = half - 2;
        int[][] heights = new int[limit * 2 + 1][limit * 2 + 1];
        for (int x = -limit; x <= limit; x++) {
            for (int z = -limit; z <= limit; z++) {
                int height = naturalHillHeight(x, z);
                heights[x + limit][z + limit] = height;
                for (int y = 1; y <= height; y++) {
                    set(level, center, floorY, x, y, z, y == height ? grass : dirt);
                }
            }
        }
        // Small one-block-deep water pond with a sand rim, contained by the floor.
        int pondX = -24;
        int pondZ = -2;
        for (int x = -limit; x <= limit; x++) {
            for (int z = -limit; z <= limit; z++) {
                int dx = x - pondX;
                int dz = z - pondZ;
                int distSq = dx * dx + dz * dz;
                if (distSq <= 25) {
                    set(level, center, floorY, x, 0, z, water);
                    heights[x + limit][z + limit] = 0;
                } else if (distSq <= 36) {
                    set(level, center, floorY, x, 0, z, sand);
                    heights[x + limit][z + limit] = 0;
                }
            }
        }
        // Trees on deterministic positions outside the pond/spawn pad.
        int[][] trees = {
                {-28, -24, 5}, {-28, 14, 4}, {26, -24, 5},
                {28, 16, 4}, {-8, 30, 5}, {8, -30, 4}
        };
        for (int[] tree : trees) {
            int tx = tree[0];
            int tz = tree[1];
            int trunk = tree[2];
            if (Math.abs(tx) > limit || Math.abs(tz) > limit) continue;
            int baseY = Math.max(0, heights[tx + limit][tz + limit]);
            for (int y = 1; y <= trunk; y++) {
                set(level, center, floorY, tx, baseY + y, tz, log);
            }
            int topY = baseY + trunk;
            for (int dy = -1; dy <= 1; dy++) {
                int radius = dy == 1 ? 1 : 2;
                for (int dx = -radius; dx <= radius; dx++) {
                    for (int dz = -radius; dz <= radius; dz++) {
                        if (dx * dx + dz * dz > radius * radius + 1) continue;
                        set(level, center, floorY, tx + dx, topY + dy, tz + dz, leaves);
                    }
                }
            }
        }
    }

    private static void buildNether(ServerLevel level, BlockPos center, int half, int floorY) {
        var soulSand = Blocks.SOUL_SAND.defaultBlockState();
        var basalt = Blocks.BASALT.defaultBlockState();
        var blackstone = Blocks.BLACKSTONE.defaultBlockState();
        var lava = Blocks.LAVA.defaultBlockState();
        var glowstone = Blocks.GLOWSTONE.defaultBlockState();
        int limit = half - 2;
        // Soul sand patches.
        int[][] soulPatches = {{-18, 18}, {18, -18}};
        for (int[] patch : soulPatches) {
            for (int x = -limit; x <= limit; x++) {
                for (int z = -limit; z <= limit; z++) {
                    int dx = x - patch[0];
                    int dz = z - patch[1];
                    if (dx * dx + dz * dz <= 16) {
                        set(level, center, floorY, x, 0, z, soulSand);
                    }
                }
            }
        }
        // Short basalt pillars/walls.
        int[][] pillars = {{-10, -18, 2}, {10, 18, 2}, {26, -4, 1}, {-26, 4, 1}};
        for (int[] pillar : pillars) {
            for (int y = 1; y <= pillar[2]; y++) {
                set(level, center, floorY, pillar[0], y, pillar[1], basalt);
            }
        }
        // Contained lava pools with a blackstone rim at the same level.
        int[][] pools = {{18, 18, 5}, {-18, -18, 4}};
        for (int[] pool : pools) {
            for (int x = -limit; x <= limit; x++) {
                for (int z = -limit; z <= limit; z++) {
                    int dx = x - pool[0];
                    int dz = z - pool[1];
                    int distSq = dx * dx + dz * dz;
                    if (distSq <= pool[2] * pool[2]) {
                        set(level, center, floorY, x, 0, z, lava);
                    } else if (distSq <= (pool[2] + 1) * (pool[2] + 1)) {
                        set(level, center, floorY, x, 0, z, blackstone);
                    }
                }
            }
        }
        // Glowstone clusters overhead for light, well above walking height.
        int[][] glowClusters = {{-14, 8}, {14, -8}, {0, 24}, {0, -24}};
        for (int[] cluster : glowClusters) {
            for (int dx = -1; dx <= 1; dx++) {
                for (int dz = -1; dz <= 1; dz++) {
                    if (Math.abs(dx) + Math.abs(dz) > 1) continue;
                    set(level, center, floorY, cluster[0] + dx, 7, cluster[1] + dz, glowstone);
                }
            }
            set(level, center, floorY, cluster[0], 8, cluster[1], glowstone);
        }
        // A few embedded floor glowstone accents (still walkable floor).
        int[][] floorGlow = {{-6, -6}, {6, 6}, {-30, 28}, {30, -28}};
        for (int[] point : floorGlow) {
            if (Math.abs(point[0]) <= limit && Math.abs(point[1]) <= limit) {
                set(level, center, floorY, point[0], 0, point[1], glowstone);
            }
        }
    }

    private static void buildEnd(ServerLevel level, BlockPos center, int half, int floorY) {
        var obsidian = Blocks.OBSIDIAN.defaultBlockState();
        var purpur = Blocks.PURPUR_BLOCK.defaultBlockState();
        int limit = half - 2;
        // Short obsidian pillars.
        int[][] obsidianPillars = {{-18, -18}, {18, -18}, {-18, 18}, {18, 18}};
        for (int[] pillar : obsidianPillars) {
            for (int x = -limit; x <= limit; x++) {
                for (int z = -limit; z <= limit; z++) {
                    int dx = x - pillar[0];
                    int dz = z - pillar[1];
                    if (dx * dx + dz * dz <= 4) {
                        for (int y = 1; y <= 3; y++) {
                            set(level, center, floorY, x, y, z, obsidian);
                        }
                    }
                }
            }
        }
        // Chorus-like purpur pillars.
        int[][] chorusPillars = {
                {-8, 24, 4}, {8, -24, 4}, {24, 8, 4},
                {-24, -8, 4}, {-2, 30, 3}, {2, -30, 3}
        };
        for (int[] pillar : chorusPillars) {
            for (int y = 1; y <= pillar[2]; y++) {
                set(level, center, floorY, pillar[0], y, pillar[1], purpur);
            }
            set(level, center, floorY, pillar[0] + 1, 1, pillar[1], purpur);
            set(level, center, floorY, pillar[0] - 1, 1, pillar[1], purpur);
        }
    }
}
