package com.bigmoon77.maidmind.commander;

import com.github.tartaricacid.touhoulittlemaid.entity.passive.EntityMaid;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.MobCategory;
import net.minecraft.world.entity.ai.attributes.AttributeInstance;
import net.minecraft.world.entity.ai.attributes.Attributes;
import net.minecraft.world.entity.monster.Enemy;
import net.minecraft.world.item.ArrowItem;
import net.minecraft.world.item.BowItem;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.level.ClipContext;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.BlockHitResult;
import net.minecraft.world.phys.HitResult;
import net.minecraft.world.phys.Vec3;
import net.minecraftforge.registries.ForgeRegistries;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.PriorityQueue;
import java.util.Set;
import java.util.UUID;
import java.util.function.Predicate;

/**
 * Observation-only feature extraction for commander trajectories.
 *
 * <p>The rule commander still decides every 40 ticks exactly as before. This
 * class only derives the "judgment materials" recorded alongside each
 * decision: which actions are currently possible for a maid, what the arena
 * cells and registered enemies look like, and how costly/exposed the paths to
 * a few nearby cells are. Nothing here issues orders or changes rewards.</p>
 */
public final class CommanderFeatures {
    /** Last computed arena cell grid, for client debug rendering. */
    public record CellView(double centerX, double centerY, double centerZ,
                           boolean walkable, double exposure,
                           double distEnemy, boolean losToTarget) {}
    public static volatile java.util.List<CellView> lastCells = java.util.List.of();
    public static final double CELL_SIZE_PUBLIC = 3.0;
    private static final int CELL_SIZE = 3;
    /** Rough walking speed used for path-time estimates (blocks per tick). */
    private static final double MAID_SPEED_BLOCKS_PER_TICK = 0.25;
    private static final double CANDIDATE_RADIUS = 9.0;
    private static final double INF = Double.POSITIVE_INFINITY;
    private static final int[][] ORTHOGONAL = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    private static final int[][] EIGHT_DIRECTIONS = {
            {0, -1}, {1, -1}, {1, 0}, {1, 1}, {0, 1}, {-1, 1}, {-1, 0}, {-1, -1}
    };

    private CommanderFeatures() {}

    /** Validity preconditions for the commander action set. */
    record ActionMask(boolean heal, boolean defend, boolean ranged, boolean melee,
                      boolean guard, boolean move, boolean hold) {
        String toJson() {
            return "{\"heal\":" + heal
                    + ",\"defend\":" + defend
                    + ",\"ranged\":" + ranged
                    + ",\"melee\":" + melee
                    + ",\"guard\":" + guard
                    + ",\"move\":" + move
                    + ",\"hold\":" + hold + "}";
        }
    }

    /** Capability summary for one registered arena enemy. */
    record EnemyFeature(UUID uuid, String type, boolean ranged, float maxHealth, double speed) {
        String toJson() {
            return "{\"uuid\":\"" + uuid + "\""
                    + ",\"type\":\"" + type + "\""
                    + ",\"ranged\":" + ranged
                    + ",\"maxHealth\":" + maxHealth
                    + ",\"speed\":" + speed + "}";
        }
    }

    /** One destination candidate plus its grid-path cost from the maid. */
    record PathCandidate(int gridX, int gridZ, double centerX, double centerZ,
                         boolean reachable, double pathTime, double pathExposure,
                         double maxExposedRun, double exposure, double distEnemy,
                         boolean losToTarget) {
        String toJson() {
            return "{\"cell\":[" + centerX + "," + centerZ + "]"
                    + ",\"reachable\":" + reachable
                    + ",\"pathTime\":" + pathTime
                    + ",\"pathExposure\":" + pathExposure
                    + ",\"maxExposedRun\":" + maxExposedRun
                    + ",\"exposure\":" + exposure
                    + ",\"distEnemy\":" + distEnemy
                    + ",\"losToTarget\":" + losToTarget + "}";
        }
    }

    record MaidFeature(ActionMask mask, List<PathCandidate> candidates) {}

    /** Features for one commander decision, keyed by maid UUID. */
    record DecisionFeatures(Map<UUID, MaidFeature> maids,
                            List<EnemyFeature> enemyFeatures,
                            boolean arena) {
        MaidFeature maid(UUID id) {
            return maids.get(id);
        }

        String maskJson(UUID id) {
            MaidFeature feature = maids.get(id);
            return feature == null ? "{}" : feature.mask().toJson();
        }

        String candidatesJson(UUID id) {
            MaidFeature feature = maids.get(id);
            if (feature == null || feature.candidates().isEmpty()) return "[]";
            StringBuilder json = new StringBuilder("[");
            for (int i = 0; i < feature.candidates().size(); i++) {
                if (i > 0) json.append(',');
                json.append(feature.candidates().get(i).toJson());
            }
            return json.append(']').toString();
        }

        String enemyFeaturesJson() {
            StringBuilder json = new StringBuilder("[");
            for (int i = 0; i < enemyFeatures.size(); i++) {
                if (i > 0) json.append(',');
                json.append(enemyFeatures.get(i).toJson());
            }
            return json.append(']').toString();
        }
    }

    /**
     * Derive all recordable features for a decision. Arena scopes (non-empty
     * memberIds) additionally get the cell grid, path candidates, and enemy
     * capability list; a global commander records masks only.
     */
    static DecisionFeatures compute(ServerLevel level, CommanderScope scope,
                                    List<EntityMaid> maids,
                                    List<LivingEntity> scannedEnemies) {
        boolean arena = scope != null && !scope.memberIds().isEmpty();
        List<LivingEntity> enemies = arena
                ? registeredEnemies(level, scope)
                : scannedEnemies;
        List<EnemyFeature> enemyFeatures = arena ? buildEnemyFeatures(enemies) : List.of();
        CellGrid grid = arena ? CellGrid.build(level, scope, enemies) : null;
        if (grid != null) lastCells = grid.views();

        Map<UUID, MaidFeature> perMaid = new LinkedHashMap<>();
        for (EntityMaid maid : maids) {
            ActionMask mask = actionMask(maid, enemies);
            List<PathCandidate> candidates = grid == null
                    ? List.of()
                    : grid.candidatesFor(maid);
            perMaid.put(maid.getUUID(), new MaidFeature(mask, candidates));
        }
        return new DecisionFeatures(perMaid, enemyFeatures, arena);
    }

    private static ActionMask actionMask(EntityMaid maid, List<LivingEntity> enemies) {
        boolean canHeal = maid.getHealth() < maid.getMaxHealth()
                && hasItem(maid, ItemStack::isEdible);
        boolean hasShield = hasItem(maid, CommanderFeatures::isShield);
        boolean hasBow = hasItem(maid, CommanderFeatures::isBow);
        boolean hasArrows = hasItem(maid, stack -> stack.getItem() instanceof ArrowItem);
        boolean enemyAlive = !enemies.isEmpty();
        return new ActionMask(canHeal, hasShield, hasBow && hasArrows, enemyAlive,
                true, true, true);
    }

    /**
     * Possession check across both hands and the maid inventory. The mask asks
     * whether the action is possible, so a shield/food temporarily held in the
     * main hand still counts.
     */
    private static boolean hasItem(EntityMaid maid, Predicate<ItemStack> predicate) {
        if (!maid.getMainHandItem().isEmpty() && predicate.test(maid.getMainHandItem())) return true;
        if (!maid.getOffhandItem().isEmpty() && predicate.test(maid.getOffhandItem())) return true;
        var inventory = maid.getMaidInv();
        for (int slot = 0; slot < inventory.getSlots(); slot++) {
            ItemStack stack = inventory.getStackInSlot(slot);
            if (!stack.isEmpty() && predicate.test(stack)) return true;
        }
        return false;
    }

    private static boolean isShield(ItemStack stack) {
        return stack.is(Items.SHIELD);
    }

    private static boolean isBow(ItemStack stack) {
        return stack.getItem() instanceof BowItem;
    }

    private static List<LivingEntity> registeredEnemies(ServerLevel level, CommanderScope scope) {
        List<LivingEntity> enemies = new ArrayList<>();
        for (UUID id : scope.memberIds()) {
            Entity entity = level.getEntity(id);
            if (entity instanceof LivingEntity living
                    && living.isAlive() && !living.isRemoved()
                    && isEnemy(living)) {
                enemies.add(living);
            }
        }
        // Stable order keeps JSONL records diffable across decisions.
        enemies.sort(java.util.Comparator.comparing(e -> e.getUUID().toString()));
        return enemies;
    }

    private static boolean isEnemy(LivingEntity entity) {
        return entity instanceof Enemy
                || entity.getType().getCategory() == MobCategory.MONSTER;
    }

    private static List<EnemyFeature> buildEnemyFeatures(List<LivingEntity> enemies) {
        List<EnemyFeature> features = new ArrayList<>(enemies.size());
        for (LivingEntity enemy : enemies) {
            ResourceLocation id = ForgeRegistries.ENTITY_TYPES.getKey(enemy.getType());
            AttributeInstance speed = enemy.getAttribute(Attributes.MOVEMENT_SPEED);
            features.add(new EnemyFeature(
                    enemy.getUUID(),
                    id == null ? "unknown" : id.toString(),
                    isRangedType(id),
                    enemy.getMaxHealth(),
                    speed == null ? 0.0 : speed.getValue()));
        }
        return features;
    }

    /**
     * Heuristic ranged capability: known vanilla shooters, or any mob from the
     * {@code resurrecttf} (Tactical Frame gun mob) namespace.
     */
    private static boolean isRangedType(ResourceLocation id) {
        if (id == null) return false;
        if ("resurrecttf".equals(id.getNamespace())) return true;
        return switch (id.getPath()) {
            case "skeleton", "stray", "witch", "blaze", "ghast", "shulker", "pillager" -> true;
            default -> false;
        };
    }

    /** One sampled arena cell. */
    private record Cell(int gridX, int gridZ, double centerX, double centerZ,
                        boolean walkable, double exposure, double distEnemy,
                        boolean losToTarget) {}

    /**
     * Arena cell graph over a 3-block grid. Cell centers sit one block above
     * the arena floor, matching the arena's spawn Y. Paths are found with
     * Dijkstra on 4-neighbour walkable cells; edge cost is one cell width.
     */
    private static final class CellGrid {
        private final int countX;
        private final int countZ;
        private final double originX;
        private final double originZ;
        private final double centerY;
        private final Cell[] cells;

        private CellGrid(int countX, int countZ, double originX, double originZ,
                         double centerY, Cell[] cells) {
            this.countX = countX;
            this.countZ = countZ;
            this.originX = originX;
            this.originZ = originZ;
            this.centerY = centerY;
            this.cells = cells;
        }

        static CellGrid build(ServerLevel level, CommanderScope scope,
                              List<LivingEntity> enemies) {
            AABB box = scope.box();
            double width = box.maxX - box.minX;
            double depth = box.maxZ - box.minZ;
            int countX = Math.max(1, (int) Math.floor(width / CELL_SIZE));
            int countZ = Math.max(1, (int) Math.floor(depth / CELL_SIZE));
            double originX = box.minX + (width - countX * CELL_SIZE) * 0.5;
            double originZ = box.minZ + (depth - countZ * CELL_SIZE) * 0.5;
            // Arena box is AABB(centerBlock).inflate(..): its center Y is
            // centerBlockY + 0.5, i.e. the middle of the maid spawn block
            // (feet block), one above the floor. Using it directly puts
            // feet in the spawn block and ground on the floor block.
            double centerY = box.getCenter().y;

            Cell[] cells = new Cell[countX * countZ];
            for (int gz = 0; gz < countZ; gz++) {
                for (int gx = 0; gx < countX; gx++) {
                    double centerX = originX + (gx + 0.5) * CELL_SIZE;
                    double centerZ = originZ + (gz + 0.5) * CELL_SIZE;
                    boolean walkable = isWalkable(level, centerX, centerY, centerZ);
                    double exposure = 0.0;
                    double distEnemy = -1.0;
                    boolean losToTarget = false;
                    if (walkable) {
                        Vec3 cellCenter = new Vec3(centerX, centerY, centerZ);
                        int visible = 0;
                        double nearest = INF;
                        for (LivingEntity enemy : enemies) {
                            BlockHitResult hit = level.clip(new ClipContext(
                                    enemy.getEyePosition(), cellCenter,
                                    ClipContext.Block.COLLIDER, ClipContext.Fluid.NONE,
                                    enemy));
                            if (hit.getType() == HitResult.Type.MISS) visible++;
                            nearest = Math.min(nearest,
                                    Math.sqrt(enemy.distanceToSqr(cellCenter)));
                        }
                        if (!enemies.isEmpty()) {
                            exposure = visible / (double) enemies.size();
                        }
                        losToTarget = visible > 0;
                        distEnemy = nearest == INF ? -1.0 : nearest;
                    }
                    cells[gz * countX + gx] = new Cell(gx, gz, centerX, centerZ,
                            walkable, exposure, distEnemy, losToTarget);
                }
            }
            return new CellGrid(countX, countZ, originX, originZ, centerY, cells);
        }

        private static boolean isWalkable(ServerLevel level, double x, double y, double z) {
            BlockPos feet = BlockPos.containing(x, y, z);
            BlockPos ground = feet.below();
            BlockState groundState = level.getBlockState(ground);
            if (!groundState.isFaceSturdy(level, ground, Direction.UP)) return false;
            // Two air blocks above the floor: the feet block and head block
            // must both be free of collisions (cover included).
            if (!level.getBlockState(feet).getCollisionShape(level, feet).isEmpty()) return false;
            BlockPos head = feet.above();
            return level.getBlockState(head).getCollisionShape(level, head).isEmpty();
        }

        java.util.List<CellView> views() {
            java.util.List<CellView> out = new java.util.ArrayList<>(cells.length);
            for (Cell c : cells) {
                out.add(new CellView(c.centerX(), centerY, c.centerZ(),
                        c.walkable(), c.exposure(), c.distEnemy(), c.losToTarget()));
            }
            return out;
        }

        private Cell cellAt(double x, double z) {
            int gx = (int) Math.floor((x - originX) / CELL_SIZE);
            int gz = (int) Math.floor((z - originZ) / CELL_SIZE);
            if (gx < 0 || gx >= countX || gz < 0 || gz >= countZ) return null;
            return cells[gz * countX + gx];
        }

        private Cell nearestWalkable(double x, double z) {
            Cell best = null;
            double bestDistance = INF;
            for (Cell cell : cells) {
                if (!cell.walkable()) continue;
                double dx = cell.centerX() - x;
                double dz = cell.centerZ() - z;
                double distance = dx * dx + dz * dz;
                if (distance < bestDistance) {
                    bestDistance = distance;
                    best = cell;
                }
            }
            return best;
        }

        private List<PathCandidate> candidatesFor(EntityMaid maid) {
            Cell current = cellAt(maid.getX(), maid.getZ());
            Cell start = current != null && current.walkable()
                    ? current
                    : nearestWalkable(maid.getX(), maid.getZ());
            if (start == null) return List.of();

            List<Cell> targets = new ArrayList<>();
            Set<Integer> seen = new HashSet<>();
            targets.add(start);
            seen.add(index(start));

            for (int[] direction : EIGHT_DIRECTIONS) {
                double targetX = maid.getX() + direction[0] * CANDIDATE_RADIUS;
                double targetZ = maid.getZ() + direction[1] * CANDIDATE_RADIUS;
                Cell candidate = nearestWalkable(targetX, targetZ);
                if (candidate == null) continue;
                if (seen.add(index(candidate))) targets.add(candidate);
            }

            DijkstraResult shortest = dijkstra(start);
            List<PathCandidate> candidates = new ArrayList<>(targets.size());
            for (Cell target : targets) {
                candidates.add(shortest.toCandidate(target));
            }
            return candidates;
        }

        private DijkstraResult dijkstra(Cell start) {
            double[] distance = new double[cells.length];
            int[] previous = new int[cells.length];
            java.util.Arrays.fill(distance, INF);
            java.util.Arrays.fill(previous, -1);

            int startIndex = index(start);
            distance[startIndex] = 0.0;
            PriorityQueue<Node> queue = new PriorityQueue<>();
            queue.add(new Node(startIndex, 0.0));
            boolean[] settled = new boolean[cells.length];
            while (!queue.isEmpty()) {
                Node node = queue.poll();
                if (settled[node.index()]) continue;
                settled[node.index()] = true;
                Cell cell = cells[node.index()];
                for (int[] offset : ORTHOGONAL) {
                    int nx = cell.gridX() + offset[0];
                    int nz = cell.gridZ() + offset[1];
                    if (nx < 0 || nx >= countX || nz < 0 || nz >= countZ) continue;
                    int neighborIndex = nz * countX + nx;
                    Cell neighbor = cells[neighborIndex];
                    if (!neighbor.walkable() || settled[neighborIndex]) continue;
                    double nextDistance = distance[node.index()] + CELL_SIZE;
                    if (nextDistance < distance[neighborIndex]) {
                        distance[neighborIndex] = nextDistance;
                        previous[neighborIndex] = node.index();
                        queue.add(new Node(neighborIndex, nextDistance));
                    }
                }
            }
            return new DijkstraResult(distance, previous);
        }

        private int index(Cell cell) {
            return cell.gridZ() * countX + cell.gridX();
        }

        private record Node(int index, double distance) implements Comparable<Node> {
            @Override
            public int compareTo(Node other) {
                return Double.compare(distance, other.distance);
            }
        }

        private final class DijkstraResult {
            private final double[] distance;
            private final int[] previous;
            /** Ticks to cross one cell at the configured approximate speed. */
            private final double transitTicks = CELL_SIZE / MAID_SPEED_BLOCKS_PER_TICK;

            private DijkstraResult(double[] distance, int[] previous) {
                this.distance = distance;
                this.previous = previous;
            }

            private PathCandidate toCandidate(Cell target) {
                int targetIndex = index(target);
                double targetDistance = distance[targetIndex];
                if (targetDistance == INF) {
                    return new PathCandidate(target.gridX(), target.gridZ(),
                            target.centerX(), target.centerZ(), false,
                            0.0, 0.0, 0.0, target.exposure(), target.distEnemy(),
                            target.losToTarget());
                }

                List<Cell> path = new ArrayList<>();
                for (int cursor = targetIndex; cursor >= 0; cursor = previous[cursor]) {
                    path.add(cells[cursor]);
                }

                double pathExposure = 0.0;
                double maxExposedRun = 0.0;
                double currentRun = 0.0;
                for (Cell cell : path) {
                    pathExposure += cell.exposure() * transitTicks;
                    if (cell.exposure() > 0.0) {
                        currentRun += transitTicks;
                        maxExposedRun = Math.max(maxExposedRun, currentRun);
                    } else {
                        currentRun = 0.0;
                    }
                }
                return new PathCandidate(target.gridX(), target.gridZ(),
                        target.centerX(), target.centerZ(), true,
                        targetDistance / MAID_SPEED_BLOCKS_PER_TICK,
                        pathExposure, maxExposedRun,
                        target.exposure(), target.distEnemy(), target.losToTarget());
            }
        }
    }
}
