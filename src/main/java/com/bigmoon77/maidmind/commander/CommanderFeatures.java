package com.bigmoon77.maidmind.commander;

import com.bigmoon77.maidmind.MaidMind;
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
import net.minecraft.world.item.CrossbowItem;
import net.minecraft.world.item.Item;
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
import java.util.LinkedHashSet;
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
                           double rangedExposure, double meleeThreat,
                           double distEnemy, boolean losToTarget) {}
    /** Server-thread-published immutable snapshot for client debug rendering. */
    private static volatile List<CellView> cellsSnapshot = List.of();

    /** Immutable snapshot of the last computed arena cell grid. */
    public static List<CellView> cellsSnapshot() {
        return cellsSnapshot;
    }

    public static final double CELL_SIZE_PUBLIC = 3.0;
    private static final int CELL_SIZE = 3;
    /** Rough walking speed used for path-time estimates (blocks per tick). */
    private static final double MAID_SPEED_BLOCKS_PER_TICK = 0.25;
    private static final double CANDIDATE_RADIUS = 9.0;
    private static final java.util.concurrent.atomic.AtomicLong CANDIDATE_CALLS =
            new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong COARSE_CANDIDATE_TOTAL =
            new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong REFINED_CANDIDATE_TOTAL =
            new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong MAX_CANDIDATES_PER_CALL =
            new java.util.concurrent.atomic.AtomicLong();
    /** Fallback melee reach distance for non-arena scopes. */
    private static final double MELEE_FALLBACK_RANGE = 32.0;
    /**
     * Minimum edge weight floor for the hidden-path search: transit ticks are
     * scaled by (0.05 + rangedExposure of the entered cell), so fully hidden
     * cells still cost 0.05 * transitTicks and shorter hidden routes win.
     */
    private static final double HIDDEN_PATH_BASE_COST = 0.05;
    /** Ticks to cross one 3-block cell at the rough walking speed. */
    private static final double TRANSIT_TICKS = CELL_SIZE / MAID_SPEED_BLOCKS_PER_TICK;
    /** Half-angle of the shotgun-like cone used for 味方への誤射 estimates. */
    private static final double SPREAD_CONE_HALF_ANGLE_DEGREES = 20.0;
    private static final double INF = Double.POSITIVE_INFINITY;

    /** Ranged weapon shot shape from the small config table below. */
    public enum WeaponKind {
        SINGLE, SPREAD, AREA;

        String jsonName() {
            return name().toLowerCase(java.util.Locale.ROOT);
        }
    }

    /**
     * Damage class used for weapon-effectiveness judgment material. BEAM
     * pierces Tactical Frame 敵 defense (their PENETRATE damage source);
     * EXPLOSIVE covers blast/launcher weapons; OTHER marks weapons whose
     * classification is not confirmed yet.
     */
    public enum DamageClass {
        NORMAL, BEAM, EXPLOSIVE, OTHER;

        public String jsonName() {
            return name().toLowerCase(java.util.Locale.ROOT);
        }
    }

    /**
     * Weapon configuration entry: shot shape plus blast radius in blocks
     * (radius is 0 for single/spread), damage class, special-action flag/note
     * for melee weapons, and cost per shot where known. {@code costPerShot}
     * is an ammo item id plus count (for example {@code "resurrecttf:boxshot x1"}),
     * {@code "none"} for a weapon with no ammo cost, or {@code "unknown"}.
     */
    public record WeaponProfile(WeaponKind kind, double radius,
                                DamageClass damageClass,
                                boolean hasSpecialAction,
                                String specialActionNote,
                                String costPerShot) {
        static final WeaponProfile SINGLE = new WeaponProfile(WeaponKind.SINGLE, 0.0,
                DamageClass.NORMAL, false, "", "unknown");
        static final WeaponProfile SPREAD = new WeaponProfile(WeaponKind.SPREAD, 0.0,
                DamageClass.NORMAL, false, "", "unknown");

        static WeaponProfile area(double radius) {
            return new WeaponProfile(WeaponKind.AREA, radius,
                    DamageClass.EXPLOSIVE, false, "", "unknown");
        }

        static WeaponProfile tf(String ammoId) {
            return new WeaponProfile(WeaponKind.SINGLE, 0.0, DamageClass.NORMAL,
                    false, "", ammoId == null ? "unknown" : ammoId + " x1");
        }

        static WeaponProfile spread(String ammoId) {
            return new WeaponProfile(WeaponKind.SPREAD, 0.0, DamageClass.NORMAL,
                    false, "", ammoId == null ? "unknown" : ammoId + " x1");
        }

        static WeaponProfile beam(String ammoId) {
            return new WeaponProfile(WeaponKind.SINGLE, 0.0, DamageClass.BEAM,
                    false, "", ammoId == null ? "unknown" : ammoId + " x1");
        }

        static WeaponProfile explosive(double radius, String ammoId) {
            return new WeaponProfile(WeaponKind.AREA, radius, DamageClass.EXPLOSIVE,
                    false, "", ammoId == null ? "unknown" : ammoId + " x1");
        }

        static WeaponProfile specialMelee(String note, String costPerShot) {
            return new WeaponProfile(WeaponKind.SINGLE, 0.0, DamageClass.NORMAL,
                    true, note, costPerShot);
        }
    }

    /**
     * Weapon kind table. Unknown ranged weapons default to single/normal with
     * unknown cost. TF guns craftable at the gun workbench (GunCraftRecipes)
     * are single except the shotgun family, which is spread. Area entries
     * carry an approximate blast radius in blocks. Bow is single.
     *
     * <p>Damage classes were classified from the ResurrectTF jar language
     * names and item classes: beam* items and railgun/particle cannon are
     * beam-type energy weapons, launcher/cannon area entries are explosive,
     * and plasma edge / heat edge / black lance / shot lancer are melee
     * weapons with charged special actions.
     */
    private static final Map<ResourceLocation, WeaponProfile> WEAPON_TABLE =
            new LinkedHashMap<>();

    static {
        WEAPON_TABLE.put(new ResourceLocation("minecraft", "bow"),
                new WeaponProfile(WeaponKind.SINGLE, 0.0, DamageClass.NORMAL,
                        false, "", "minecraft:arrow x1"));
        WEAPON_TABLE.put(new ResourceLocation("minecraft", "crossbow"),
                new WeaponProfile(WeaponKind.SINGLE, 0.0, DamageClass.NORMAL,
                        false, "", "minecraft:arrow x1"));
        // ResurrectTF tier-1 gun-workbench weapon families (iron ingot/flint
        // recipes) -> single normal-bullet firearms with their box ammo.
        WEAPON_TABLE.put(new ResourceLocation("resurrecttf", "ak47"),
                WeaponProfile.tf("resurrecttf:boxrifle"));
        WEAPON_TABLE.put(new ResourceLocation("resurrecttf", "m16a1"),
                WeaponProfile.tf("resurrecttf:boxrifle"));
        WEAPON_TABLE.put(new ResourceLocation("resurrecttf", "uzi"),
                WeaponProfile.tf("resurrecttf:boxrifle"));
        WEAPON_TABLE.put(new ResourceLocation("resurrecttf", "evo3a1"),
                WeaponProfile.tf("resurrecttf:boxrifle"));
        WEAPON_TABLE.put(new ResourceLocation("resurrecttf", "ppsh41"),
                WeaponProfile.tf("resurrecttf:boxrifle"));
        WEAPON_TABLE.put(new ResourceLocation("resurrecttf", "m1911"),
                WeaponProfile.tf("resurrecttf:boxrifle"));
        WEAPON_TABLE.put(new ResourceLocation("resurrecttf", "desert_eagle"),
                WeaponProfile.tf("resurrecttf:boxrifle"));
        WEAPON_TABLE.put(new ResourceLocation("resurrecttf", "m24sws"),
                WeaponProfile.tf("resurrecttf:boxsniper"));
        WEAPON_TABLE.put(new ResourceLocation("resurrecttf", "svd"),
                WeaponProfile.tf("resurrecttf:boxsniper"));
        // ResurrectTF shotgun-family workbench guns -> spread cone.
        WEAPON_TABLE.put(new ResourceLocation("resurrecttf", "spas12"),
                WeaponProfile.spread("resurrecttf:boxshot"));
        WEAPON_TABLE.put(new ResourceLocation("resurrecttf", "saiga12"),
                WeaponProfile.spread("resurrecttf:boxshot"));
        WEAPON_TABLE.put(new ResourceLocation("resurrecttf", "m1014"),
                WeaponProfile.spread("resurrecttf:boxshot"));
        WEAPON_TABLE.put(new ResourceLocation("resurrecttf", "vepr12"),
                WeaponProfile.spread("resurrecttf:boxshot"));
        WEAPON_TABLE.put(new ResourceLocation("resurrecttf", "m870"),
                WeaponProfile.spread("resurrecttf:boxshot"));
        WEAPON_TABLE.put(new ResourceLocation("resurrecttf", "aa12"),
                WeaponProfile.spread("resurrecttf:boxshot"));
        // TODO: these names contain "shotgun" in lang/model names but they are
        // not in the gun workbench recipe table; enable spread after confirming
        // that they actually fire a spread cone. beamshotgun is classified as
        // a beam weapon below from its jar name/class.
        // WEAPON_TABLE.put(new ResourceLocation("resurrecttf", "baem_shotgun"),
        //         WeaponProfile.spread("resurrecttf:boxshot"));
        // ResurrectTF beam-type energy weapons pierce TF 敵 defense (PENETRATE
        // damage source; BEAM/BEAM2/BEAM3/LASER bullet kinds or railgun/particle
        // cannon entity classes).
        WEAPON_TABLE.put(new ResourceLocation("resurrecttf", "beam_blaster"),
                WeaponProfile.beam("resurrecttf:boxenergy"));
        WEAPON_TABLE.put(new ResourceLocation("resurrecttf", "beam_magnum"),
                WeaponProfile.beam("resurrecttf:boxenergy"));
        WEAPON_TABLE.put(new ResourceLocation("resurrecttf", "beam_rifle"),
                WeaponProfile.beam("resurrecttf:boxenergy"));
        // TODO: confirm beamshotgun shot shape (spread vs single); damage class
        // is beam from the jar item name and energy-gun family.
        WEAPON_TABLE.put(new ResourceLocation("resurrecttf", "beamshotgun"),
                WeaponProfile.beam("resurrecttf:boxenergy"));
        WEAPON_TABLE.put(new ResourceLocation("resurrecttf", "railgun"),
                WeaponProfile.beam("resurrecttf:boxenergy"));
        // TODO: confirm particle_cannon damage class from in-game damage source;
        // jar name/ammo (boxenergy) identifies it as an energy/beam cannon.
        WEAPON_TABLE.put(new ResourceLocation("resurrecttf", "particle_cannon"),
                WeaponProfile.beam("resurrecttf:boxenergy"));
        // ResurrectTF launcher/cannon items approximated as area blasts.
        WEAPON_TABLE.put(new ResourceLocation("resurrecttf", "mgl140"),
                WeaponProfile.explosive(3.0, "resurrecttf:boxgrenade"));
        WEAPON_TABLE.put(new ResourceLocation("resurrecttf", "rocketlauncher"),
                WeaponProfile.explosive(4.0, "resurrecttf:boxgrenade"));
        // TODO: confirm poisonlauncher / gravity_cannon blast classification;
        // both are modeled as area cannon items from jar names.
        WEAPON_TABLE.put(new ResourceLocation("resurrecttf", "poisonlauncher"),
                WeaponProfile.explosive(3.0, "resurrecttf:boxgrenade"));
        WEAPON_TABLE.put(new ResourceLocation("resurrecttf", "gravity_cannon"),
                WeaponProfile.explosive(4.0, "resurrecttf:boxgrenade"));
        // ResurrectTF melee weapons with special actions (jar item ids:
        // plasmaedge, heatedge, blacklance, shot_lancer).
        WEAPON_TABLE.put(new ResourceLocation("resurrecttf", "plasmaedge"),
                WeaponProfile.specialMelee(
                        "ChargeSword PLASMA: charged special and periodic lightning on hit",
                        "none"));
        WEAPON_TABLE.put(new ResourceLocation("resurrecttf", "heatedge"),
                WeaponProfile.specialMelee(
                        "ChargeSword HEAT: charged special and sets target on fire on hit",
                        "none"));
        WEAPON_TABLE.put(new ResourceLocation("resurrecttf", "blacklance"),
                WeaponProfile.specialMelee(
                        "Blacklance: charged long-reach lightning attack consumes blackshell",
                        "resurrecttf:blackshell x1"));
        WEAPON_TABLE.put(new ResourceLocation("resurrecttf", "shot_lancer"),
                WeaponProfile.specialMelee(
                        "ShotLancer: charged lance fires a projectile and consumes lanceshell",
                        "resurrecttf:lanceshell x1"));
        // Other identifiable TF gun items default to single/normal/unknown
        // cost through the fallback below; TODO add per-item cost entries once
        // each gun's ammo box mapping is confirmed from gameplay.
    }

    /** Look up the configured profile by item id; unknown ids default to SINGLE. */
    public static WeaponProfile weaponProfileById(ResourceLocation id) {
        if (id == null) return WeaponProfile.SINGLE;
        WeaponProfile configured = WEAPON_TABLE.get(id);
        return configured == null ? WeaponProfile.SINGLE : configured;
    }

    /**
     * Look up the shot shape and weapon metadata for the held ItemStack. Empty
     * or unknown items default to single/normal (the same assumption as an
     * unarmed maid using a bow).
     */
    public static WeaponProfile weaponProfile(ItemStack stack) {
        if (stack == null || stack.isEmpty()) return WeaponProfile.SINGLE;
        ResourceLocation id = ForgeRegistries.ITEMS.getKey(stack.getItem());
        if (id == null) return WeaponProfile.SINGLE;
        WeaponProfile configured = WEAPON_TABLE.get(id);
        if (configured != null) return configured;
        if (stack.getItem() instanceof BowItem) return WeaponProfile.SINGLE;
        return WeaponProfile.SINGLE;
    }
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

    /**
     * Capability summary for one registered arena enemy. {@code weaponClassDamage}
     * holds the historical mean actual damage per hit against this enemy type
     * for the normal/beam/explosive weapon classes (-1 when no data yet).
     */
    record EnemyFeature(UUID uuid, String type, boolean ranged, float maxHealth,
                        float health, double speed, double distSquadCentroid,
                        Map<String, Double> weaponClassDamage,
                        double attackDamage, double meleeDamage,
                        double observedMeanDamage, double observedMaxDamage,
                        long observedHits, Vec3 position) {
        String weaponClassDamageJson() {
            StringBuilder json = new StringBuilder("{");
            String[] classes = {"normal", "beam", "explosive"};
            for (int i = 0; i < classes.length; i++) {
                if (i > 0) json.append(',');
                Double value = weaponClassDamage == null
                        ? null : weaponClassDamage.get(classes[i]);
                json.append('"').append(classes[i]).append("\":");
                if (value == null || value.isNaN() || value.isInfinite() || value < 0.0) {
                    json.append("-1");
                } else {
                    json.append(value);
                }
            }
            return json.append('}').toString();
        }

        String toJson() {
            return "{\"uuid\":\"" + uuid + "\""
                    + ",\"type\":\"" + type + "\""
                    + ",\"ranged\":" + ranged
                    + ",\"maxHealth\":" + maxHealth
                    + ",\"health\":" + health
                    + ",\"speed\":" + speed
                    + ",\"distSquadCentroid\":" + distSquadCentroid
                    + ",\"attackDamage\":" + attackDamage
                    + ",\"meleeDamage\":" + meleeDamage
                    + ",\"observedMeanDamage\":" + observedMeanDamage
                    + ",\"observedMaxDamage\":" + observedMaxDamage
                    + ",\"observedDamageHits\":" + observedHits
                    + ",\"pos\":[" + position.x + "," + position.y + "," + position.z + "]"
                    + ",\"weaponClassDamage\":" + weaponClassDamageJson() + "}";
        }
    }

    /**
     * One destination candidate plus its grid-path cost from the maid.
     *
     * <p>Existing fields describe the shortest path: {@code pathTime},
     * {@code pathExposure} (all-enemy 見られ度 weighted by transit ticks) and
     * {@code maxExposedRun}. The {@code hidden*} fields describe the
     * minimum-見られ度 path where only ranged enemies contribute
     * {@code rangedExposure}. {@code rangedExposure} is visible ranged enemies
     * divided by all ranged enemies (0 when none); {@code meleeThreat} is the
     * nearest melee enemy distance in blocks, or -1 when no melee enemy exists.
     * The 逃げ道 (escape route) fields describe, from the candidate cell, the
     * minimum-見られ度 route to a walkable cell with {@code rangedExposure == 0}
     * (or the lowest available ranged 見られ度 when no walkable cell is fully
     * hidden). {@code escapeExists} is true when such a route is reachable,
     * {@code escapeTime} is its length in ticks and {@code escapeExposure} is
     * the ranged 見られ度 integral (entered cells weighted by transit ticks)
     * along it; both are 0 when no escape exists. {@code exits} is the number
     * of walkable orthogonal neighbour cells (0-4), a dead-end indicator.
     * The 味方への誤射 fields assume the maid shoots from this cell at the
     * current target: {@code weaponKind} is single/spread/area,
     * {@code allyLineDistance} is the minimum distance from another
     * registered maid to the segment cell -> target position (-1 when there
     * is no target or no other maid), and {@code alliesAtRisk} counts allies
     * in the spread cone or the area blast radius (0 for single or no target).
     */
    record PathCandidate(int gridX, int gridZ, double centerX, double centerZ,
                         boolean reachable, double pathTime, double pathExposure,
                         double maxExposedRun, double exposure, double rangedExposure,
                         double meleeThreat, double distEnemy, boolean losToTarget,
                         double hiddenPathTime, double hiddenPathExposure,
                         double hiddenMaxExposedRun,
                         boolean escapeExists, double escapeTime,
                         double escapeExposure, int exits,
                         String weaponKind, double allyLineDistance,
                         int alliesAtRisk, double approachRisk,
                         boolean lethalRisk) {
        String toJson() {
            return "{\"cell\":[" + centerX + "," + centerZ + "]"
                    + ",\"reachable\":" + reachable
                    + ",\"pathTime\":" + pathTime
                    + ",\"pathExposure\":" + pathExposure
                    + ",\"maxExposedRun\":" + maxExposedRun
                    + ",\"exposure\":" + exposure
                    + ",\"rangedExposure\":" + rangedExposure
                    + ",\"meleeThreat\":" + meleeThreat
                    + ",\"distEnemy\":" + distEnemy
                    + ",\"losToTarget\":" + losToTarget
                    + ",\"hiddenPathTime\":" + hiddenPathTime
                    + ",\"hiddenPathExposure\":" + hiddenPathExposure
                    + ",\"hiddenMaxExposedRun\":" + hiddenMaxExposedRun
                    + ",\"escapeExists\":" + escapeExists
                    + ",\"escapeTime\":" + escapeTime
                    + ",\"escapeExposure\":" + escapeExposure
                    + ",\"exits\":" + exits
                    + ",\"weaponKind\":\"" + weaponKind + "\""
                    + ",\"allyLineDistance\":" + allyLineDistance
                    + ",\"alliesAtRisk\":" + alliesAtRisk
                    + ",\"approachRisk\":" + approachRisk
                    + ",\"lethalRisk\":" + lethalRisk + "}";
        }
    }

    record MaidFeature(ActionMask mask, List<PathCandidate> candidates) {}

    /** One 4x4 spatial-summary region token for the transformer commander. */
    public record SpatialRegion(Vec3 position, double walkableRate, double coverRate,
                                double meanRangedExposure, double maxRangedExposure,
                                double enemyCount, double allyCount,
                                double maxApproachRisk) {
        public String toJson() {
            return "{\"pos\":[" + position.x + "," + position.y + "," + position.z + "]"
                    + ",\"features\":[" + walkableRate + "," + coverRate + ","
                    + meanRangedExposure + "," + maxRangedExposure + ","
                    + enemyCount + "," + allyCount + "," + maxApproachRisk + "]}";
        }
    }

    /** Global candidate-cell token shared by every maid pointer head. */
    public record TransformerCandidate(Vec3 cell, boolean reachable,
                                       double exposure, double rangedExposure,
                                       double meleeThreat, double distEnemy,
                                       boolean escapeExists, double escapeTime,
                                       double escapeExposure, int exits,
                                       double allyLineDistance, int alliesAtRisk,
                                       boolean losToTarget, double approachRisk,
                                       boolean lethalRisk) {
        public String toJson() {
            return "{\"cell\":[" + cell.x + "," + cell.y + "," + cell.z + "]"
                    + ",\"reachable\":" + reachable
                    + ",\"exposure\":" + exposure
                    + ",\"rangedExposure\":" + rangedExposure
                    + ",\"meleeThreat\":" + meleeThreat
                    + ",\"distEnemy\":" + distEnemy
                    + ",\"escapeExists\":" + escapeExists
                    + ",\"escapeTime\":" + escapeTime
                    + ",\"escapeExposure\":" + escapeExposure
                    + ",\"exits\":" + exits
                    + ",\"allyLineDistance\":" + allyLineDistance
                    + ",\"alliesAtRisk\":" + alliesAtRisk
                    + ",\"losToTarget\":" + losToTarget
                    + ",\"approachRisk\":" + approachRisk
                    + ",\"lethalRisk\":" + lethalRisk + "}";
        }
    }

    /**
     * Features for one commander decision, keyed by maid UUID. Keeps the
     * decision's arena cell grid so destination reachability snapping reuses
     * the same walkability/reachability graph instead of rebuilding it.
     */
    static final class DecisionFeatures {
        private final Map<UUID, MaidFeature> maids;
        private final List<EnemyFeature> enemyFeatures;
        private final boolean arena;
        private final CellGrid grid;
        private final List<SpatialRegion> spatialRegions;
        private final List<TransformerCandidate> transformerCandidates;

        DecisionFeatures(Map<UUID, MaidFeature> maids,
                         List<EnemyFeature> enemyFeatures,
                         boolean arena, CellGrid grid,
                         List<SpatialRegion> spatialRegions,
                         List<TransformerCandidate> transformerCandidates) {
            this.maids = maids;
            this.enemyFeatures = enemyFeatures;
            this.arena = arena;
            this.grid = grid;
            this.spatialRegions = spatialRegions == null ? List.of() : spatialRegions;
            this.transformerCandidates = transformerCandidates == null
                    ? List.of() : transformerCandidates;
        }

        List<SpatialRegion> spatialRegions() { return spatialRegions; }

        List<TransformerCandidate> transformerCandidates() { return transformerCandidates; }

        String spatialRegionsJson() {
            StringBuilder json = new StringBuilder("[");
            for (int i = 0; i < spatialRegions.size(); i++) {
                if (i > 0) json.append(',');
                json.append(spatialRegions.get(i).toJson());
            }
            return json.append(']').toString();
        }

        String transformerCandidatesJson() {
            StringBuilder json = new StringBuilder("[");
            for (int i = 0; i < transformerCandidates.size(); i++) {
                if (i > 0) json.append(',');
                json.append(transformerCandidates.get(i).toJson());
            }
            return json.append(']').toString();
        }

        MaidFeature maid(UUID id) {
            return maids.get(id);
        }

        boolean arena() {
            return arena;
        }

        List<EnemyFeature> enemyFeatures() {
            return enemyFeatures;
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

        /**
         * Exclude a destination whose cell is non-walkable, unreachable from
         * the maid's cell, or outside the arena box; snap it to the nearest
         * reachable walkable cell center. Non-arena scopes have no cell graph
         * and keep the destination unchanged.
         */
        Vec3 snapDestination(EntityMaid maid, String source, Vec3 destination) {
            if (grid == null || destination == null) return destination;
            try {
                return grid.snapDestination(maid, source, destination);
            } catch (RuntimeException e) {
                MaidMind.LOGGER.warn("[CommanderFeatures] destination snap failed, keeping original: {}",
                        e.toString());
                return destination;
            }
        }

        /**
         * Stall-break reposition destination: snap {@code desired} to the
         * nearest reachable non-edge cell that has line of sight to
         * {@code enemy} when any such cell exists, otherwise fall back to the
         * normal destination snap.
         */
        Vec3 stallRepositionDestination(EntityMaid maid, LivingEntity enemy, Vec3 desired) {
            if (grid == null || desired == null) return desired;
            try {
                return grid.stallRepositionDestination(maid, enemy, desired);
            } catch (RuntimeException e) {
                MaidMind.LOGGER.warn("[CommanderFeatures] stall destination search failed, snapping normally: {}",
                        e.toString());
                return snapDestination(maid, "stall-break", desired);
            }
        }
    }

    /** Reset adaptive candidate counters for a fresh evaluation phase/test. */
    public static void resetCandidateRefinementStats() {
        CANDIDATE_CALLS.set(0L);
        COARSE_CANDIDATE_TOTAL.set(0L);
        REFINED_CANDIDATE_TOTAL.set(0L);
        MAX_CANDIDATES_PER_CALL.set(0L);
    }

    /** Compact candidate-count summary for logs and the refinement report. */
    public static String candidateRefinementSummary() {
        long calls = CANDIDATE_CALLS.get();
        long coarse = COARSE_CANDIDATE_TOTAL.get();
        long refined = REFINED_CANDIDATE_TOTAL.get();
        double coarseAvg = calls == 0L ? 0.0 : coarse / (double) calls;
        double finalAvg = calls == 0L ? 0.0 : (coarse + refined) / (double) calls;
        return String.format(java.util.Locale.ROOT,
                "calls=%d coarseTotal=%d refinedAdded=%d coarseAvg=%.3f finalAvg=%.3f maxPerCall=%d",
                calls, coarse, refined, coarseAvg, finalAvg, MAX_CANDIDATES_PER_CALL.get());
    }

    /** Cumulative destination reachability snap counters for stats/logs. */
    private static final java.util.concurrent.atomic.AtomicLong SNAPPED_DESTINATIONS =
            new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong KEPT_UNREACHABLE_DESTINATIONS =
            new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong EDGE_SNAPPED_DESTINATIONS =
            new java.util.concurrent.atomic.AtomicLong();

    static long snappedDestinationCount() {
        return SNAPPED_DESTINATIONS.get();
    }

    static long keptUnreachableDestinationCount() {
        return KEPT_UNREACHABLE_DESTINATIONS.get();
    }

    /** Snaps counted above whose original destination cell was on the arena edge ring. */
    static long edgeSnappedDestinationCount() {
        return EDGE_SNAPPED_DESTINATIONS.get();
    }

    /**
     * True when the world position falls in the outermost ring of cells of the
     * arena cell grid (cells touching the arena box border). Edge cells still
     * describe terrain in the feature grid and visualization; only destination
     * selection treats them as invalid.
     */
    public static boolean isArenaEdgeCell(AABB box, double x, double z) {
        double width = box.maxX - box.minX;
        double depth = box.maxZ - box.minZ;
        int countX = Math.max(1, (int) Math.floor(width / CELL_SIZE));
        int countZ = Math.max(1, (int) Math.floor(depth / CELL_SIZE));
        double originX = box.minX + (width - countX * CELL_SIZE) * 0.5;
        double originZ = box.minZ + (depth - countZ * CELL_SIZE) * 0.5;
        int gx = (int) Math.floor((x - originX) / CELL_SIZE);
        int gz = (int) Math.floor((z - originZ) / CELL_SIZE);
        if (gx < 0 || gx >= countX || gz < 0 || gz >= countZ) return false;
        return isEdgeCell(gx, gz, countX, countZ);
    }

    private static boolean isEdgeCell(int gx, int gz, int countX, int countZ) {
        return gx == 0 || gz == 0 || gx == countX - 1 || gz == countZ - 1;
    }

    /**
     * Standalone destination snap for callers without a cached decision grid
     * (manual MOVE commands inside an active arena scope).
     */
    public static Vec3 snapDestination(ServerLevel level, CommanderScope scope, EntityMaid maid,
                                       String source, Vec3 destination) {
        if (scope == null || level == null || maid == null || destination == null) return destination;
        try {
            CellGrid grid = CellGrid.build(level, scope, registeredEnemies(level, scope));
            return grid.snapDestination(maid, source, destination);
        } catch (RuntimeException e) {
            MaidMind.LOGGER.warn("[CommanderFeatures] manual destination snap failed, keeping original: {}",
                    e.toString());
            return destination;
        }
    }

    /**
     * Derive all recordable features for a decision. Arena scopes (non-null
     * scope) additionally get the cell grid, path candidates, and enemy
     * capability list; a global commander records masks only.
     */
    static DecisionFeatures compute(ServerLevel level, CommanderScope scope,
                                    List<EntityMaid> maids,
                                    List<LivingEntity> scannedEnemies) {
        return compute(level, scope, maids, scannedEnemies, false);
    }

    static DecisionFeatures compute(ServerLevel level, CommanderScope scope,
                                    List<EntityMaid> maids,
                                    List<LivingEntity> scannedEnemies,
                                    boolean adaptiveCellRefinement) {
        boolean arena = scope != null;
        List<LivingEntity> enemies = arena
                ? registeredEnemies(level, scope)
                : scannedEnemies;
        Vec3 squadCentroid = squadCentroid(maids);
        List<EnemyFeature> enemyFeatures = arena
                ? buildEnemyFeatures(enemies, squadCentroid) : List.of();
        CellGrid grid = arena ? CellGrid.build(level, scope, enemies) : null;
        if (grid != null) cellsSnapshot = grid.views();

        Map<UUID, MaidFeature> perMaid = new LinkedHashMap<>();
        for (EntityMaid maid : maids) {
            ActionMask mask = actionMask(level, maid, enemies, grid);
            WeaponProfile profile = heldWeaponProfile(maid);
            LivingEntity aimTarget = aimTargetFor(maid, enemies);
            List<PathCandidate> candidates = grid == null
                    ? List.of()
                    : grid.candidatesFor(maid, maids, aimTarget, profile,
                            adaptiveCellRefinement);
            perMaid.put(maid.getUUID(), new MaidFeature(mask, candidates));
        }
        List<SpatialRegion> spatialRegions = grid == null
                ? List.of() : grid.spatialRegions(maids, enemies);
        List<LivingEntity> candidateEnemies = new ArrayList<>(enemies);
        Vec3 samplingCentroid = squadCentroid(maids);
        candidateEnemies.sort(java.util.Comparator
                .comparingDouble((LivingEntity e) -> e.distanceToSqr(samplingCentroid))
                .thenComparing(e -> e.getUUID().toString()));
        List<TransformerCandidate> transformerCandidates = grid == null
                ? List.of() : grid.transformerCandidates(maids, candidateEnemies);
        return new DecisionFeatures(perMaid, enemyFeatures, arena, grid,
                spatialRegions, transformerCandidates);
    }

    /**
     * Weapon profile for candidate weaponKind / ally-risk features. Arena maids
     * stay keyed to their configured primary ranged arm even after execution
     * switches the main hand to the secondary weapon. Non-arena maids use the
     * main-hand item; an unrecognized item assumes bow (single).
     */
    private static WeaponProfile heldWeaponProfile(EntityMaid maid) {
        ResourceLocation armId = ArenaController.INSTANCE.arenaArmWeaponId(maid);
        if (armId != null) {
            Item armItem = ForgeRegistries.ITEMS.getValue(armId);
            if (armItem != null) return weaponProfile(new ItemStack(armItem));
        }
        return weaponProfile(maid.getMainHandItem());
    }

    /**
     * Current aim target for one maid: the active commander order's follow
     * target when it is still one of the known enemies, otherwise the nearest
     * registered/scanned enemy to the maid.
     */
    private static LivingEntity aimTargetFor(EntityMaid maid,
                                             List<LivingEntity> enemies) {
        if (enemies.isEmpty()) return null;
        var state = CommanderController.INSTANCE.state(maid.getUUID()).orElse(null);
        if (state != null && !isTerminalStatus(state.status())
                && state.command().followTargetUuid() != null) {
            UUID ordered = state.command().followTargetUuid();
            for (LivingEntity enemy : enemies) {
                if (enemy.getUUID().equals(ordered)) return enemy;
            }
        }
        LivingEntity nearest = null;
        double best = INF;
        for (LivingEntity enemy : enemies) {
            double distance = maid.distanceToSqr(enemy);
            if (distance < best) {
                best = distance;
                nearest = enemy;
            }
        }
        return nearest;
    }

    private static boolean isTerminalStatus(CommanderController.Status status) {
        return switch (status) {
            case COMPLETED, EXPIRED, CLEARED, TARGET_LOST, MAID_UNAVAILABLE -> true;
            case ACCEPTED, EXECUTING, INTERRUPTED -> false;
        };
    }

    private static Vec3 squadCentroid(List<EntityMaid> maids) {
        if (maids.isEmpty()) return Vec3.ZERO;
        Vec3 sum = Vec3.ZERO;
        for (EntityMaid maid : maids) sum = sum.add(maid.position());
        return sum.scale(1.0 / maids.size());
    }

    /** True when the maid carries a usable ranged weapon with matching ammo. */
    static boolean hasUsableRangedWeapon(EntityMaid maid) {
        boolean hasBow = hasItem(maid, CommanderFeatures::isBow);
        boolean hasArrows = hasItem(maid, stack -> stack.getItem() instanceof ArrowItem);
        return (hasBow && hasArrows) || hasUsableTfFirearm(maid);
    }

    private static ActionMask actionMask(ServerLevel level, EntityMaid maid,
                                         List<LivingEntity> enemies, CellGrid grid) {
        boolean canHeal = maid.getHealth() < maid.getMaxHealth()
                && hasItem(maid, ItemStack::isEdible);
        boolean hasShield = hasItem(maid, CommanderFeatures::isShield);
        // Ranged requires a usable launched weapon (bow+arrows, crossbow+arrows
        // or a ResurrectTF firearm / arena arm weapon with ammo) plus an enemy
        // the maid can actually see (見通し) from her eye position. Including
        // TF guns here fixes the earlier bow-only mask bug.
        boolean hasRangedWeapon = hasUsableRangedWeapon(maid);
        boolean canRanged = hasRangedWeapon && hasVisibleEnemy(level, maid, enemies);
        // Melee needs an enemy that can be reached: in arena scope this is
        // approximated by enemy cell reachability on the cell graph; outside
        // arena scope by plain distance below 32 blocks.
        boolean canMelee = hasReachableEnemy(maid, enemies, grid);
        // Guard is valid when the post cell is walkable and reachable in arena
        // scope; global scope has no cell graph, so it stays true.
        boolean canGuard = grid == null || grid.postReachable(maid);
        // Move and hold have no item or target precondition and the executor
        // always accepts them; unreachable destinations expire normally, so
        // the mask leaves both true.
        return new ActionMask(canHeal, hasShield, canRanged, canMelee,
                canGuard, true, true);
    }

    /**
     * True when the maid possesses a usable ResurrectTF firearm either in a
     * hand/inventory or as her configured arena arm weapon. Ammo usability is
     * checked through {@link TfGunSupport#hasUsableAmmo} so an exhausted gun
     * with no matching ammo does not keep the ranged mask open.
     */
    private static boolean hasUsableTfFirearm(EntityMaid maid) {
        if (isUsableTfFirearm(maid, maid.getMainHandItem())) return true;
        if (isUsableTfFirearm(maid, maid.getOffhandItem())) return true;
        ResourceLocation armId = ArenaController.INSTANCE.arenaArmWeaponId(maid);
        if (armId != null) {
            Item armItem = ForgeRegistries.ITEMS.getValue(armId);
            if (armItem != null && isUsableTfFirearm(maid, new ItemStack(armItem))) return true;
        }
        var inventory = maid.getMaidInv();
        for (int slot = 0; slot < inventory.getSlots(); slot++) {
            if (isUsableTfFirearm(maid, inventory.getStackInSlot(slot))) return true;
        }
        return false;
    }

    private static boolean isUsableTfFirearm(EntityMaid maid, ItemStack stack) {
        if (stack == null || stack.isEmpty() || !TfGunSupport.isTfFirearm(stack)) return false;
        return TfGunSupport.hasUsableAmmo(maid, stack);
    }

    private static boolean hasVisibleEnemy(ServerLevel level, EntityMaid maid,
                                           List<LivingEntity> enemies) {
        Vec3 maidEye = maid.getEyePosition();
        for (LivingEntity enemy : enemies) {
            if (hasLineOfSight(level, enemy, maidEye)) return true;
        }
        return false;
    }

    private static boolean hasReachableEnemy(EntityMaid maid, List<LivingEntity> enemies,
                                             CellGrid grid) {
        if (enemies.isEmpty()) return false;
        if (grid != null) return grid.enemyReachable(maid, enemies);
        double maxDistanceSqr = MELEE_FALLBACK_RANGE * MELEE_FALLBACK_RANGE;
        for (LivingEntity enemy : enemies) {
            if (maid.distanceToSqr(enemy) < maxDistanceSqr) return true;
        }
        return false;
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
        return stack.getItem() instanceof BowItem || stack.getItem() instanceof CrossbowItem;
    }

    private static List<LivingEntity> registeredEnemies(ServerLevel level, CommanderScope scope) {
        List<LivingEntity> enemies = new ArrayList<>();
        for (UUID id : scope.memberIds()) {
            Entity entity = level.getEntity(id);
            if (entity instanceof LivingEntity living
                    && living.isAlive() && !living.isRemoved()
                    && isEnemy(living)
                    && scope.contains(level, living)) {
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

    private static List<EnemyFeature> buildEnemyFeatures(List<LivingEntity> enemies,
                                                         Vec3 squadCentroid) {
        List<EnemyFeature> features = new ArrayList<>(enemies.size());
        for (LivingEntity enemy : enemies) {
            ResourceLocation id = ForgeRegistries.ENTITY_TYPES.getKey(enemy.getType());
            String typeId = id == null ? "unknown" : id.toString();
            AttributeInstance speed = enemy.getAttribute(Attributes.MOVEMENT_SPEED);
            double attackDamage = enemyAttackDamage(enemy);
            CommanderOutcomeStats.EnemyDamageStats observed =
                    CommanderOutcomeStats.INSTANCE.enemyDamageStatsFor(typeId);
            double meleeDamage = Math.max(Math.max(0.0, attackDamage), observed.max());
            double dx = enemy.getX() - squadCentroid.x;
            double dy = enemy.getY() - squadCentroid.y;
            double dz = enemy.getZ() - squadCentroid.z;
            Map<String, Double> weaponClassDamage =
                    CommanderOutcomeStats.INSTANCE.weaponClassDamageFor(typeId);
            features.add(new EnemyFeature(
                    enemy.getUUID(),
                    typeId,
                    isRangedType(id),
                    enemy.getMaxHealth(),
                    enemy.getHealth(),
                    speed == null ? 0.0 : speed.getValue(),
                    Math.sqrt(dx * dx + dy * dy + dz * dz),
                    weaponClassDamage,
                    attackDamage,
                    meleeDamage,
                    observed.mean(),
                    observed.max(),
                    observed.hits(),
                    enemy.position()));
        }
        return features;
    }

    /** ATTACK_DAMAGE attribute value, or -1 when the entity has no such attribute. */
    private static double enemyAttackDamage(LivingEntity enemy) {
        try {
            AttributeInstance attack = enemy.getAttribute(Attributes.ATTACK_DAMAGE);
            return attack == null ? -1.0 : attack.getValue();
        } catch (RuntimeException ignored) {
            return -1.0;
        }
    }

    /** Effective melee damage used by approach-risk cell features. */
    private static double enemyMeleeDamage(LivingEntity enemy) {
        String typeId;
        try {
            ResourceLocation id = ForgeRegistries.ENTITY_TYPES.getKey(enemy.getType());
            typeId = id == null ? "unknown" : id.toString();
        } catch (RuntimeException ignored) {
            typeId = "unknown";
        }
        CommanderOutcomeStats.EnemyDamageStats observed =
                CommanderOutcomeStats.INSTANCE.enemyDamageStatsFor(typeId);
        return Math.max(Math.max(0.0, enemyAttackDamage(enemy)), observed.max());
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

    static boolean isRangedEnemy(LivingEntity enemy) {
        return isRangedType(ForgeRegistries.ENTITY_TYPES.getKey(enemy.getType()));
    }

    /** True when no block collision blocks the straight path (見通し) to target. */
    static boolean hasLineOfSight(ServerLevel level, LivingEntity observer,
                                          Vec3 target) {
        BlockHitResult hit = level.clip(new ClipContext(
                observer.getEyePosition(), target,
                ClipContext.Block.COLLIDER, ClipContext.Fluid.NONE, observer));
        return hit.getType() == HitResult.Type.MISS;
    }

    /** One sampled arena cell. */
    private record Cell(int gridX, int gridZ, double centerX, double centerZ,
                        boolean walkable, double exposure, double rangedExposure,
                        double meleeThreat, double distEnemy, boolean losToTarget,
                        double approachRisk, boolean lethalRisk) {}

    /** Per-candidate 味方への誤射 summary. */
    private record FriendlyFire(double allyLineDistance, int alliesAtRisk) {}

    /**
     * Arena cell graph over a 3-block grid. Cell centers sit one block above
     * the arena floor, matching the arena's spawn Y. Paths are found with
     * Dijkstra on 4-neighbour walkable cells; edge cost is one cell width.
     */
    private record PointSample(boolean walkable, double exposure, double rangedExposure,
                               double meleeThreat, double distEnemy, boolean losToTarget,
                               double approachRisk, boolean lethalRisk) {}

    private static final class CellGrid {
        private final ServerLevel level;
        private final List<LivingEntity> enemies;
        private final int countX;
        private final int countZ;
        private final double originX;
        private final double originZ;
        private final double centerY;
        private final Cell[] cells;
        /** Lazily computed once per grid: one multi-source search for all candidates. */
        private EscapeRouteResult escapeRoutes;

        private CellGrid(ServerLevel level, List<LivingEntity> enemies,
                         int countX, int countZ, double originX,
                         double originZ, double centerY, Cell[] cells) {
            this.level = level;
            this.enemies = enemies;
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
                    PointSample sample = samplePoint(level, enemies, centerX, centerY, centerZ);
                    cells[gz * countX + gx] = new Cell(gx, gz, centerX, centerZ,
                            sample.walkable(), sample.exposure(), sample.rangedExposure(),
                            sample.meleeThreat(), sample.distEnemy(), sample.losToTarget(),
                            sample.approachRisk(), sample.lethalRisk());
                }
            }
            return new CellGrid(level, enemies, countX, countZ, originX, originZ,
                    centerY, cells);
        }

        /** Sample walkability, exposure, threat and ally-risk at one exact point. */
        private static PointSample samplePoint(ServerLevel level, List<LivingEntity> enemies,
                                               double x, double y, double z) {
            boolean walkable = isWalkable(level, x, y, z);
            double exposure = 0.0;
            double rangedExposure = 0.0;
            double meleeThreat = -1.0;
            double distEnemy = -1.0;
            boolean losToTarget = false;
            double approachRisk = 0.0;
            boolean lethalRisk = false;
            if (walkable) {
                Vec3 cellCenter = new Vec3(x, y, z);
                int visible = 0;
                int rangedTotal = 0;
                int visibleRanged = 0;
                double nearest = INF;
                double nearestMelee = INF;
                for (LivingEntity enemy : enemies) {
                    boolean visibleFromEnemy = hasLineOfSight(level, enemy, cellCenter);
                    double distance = Math.sqrt(enemy.distanceToSqr(cellCenter));
                    if (visibleFromEnemy) visible++;
                    nearest = Math.min(nearest, distance);
                    if (isRangedEnemy(enemy)) {
                        rangedTotal++;
                        if (visibleFromEnemy) visibleRanged++;
                    } else {
                        nearestMelee = Math.min(nearestMelee, distance);
                    }
                    double enemyDamage = enemyMeleeDamage(enemy);
                    if (enemyDamage > 0.0) {
                        approachRisk = Math.max(approachRisk,
                                enemyDamage / Math.max(1.0, distance));
                        if (enemyDamage >= 20.0 && distance <= 6.0) {
                            lethalRisk = true;
                        }
                    }
                }
                if (!enemies.isEmpty()) {
                    exposure = visible / (double) enemies.size();
                }
                if (rangedTotal > 0) {
                    rangedExposure = visibleRanged / (double) rangedTotal;
                }
                // Nearest melee enemy distance in blocks; -1 when none.
                meleeThreat = nearestMelee == INF ? -1.0 : nearestMelee;
                losToTarget = visible > 0;
                distEnemy = nearest == INF ? -1.0 : nearest;
            }
            return new PointSample(walkable, exposure, rangedExposure, meleeThreat,
                    distEnemy, losToTarget, approachRisk, lethalRisk);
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
                        c.walkable(), c.exposure(), c.rangedExposure(),
                        c.meleeThreat(), c.distEnemy(), c.losToTarget()));
            }
            return List.copyOf(out);
        }

        private boolean isEdge(Cell cell) {
            return isEdgeCell(cell.gridX(), cell.gridZ(), countX, countZ);
        }

        /**
         * Destination reachability filter: a destination already inside a
         * walkable non-edge cell reachable from the maid's start cell is kept.
         * Any other destination (non-walkable cell, unreachable cell, arena
         * edge-ring cell, or outside the arena box) snaps to the nearest
         * reachable walkable non-edge cell center. When no such cell exists
         * the original destination is kept and counted/logged. Edge cells
         * remain present in the feature grid and visualization.
         */
        private Vec3 snapDestination(EntityMaid maid, String source, Vec3 destination) {
            Cell start = startCell(maid);
            if (start == null) {
                long count = KEPT_UNREACHABLE_DESTINATIONS.incrementAndGet();
                MaidMind.LOGGER.warn(
                        "[CommanderFeatures] destination snap skipped (no start cell) source={} maid={} dest=({},{},{}) keptUnreachable={}",
                        source, maid.getUUID(), destination.x, destination.y, destination.z, count);
                return destination;
            }
            boolean[] reachable = reachableFrom(start);
            Cell current = cellAt(destination.x, destination.z);
            boolean edgeSource = current != null && isEdge(current);
            if (current != null && !edgeSource && current.walkable() && reachable[index(current)]) {
                return destination;
            }
            Cell best = null;
            double bestDistance = INF;
            for (Cell cell : cells) {
                if (isEdge(cell) || !cell.walkable() || !reachable[index(cell)]) continue;
                double dx = cell.centerX() - destination.x;
                double dz = cell.centerZ() - destination.z;
                double distance = dx * dx + dz * dz;
                if (distance < bestDistance) {
                    bestDistance = distance;
                    best = cell;
                }
            }
            if (best == null) {
                long count = KEPT_UNREACHABLE_DESTINATIONS.incrementAndGet();
                MaidMind.LOGGER.warn(
                        "[CommanderFeatures] no reachable non-edge cell for destination, keeping original source={} maid={} dest=({},{},{}) edgeSource={} keptUnreachable={}",
                        source, maid.getUUID(), destination.x, destination.y, destination.z,
                        edgeSource, count);
                return destination;
            }
            Vec3 snapped = new Vec3(best.centerX(), centerY, best.centerZ());
            long count = SNAPPED_DESTINATIONS.incrementAndGet();
            long edgeCount = edgeSource ? EDGE_SNAPPED_DESTINATIONS.incrementAndGet() : 0L;
            if (edgeSource) {
                MaidMind.LOGGER.debug(
                        "[CommanderFeatures] edge destination snapped source={} maid={} from=({},{},{}) to=({},{},{}) snapped={} edgeSnapped={}",
                        source, maid.getUUID(), destination.x, destination.y, destination.z,
                        snapped.x, snapped.y, snapped.z, count, edgeCount);
            } else {
                MaidMind.LOGGER.debug(
                        "[CommanderFeatures] destination snapped source={} maid={} from=({},{},{}) to=({},{},{}) snapped={}",
                        source, maid.getUUID(), destination.x, destination.y, destination.z,
                        snapped.x, snapped.y, snapped.z, count);
            }
            return snapped;
        }

        /**
         * Nearest reachable walkable non-edge cell center to {@code desired}
         * that has unobstructed line of sight to {@code enemy}; when no cell
         * can see the enemy, use the normal edge/reachability snap of
         * {@code desired}.
         */
        private Vec3 stallRepositionDestination(EntityMaid maid, LivingEntity enemy,
                                                Vec3 desired) {
            if (enemy == null) return snapDestination(maid, "stall-break", desired);
            Cell start = startCell(maid);
            if (start == null) return snapDestination(maid, "stall-break", desired);
            boolean[] reachable = reachableFrom(start);
            Cell best = null;
            double bestDistance = INF;
            for (Cell cell : cells) {
                if (isEdge(cell) || !cell.walkable() || !reachable[index(cell)]) continue;
                Vec3 cellCenter = new Vec3(cell.centerX(), centerY, cell.centerZ());
                if (!hasLineOfSight(level, enemy, cellCenter)) continue;
                double dx = cell.centerX() - desired.x;
                double dz = cell.centerZ() - desired.z;
                double distance = dx * dx + dz * dz;
                if (distance < bestDistance) {
                    bestDistance = distance;
                    best = cell;
                }
            }
            if (best != null) {
                return new Vec3(best.centerX(), centerY, best.centerZ());
            }
            return snapDestination(maid, "stall-break", desired);
        }

        /** 4x4 region summary over the arena cell grid for transformer tokens. */
        private List<SpatialRegion> spatialRegions(List<EntityMaid> maids,
                                                   List<LivingEntity> enemies) {
            List<SpatialRegion> regions = new ArrayList<>(16);
            for (int rz = 0; rz < 4; rz++) {
                for (int rx = 0; rx < 4; rx++) {
                    int gx0 = rx * countX / 4;
                    int gx1 = Math.max(gx0 + 1, (rx + 1) * countX / 4);
                    int gz0 = rz * countZ / 4;
                    int gz1 = Math.max(gz0 + 1, (rz + 1) * countZ / 4);
                    int total = 0;
                    int walkable = 0;
                    int cover = 0;
                    double exposureSum = 0.0;
                    double exposureMax = 0.0;
                    double approachRiskMax = 0.0;
                    double posSumX = 0.0;
                    double posSumZ = 0.0;
                    for (int gz = gz0; gz < gz1 && gz < countZ; gz++) {
                        for (int gx = gx0; gx < gx1 && gx < countX; gx++) {
                            Cell cell = cells[gz * countX + gx];
                            total++;
                            posSumX += cell.centerX();
                            posSumZ += cell.centerZ();
                            if (!cell.walkable()) continue;
                            walkable++;
                            if (cell.rangedExposure() <= 0.0) cover++;
                            exposureSum += cell.rangedExposure();
                            exposureMax = Math.max(exposureMax, cell.rangedExposure());
                            approachRiskMax = Math.max(approachRiskMax, cell.approachRisk());
                        }
                    }
                    int enemyCount = 0;
                    for (LivingEntity enemy : enemies) {
                        Cell cell = cellAt(enemy.getX(), enemy.getZ());
                        if (cell == null) continue;
                        if (cell.gridX() >= gx0 && cell.gridX() < gx1
                                && cell.gridZ() >= gz0 && cell.gridZ() < gz1) enemyCount++;
                    }
                    int allyCount = 0;
                    for (EntityMaid maid : maids) {
                        Cell cell = cellAt(maid.getX(), maid.getZ());
                        if (cell == null) continue;
                        if (cell.gridX() >= gx0 && cell.gridX() < gx1
                                && cell.gridZ() >= gz0 && cell.gridZ() < gz1) allyCount++;
                    }
                    Vec3 pos = total == 0 ? new Vec3(centerY, centerY, originZ)
                            : new Vec3(posSumX / total, centerY, posSumZ / total);
                    regions.add(new SpatialRegion(pos,
                            total == 0 ? 0.0 : walkable / (double) total,
                            total == 0 ? 0.0 : cover / (double) total,
                            walkable == 0 ? 0.0 : exposureSum / walkable,
                            exposureMax,
                            Math.min(1.0, enemyCount / 8.0),
                            Math.min(1.0, allyCount / 3.0),
                            approachRiskMax));
                }
            }
            return regions;
        }

        /**
         * Up to 48 reachable non-edge candidate cells sampled around the squad
         * target enemy (12 directions at 12 blocks so the rule teacher's firing
         * ring is exactly represented), low-exposure cover cells, the squad
         * centroid rally cells, the maids (current cell plus 8 directions at 10
         * blocks for retreat), other enemies, and finally lowest-exposure cover
         * cells. Deterministic insertion order; input enemies must be sorted by
         * distance to the squad centroid then UUID (target first).
         */
        private List<TransformerCandidate> transformerCandidates(List<EntityMaid> maids,
                                                                 List<LivingEntity> enemies) {
            boolean[] reachable = new boolean[cells.length];
            for (EntityMaid maid : maids) {
                Cell start = startCell(maid);
                if (start == null) continue;
                boolean[] one = reachableFrom(start);
                for (int i = 0; i < one.length; i++) reachable[i] |= one[i];
            }
            LinkedHashSet<Integer> chosen = new LinkedHashSet<>();
            Vec3 centroid = squadCentroid(maids);
            if (!enemies.isEmpty()) {
                LivingEntity target = enemies.get(0);
                addNearestCandidate(chosen, reachable, target.getX(), target.getZ());
                for (int d = 0; d < 12; d++) {
                    double angle = Math.PI * 2.0 * d / 12.0;
                    addNearestCandidate(chosen, reachable,
                            target.getX() + Math.cos(angle) * 12.0,
                            target.getZ() + Math.sin(angle) * 12.0);
                }
            }
            // Top low-ranged-exposure cover cells near the squad centroid.
            List<Cell> coverCells = new ArrayList<>();
            for (int i = 0; i < cells.length; i++) {
                Cell cell = cells[i];
                if (isEdge(cell) || !cell.walkable() || !reachable[i]) continue;
                coverCells.add(cell);
            }
            coverCells.sort(java.util.Comparator
                    .comparingDouble((Cell c) -> c.rangedExposure())
                    .thenComparingDouble(c -> {
                        double dx = c.centerX() - centroid.x;
                        double dz = c.centerZ() - centroid.z;
                        return dx * dx + dz * dz;
                    }));
            for (int i = 0; i < coverCells.size() && i < 4; i++) {
                chosen.add(index(coverCells.get(i)));
            }
            // Rally centroid cells: teacher rally destinations are 2-block ring
            // points around the centroid.
            addNearestCandidate(chosen, reachable, centroid.x, centroid.z);
            for (int d = 0; d < 4; d++) {
                double angle = Math.PI * 2.0 * d / 4.0;
                addNearestCandidate(chosen, reachable,
                        centroid.x + Math.cos(angle) * 2.0,
                        centroid.z + Math.sin(angle) * 2.0);
            }
            // Around each maid: current cell and 8 directions at 10 blocks.
            for (EntityMaid maid : maids) {
                addNearestCandidate(chosen, reachable, maid.getX(), maid.getZ());
                for (int d = 0; d < 8; d++) {
                    double angle = Math.PI * 2.0 * d / 8.0;
                    addNearestCandidate(chosen, reachable,
                            maid.getX() + Math.cos(angle) * 10.0,
                            maid.getZ() + Math.sin(angle) * 10.0);
                }
            }
            // Other enemies: nearest reachable non-edge cell.
            for (int i = 1; i < enemies.size() && chosen.size() < 48; i++) {
                LivingEntity enemy = enemies.get(i);
                addNearestCandidate(chosen, reachable, enemy.getX(), enemy.getZ());
            }
            // Fill remaining slots with lowest-exposure cover cells.
            for (Cell cell : coverCells) {
                if (chosen.size() >= 48) break;
                chosen.add(index(cell));
            }
            List<TransformerCandidate> out = new ArrayList<>(chosen.size());
            EscapeRouteResult escape = escapeRoutes();
            LivingEntity aimTarget = enemies.isEmpty() ? null : enemies.get(0);
            WeaponProfile profile = maids.isEmpty() ? WeaponProfile.SINGLE
                    : heldWeaponProfile(maids.get(0));
            EntityMaid shooter = maids.isEmpty() ? null : maids.get(0);
            for (int cellIndex : chosen) {
                Cell cell = cells[cellIndex];
                boolean escapeExists = escape.exists(cellIndex);
                double escapeTime = escape.ticks(cellIndex);
                double escapeExposure = escape.exposure(cellIndex);
                FriendlyFire risk = shooter == null
                        ? new FriendlyFire(-1.0, 0)
                        : friendlyFireRisk(cell, maids, shooter, aimTarget, profile);
                out.add(new TransformerCandidate(
                        new Vec3(cell.centerX(), centerY, cell.centerZ()),
                        cell.walkable(), cell.exposure(), cell.rangedExposure(),
                        cell.meleeThreat(), cell.distEnemy(),
                        escapeExists, escapeTime, escapeExposure, exitCount(cell),
                        risk.allyLineDistance(), risk.alliesAtRisk(), cell.losToTarget(),
                        cell.approachRisk(), cell.lethalRisk()));
            }
            return out;
        }

        private void addNearestCandidate(LinkedHashSet<Integer> chosen, boolean[] reachable,
                                         double x, double z) {
            if (chosen.size() >= 48) return;
            Cell best = null;
            double bestDistance = INF;
            for (int i = 0; i < cells.length; i++) {
                Cell cell = cells[i];
                if (isEdge(cell) || !cell.walkable() || !reachable[i]
                        || chosen.contains(i)) continue;
                double dx = cell.centerX() - x;
                double dz = cell.centerZ() - z;
                double distance = dx * dx + dz * dz;
                if (distance < bestDistance) {
                    bestDistance = distance;
                    best = cell;
                }
            }
            if (best != null) chosen.add(index(best));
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

        private Cell startCell(EntityMaid maid) {
            Cell current = cellAt(maid.getX(), maid.getZ());
            return current != null && current.walkable()
                    ? current
                    : nearestWalkable(maid.getX(), maid.getZ());
        }

        /** Walkable cells reachable from start over 4-neighbour edges. */
        private boolean[] reachableFrom(Cell start) {
            boolean[] reachable = new boolean[cells.length];
            if (start == null) return reachable;
            java.util.ArrayDeque<Integer> queue = new java.util.ArrayDeque<>();
            int startIndex = index(start);
            reachable[startIndex] = true;
            queue.add(startIndex);
            while (!queue.isEmpty()) {
                Cell cell = cells[queue.poll()];
                for (int[] offset : ORTHOGONAL) {
                    int nx = cell.gridX() + offset[0];
                    int nz = cell.gridZ() + offset[1];
                    if (nx < 0 || nx >= countX || nz < 0 || nz >= countZ) continue;
                    int neighborIndex = nz * countX + nx;
                    if (reachable[neighborIndex] || !cells[neighborIndex].walkable()) continue;
                    reachable[neighborIndex] = true;
                    queue.add(neighborIndex);
                }
            }
            return reachable;
        }

        /** True when an enemy's cell is reachable from the maid's cell. */
        boolean enemyReachable(EntityMaid maid, List<LivingEntity> enemies) {
            Cell start = startCell(maid);
            if (start == null) return false;
            boolean[] reachable = reachableFrom(start);
            for (LivingEntity enemy : enemies) {
                Cell enemyCell = cellAt(enemy.getX(), enemy.getZ());
                if (enemyCell != null && reachable[index(enemyCell)]) return true;
            }
            return false;
        }

        /**
         * Guard post precondition in arena scope: the maid's current (post)
         * cell must be walkable and reachable from her start cell.
         */
        boolean postReachable(EntityMaid maid) {
            Cell start = startCell(maid);
            Cell current = cellAt(maid.getX(), maid.getZ());
            if (start == null || current == null || !current.walkable()) return false;
            return reachableFrom(start)[index(current)];
        }

        private List<PathCandidate> candidatesFor(EntityMaid maid, List<EntityMaid> maids,
                                                  LivingEntity aimTarget,
                                                  WeaponProfile profile) {
            return candidatesFor(maid, maids, aimTarget, profile, false);
        }

        private List<PathCandidate> candidatesFor(EntityMaid maid, List<EntityMaid> maids,
                                                  LivingEntity aimTarget,
                                                  WeaponProfile profile,
                                                  boolean adaptiveCellRefinement) {
            Cell start = startCell(maid);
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

            List<Cell> refined = new ArrayList<>();
            if (adaptiveCellRefinement) {
                boolean[] reachable = reachableFrom(start);
                for (Cell target : targets) {
                    boolean boundary = reachable[index(target)]
                            && hasExposureBoundary(target);
                    for (int[] offset : AdaptiveCellRefinement.refinementOffsets(
                            true, boundary, targets.size(), refined.size())) {
                        double fineX = target.centerX() + offset[0];
                        double fineZ = target.centerZ() + offset[1];
                        PointSample sample = samplePoint(level, enemies, fineX, centerY, fineZ);
                        if (!sample.walkable()) continue;
                        refined.add(new Cell(target.gridX(), target.gridZ(),
                                fineX, fineZ, true, sample.exposure(),
                                sample.rangedExposure(), sample.meleeThreat(),
                                sample.distEnemy(), sample.losToTarget(),
                                sample.approachRisk(), sample.lethalRisk()));
                    }
                }
            }
            CANDIDATE_CALLS.incrementAndGet();
            COARSE_CANDIDATE_TOTAL.addAndGet(targets.size());
            REFINED_CANDIDATE_TOTAL.addAndGet(refined.size());
            long finalCount = targets.size() + refined.size();
            MAX_CANDIDATES_PER_CALL.accumulateAndGet(finalCount,
                    (a, b) -> Math.max(a, b));

            List<Cell> allTargets = new ArrayList<>(targets);
            allTargets.addAll(refined);
            DijkstraResult shortest = dijkstra(start);
            HiddenDijkstraResult hidden = dijkstraHidden(start);
            EscapeRouteResult escape = escapeRoutes();
            List<PathCandidate> candidates = new ArrayList<>(allTargets.size());
            for (Cell target : allTargets) {
                FriendlyFire risk = friendlyFireRisk(target, maids, maid, aimTarget, profile);
                candidates.add(shortest.toCandidate(target, hidden, escape, profile, risk));
            }
            return candidates;
        }

        /**
         * True when any of the 8 coarse neighbours differs in exposure or
         * rangedExposure by at least REFINEMENT_BOUNDARY_EPSILON, i.e. the cell
         * lies on an occlusion boundary worth subdividing.
         */
        private boolean hasExposureBoundary(Cell cell) {
            for (int dz = -1; dz <= 1; dz++) {
                for (int dx = -1; dx <= 1; dx++) {
                    if (dx == 0 && dz == 0) continue;
                    int nx = cell.gridX() + dx;
                    int nz = cell.gridZ() + dz;
                    if (nx < 0 || nx >= countX || nz < 0 || nz >= countZ) continue;
                    Cell neighbor = cells[nz * countX + nx];
                    if (AdaptiveCellRefinement.exposureDiffers(
                            cell.exposure(), cell.rangedExposure(),
                            neighbor.exposure(), neighbor.rangedExposure())) {
                        return true;
                    }
                }
            }
            return false;
        }

        /**
         * 味方への誤射 material for shooting from this cell. Ally line
         * distance uses the clamped 3D point-to-segment distance, so an ally
         * behind the shooter is not counted on the infinite line. Spread uses
         * an angle-only cone around the cell -> target direction (no range or
         * obstruction model); area uses distance from the target position.
         */
        private FriendlyFire friendlyFireRisk(Cell cell, List<EntityMaid> maids,
                                              EntityMaid shooter, LivingEntity aimTarget,
                                              WeaponProfile profile) {
            if (aimTarget == null) return new FriendlyFire(-1.0, 0);
            Vec3 shotOrigin = new Vec3(cell.centerX(), centerY, cell.centerZ());
            Vec3 targetPos = aimTarget.position();
            Vec3 shotDirection = targetPos.subtract(shotOrigin);
            double minAllyDistance = INF;
            int alliesAtRisk = 0;
            for (EntityMaid ally : maids) {
                if (ally.getUUID().equals(shooter.getUUID())) continue;
                Vec3 allyPos = ally.position();
                minAllyDistance = Math.min(minAllyDistance,
                        pointToSegmentDistance(allyPos, shotOrigin, targetPos));
                if (profile.kind() == WeaponKind.AREA) {
                    if (allyPos.distanceTo(targetPos) <= profile.radius()) alliesAtRisk++;
                } else if (profile.kind() == WeaponKind.SPREAD) {
                    Vec3 toAlly = allyPos.subtract(shotOrigin);
                    double allyLengthSqr = toAlly.lengthSqr();
                    double targetLengthSqr = shotDirection.lengthSqr();
                    if (allyLengthSqr < 1e-9 || targetLengthSqr < 1e-9) {
                        alliesAtRisk++;
                        continue;
                    }
                    double cosine = toAlly.dot(shotDirection)
                            / Math.sqrt(allyLengthSqr * targetLengthSqr);
                    cosine = Math.max(-1.0, Math.min(1.0, cosine));
                    double angle = Math.toDegrees(Math.acos(cosine));
                    if (angle <= SPREAD_CONE_HALF_ANGLE_DEGREES) alliesAtRisk++;
                }
            }
            double allyLineDistance = minAllyDistance == INF ? -1.0 : minAllyDistance;
            return new FriendlyFire(allyLineDistance, alliesAtRisk);
        }

        private static double pointToSegmentDistance(Vec3 point, Vec3 start, Vec3 end) {
            Vec3 segment = end.subtract(start);
            double lengthSqr = segment.lengthSqr();
            double t = lengthSqr < 1e-9 ? 0.0
                    : point.subtract(start).dot(segment) / lengthSqr;
            t = Math.max(0.0, Math.min(1.0, t));
            return point.distanceTo(start.add(segment.scale(t)));
        }

        private EscapeRouteResult escapeRoutes() {
            if (escapeRoutes == null) escapeRoutes = computeEscapeRoutes();
            return escapeRoutes;
        }

        /**
         * Multi-source reverse Dijkstra for 逃げ道 search. Sources are all
         * walkable cells with {@code rangedExposure == 0}; if none exists, all
         * walkable cells sharing the lowest available ranged 見られ度. Each step
         * has the same hidden-path cost as {@link #dijkstraHidden}: transit
         * ticks * (0.05 + rangedExposure of the entered cell). Running the
         * search backwards from the sources gives every cell's minimum-見られ度
         * route to a hidden (or least-exposed) destination in one pass.
         */
        private EscapeRouteResult computeEscapeRoutes() {
            double[] cost = new double[cells.length];
            double[] ticks = new double[cells.length];
            double[] exposure = new double[cells.length];
            java.util.Arrays.fill(cost, INF);
            java.util.Arrays.fill(ticks, 0.0);
            java.util.Arrays.fill(exposure, 0.0);

            double minRangedExposure = INF;
            for (Cell cell : cells) {
                if (cell.walkable()) {
                    minRangedExposure = Math.min(minRangedExposure, cell.rangedExposure());
                }
            }
            PriorityQueue<EscapeNode> queue = new PriorityQueue<>();
            if (minRangedExposure != INF) {
                for (int i = 0; i < cells.length; i++) {
                    Cell cell = cells[i];
                    if (!cell.walkable()) continue;
                    if (cell.rangedExposure() == minRangedExposure) {
                        cost[i] = 0.0;
                        queue.add(new EscapeNode(i, 0.0, 0.0));
                    }
                }
            }

            boolean[] settled = new boolean[cells.length];
            while (!queue.isEmpty()) {
                EscapeNode node = queue.poll();
                if (settled[node.index()]) continue;
                settled[node.index()] = true;
                Cell cell = cells[node.index()];
                // Forward step is neighbour -> cell, entering cell.
                double edgeCost = TRANSIT_TICKS
                        * (HIDDEN_PATH_BASE_COST + cell.rangedExposure());
                double nextCost = cost[node.index()] + edgeCost;
                double nextTicks = ticks[node.index()] + TRANSIT_TICKS;
                double nextExposure = exposure[node.index()]
                        + cell.rangedExposure() * TRANSIT_TICKS;
                for (int[] offset : ORTHOGONAL) {
                    int nx = cell.gridX() + offset[0];
                    int nz = cell.gridZ() + offset[1];
                    if (nx < 0 || nx >= countX || nz < 0 || nz >= countZ) continue;
                    int neighborIndex = nz * countX + nx;
                    if (!cells[neighborIndex].walkable() || settled[neighborIndex]) continue;
                    boolean better = nextCost < cost[neighborIndex]
                            || (nextCost == cost[neighborIndex]
                                    && nextTicks < ticks[neighborIndex]);
                    if (better) {
                        cost[neighborIndex] = nextCost;
                        ticks[neighborIndex] = nextTicks;
                        exposure[neighborIndex] = nextExposure;
                        queue.add(new EscapeNode(neighborIndex, nextCost, nextTicks));
                    }
                }
            }
            return new EscapeRouteResult(cost, ticks, exposure);
        }

        /** Number of walkable orthogonal neighbour cells (0-4). */
        private int exitCount(Cell cell) {
            int exits = 0;
            for (int[] offset : ORTHOGONAL) {
                int nx = cell.gridX() + offset[0];
                int nz = cell.gridZ() + offset[1];
                if (nx < 0 || nx >= countX || nz < 0 || nz >= countZ) continue;
                if (cells[nz * countX + nx].walkable()) exits++;
            }
            return exits;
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

        /**
         * Minimum-見られ度 path search: edge cost is
         * transitTicks * (0.05 + rangedExposure of the entered cell), so a
         * hidden detour is preferred while shorter hidden routes still win.
         */
        private HiddenDijkstraResult dijkstraHidden(Cell start) {
            double[] cost = new double[cells.length];
            int[] previous = new int[cells.length];
            java.util.Arrays.fill(cost, INF);
            java.util.Arrays.fill(previous, -1);
            double transitTicks = CELL_SIZE / MAID_SPEED_BLOCKS_PER_TICK;

            int startIndex = index(start);
            cost[startIndex] = 0.0;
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
                    double edgeCost = transitTicks
                            * (HIDDEN_PATH_BASE_COST + neighbor.rangedExposure());
                    double nextCost = cost[node.index()] + edgeCost;
                    if (nextCost < cost[neighborIndex]) {
                        cost[neighborIndex] = nextCost;
                        previous[neighborIndex] = node.index();
                        queue.add(new Node(neighborIndex, nextCost));
                    }
                }
            }
            return new HiddenDijkstraResult(cost, previous);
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

        private record EscapeNode(int index, double cost, double ticks)
                implements Comparable<EscapeNode> {
            @Override
            public int compareTo(EscapeNode other) {
                int byCost = Double.compare(cost, other.cost);
                if (byCost != 0) return byCost;
                int byTicks = Double.compare(ticks, other.ticks);
                return byTicks != 0 ? byTicks : Integer.compare(index, other.index);
            }
        }

        private final class EscapeRouteResult {
            private final double[] cost;
            private final double[] ticks;
            private final double[] exposure;

            private EscapeRouteResult(double[] cost, double[] ticks, double[] exposure) {
                this.cost = cost;
                this.ticks = ticks;
                this.exposure = exposure;
            }

            private boolean exists(int cellIndex) {
                return cost[cellIndex] != INF;
            }

            private double ticks(int cellIndex) {
                return exists(cellIndex) ? ticks[cellIndex] : 0.0;
            }

            private double exposure(int cellIndex) {
                return exists(cellIndex) ? exposure[cellIndex] : 0.0;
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

            private PathCandidate toCandidate(Cell target, HiddenDijkstraResult hidden,
                                              EscapeRouteResult escape,
                                              WeaponProfile profile, FriendlyFire risk) {
                int targetIndex = index(target);
                int exits = exitCount(target);
                boolean escapeExists = escape.exists(targetIndex);
                double escapeTime = escape.ticks(targetIndex);
                double escapeExposure = escape.exposure(targetIndex);
                double targetDistance = distance[targetIndex];
                String weaponKind = profile.kind().jsonName();
                if (targetDistance == INF || isEdge(target)) {
                    return new PathCandidate(target.gridX(), target.gridZ(),
                            target.centerX(), target.centerZ(), false,
                            0.0, 0.0, 0.0, target.exposure(),
                            target.rangedExposure(), target.meleeThreat(),
                            target.distEnemy(), target.losToTarget(),
                            0.0, 0.0, 0.0,
                            escapeExists, escapeTime, escapeExposure, exits,
                            weaponKind, risk.allyLineDistance(), risk.alliesAtRisk(),
                            target.approachRisk(), target.lethalRisk());
                }

                List<Cell> path = reconstruct(targetIndex);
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

                double hiddenTime = 0.0;
                double hiddenExposure = 0.0;
                double hiddenMaxRun = 0.0;
                List<Cell> hiddenPath = hidden.reconstruct(targetIndex);
                if (hiddenPath != null) {
                    hiddenTime = Math.max(0, hiddenPath.size() - 1) * transitTicks;
                    double hiddenRun = 0.0;
                    for (Cell cell : hiddenPath) {
                        hiddenExposure += cell.rangedExposure() * transitTicks;
                        if (cell.rangedExposure() > 0.0) {
                            hiddenRun += transitTicks;
                            hiddenMaxRun = Math.max(hiddenMaxRun, hiddenRun);
                        } else {
                            hiddenRun = 0.0;
                        }
                    }
                }
                return new PathCandidate(target.gridX(), target.gridZ(),
                        target.centerX(), target.centerZ(), true,
                        targetDistance / MAID_SPEED_BLOCKS_PER_TICK,
                        pathExposure, maxExposedRun,
                        target.exposure(), target.rangedExposure(), target.meleeThreat(),
                        target.distEnemy(), target.losToTarget(),
                        hiddenTime, hiddenExposure, hiddenMaxRun,
                        escapeExists, escapeTime, escapeExposure, exits,
                        weaponKind, risk.allyLineDistance(), risk.alliesAtRisk(),
                        target.approachRisk(), target.lethalRisk());
            }

            private List<Cell> reconstruct(int targetIndex) {
                List<Cell> path = new ArrayList<>();
                for (int cursor = targetIndex; cursor >= 0; cursor = previous[cursor]) {
                    path.add(cells[cursor]);
                }
                return path;
            }
        }

        private final class HiddenDijkstraResult {
            private final double[] cost;
            private final int[] previous;

            private HiddenDijkstraResult(double[] cost, int[] previous) {
                this.cost = cost;
                this.previous = previous;
            }

            private List<Cell> reconstruct(int targetIndex) {
                if (cost[targetIndex] == INF) return null;
                List<Cell> path = new ArrayList<>();
                for (int cursor = targetIndex; cursor >= 0; cursor = previous[cursor]) {
                    path.add(cells[cursor]);
                }
                return path;
            }
        }
    }
}
