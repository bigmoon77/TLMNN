package com.bigmoon77.maidmind.commander;

import com.github.tartaricacid.touhoulittlemaid.entity.passive.EntityMaid;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.world.effect.MobEffect;
import net.minecraft.world.effect.MobEffectInstance;
import net.minecraft.world.effect.MobEffects;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.entity.ai.attributes.Attributes;
import net.minecraft.world.entity.monster.Enemy;
import net.minecraft.world.item.ArrowItem;
import net.minecraft.world.item.AxeItem;
import net.minecraft.world.item.BowItem;
import net.minecraft.world.item.CrossbowItem;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.item.SwordItem;
import net.minecraft.world.item.TridentItem;
import net.minecraft.world.phys.Vec3;
import net.minecraftforge.registries.ForgeRegistries;

import java.util.List;
import java.util.UUID;

/**
 * Fixed-size, roughly 0-1 normalized feature vector shared by NN2 trajectory
 * recording/export (see {@code tools/commander/export_dataset.py}) and
 * {@link NeuralCommander2} inference.
 *
 * <p>Layout (schema {@code commander_nn2_v3}, 85 values). Indices 0-21 keep
 * the original v1 judgment-material block; indices 22-81 hold the maid
 * status block; indices 82-84 hold the squad slot / ring angle block:</p>
 * <ol start="0">
 *   <li>{@code health_ratio}: health / maxHealth (legacy rows without maxHealth use 20)</li>
 *   <li>{@code mask_melee}</li>
 *   <li>{@code mask_ranged}</li>
 *   <li>{@code mask_defend}</li>
 *   <li>{@code mask_heal}</li>
 *   <li>{@code mask_guard}</li>
 *   <li>{@code current_ranged_exposure}: rangedExposure of the candidate cell nearest the maid</li>
 *   <li>{@code current_melee_threat}: closeness of nearest melee enemy, 1 - dist/32 (-1 = none = 0)</li>
 *   <li>{@code best_min_exposure}: minimum rangedExposure over reachable candidates</li>
 *   <li>{@code best_max_escape}: max 1 / (1 + escapeTime/40 + escapeExposure/10) over candidates with an escape route</li>
 *   <li>{@code best_ally_line_distance}: max allyLineDistance/32 over candidates (-1/no ally = 1 safe)</li>
 *   <li>{@code enemy_count}: enemy count / 8</li>
 *   <li>{@code nearest_enemy_dist}: nearest enemy distance from the current candidate cell / 32</li>
 *   <li>{@code enemy_ranged_present}: any enemy is ranged-capable</li>
 *   <li>{@code enemy_weapon_normal}: target enemy historical normal-class damage / 24 (-1 = 0)</li>
 *   <li>{@code enemy_weapon_beam}: target enemy historical beam-class damage / 24 (-1 = 0)</li>
 *   <li>{@code team_size}: registered squad size / 8</li>
 *   <li>{@code team_mean_health}: squad mean health ratio</li>
 *   <li>{@code team_melee_fraction}: fraction of squad with a valid melee mask</li>
 *   <li>{@code team_ranged_fraction}: fraction of squad with a valid ranged mask</li>
 *   <li>{@code own_rel_x}: own offset from squad centroid on X mapped from [-32,32] to [0,1]</li>
 *   <li>{@code own_rel_z}: own offset from squad centroid on Z mapped from [-32,32] to [0,1]</li>
 *   <li>{@code health_abs}: absolute health / 40</li>
 *   <li>{@code armor_value}: armor value / 30</li>
 *   <li>{@code armor_toughness}: armor toughness attribute / 20</li>
 *   <li>{@code weapon_melee}: held main-hand weapon is a melee weapon</li>
 *   <li>{@code weapon_normal}: held main-hand firearm is normal (non-beam/non-spread/non-area)</li>
 *   <li>{@code weapon_beam}: held main-hand firearm is beam-class</li>
 *   <li>{@code weapon_spread}: held main-hand firearm is spread/shotgun-class</li>
 *   <li>{@code weapon_area}: held main-hand weapon is area/explosive</li>
 *   <li>{@code weapon_bow}: held main-hand weapon is a bow/crossbow</li>
 *   <li>{@code damage_class_normal}: held weapon damage class normal</li>
 *   <li>{@code damage_class_beam}: held weapon damage class beam</li>
 *   <li>{@code damage_class_explosive}: held weapon damage class explosive</li>
 *   <li>{@code damage_class_other}: held weapon damage class other/unclassified</li>
 *   <li>{@code shield_held}: vanilla shield in main hand or off hand</li>
 *   <li>{@code bandage_count}: recognized ResurrectTF bandage item count / 16</li>
 *   <li>{@code food_count}: edible item count / 16</li>
 *   <li>{@code beam_ammo_count}: resurrecttf:boxenergy count / 128</li>
 *   <li>{@code normal_ammo_count}: other ResurrectTF box ammo + arrows count / 128</li>
 *   <li>{@code burning_present}: remainingFireTicks &gt; 0</li>
 *   <li>{@code burning_duration}: remainingFireTicks / 200</li>
 *   <li>{@code poison_present} / <li>{@code poison_duration}</li>
 *   <li>{@code wither_present} / <li>{@code wither_duration}</li>
 *   <li>{@code slowness_present} / <li>{@code slowness_duration}</li>
 *   <li>{@code speed_present} / <li>{@code speed_duration}</li>
 *   <li>{@code regen_present} / <li>{@code regen_duration}</li>
 *   <li>{@code absorption_present} / <li>{@code absorption_duration}</li>
 *   <li>{@code weakness_present} / <li>{@code weakness_duration}</li>
 *   <li>{@code strength_present} / <li>{@code strength_duration}</li>
 *   <li>{@code on_ground}</li>
 *   <li>{@code in_water}</li>
 *   <li>{@code falling}: fallDistance &gt; 0</li>
 *   <li>{@code sprinting}</li>
 *   <li>{@code blocking}: shield is raised</li>
 *   <li>{@code order_role_engage}</li>
 *   <li>{@code order_role_engage_ranged}</li>
 *   <li>{@code order_role_retreat}</li>
 *   <li>{@code order_role_rally}</li>
 *   <li>{@code order_role_defend}</li>
 *   <li>{@code order_role_guard}</li>
 *   <li>{@code order_role_heal}</li>
 *   <li>{@code order_remaining_ticks}: remaining active order ticks / 200</li>
 *   <li>{@code time_since_damage}: ticks since last observed damage / 200 (no recent damage = 1)</li>
 *   <li>{@code nearest_ally_dist}: nearest other living squad maid distance / 32 (no ally = 1)</li>
 *   <li>{@code ally_count_alive}: other living squad maids / 8</li>
 *   <li>{@code enemy_count_alive}: living enemies / 8</li>
 *   <li>{@code targeted_by_enemy}: any enemy's current attack target is this maid</li>
 *   <li>{@code targeted_by_enemy_count}: enemies currently targeting this maid / 8</li>
 *   <li>{@code nearest_enemy_height_diff}: 0.5 + (nearest enemy Y - maid Y) / 64</li>
 *   <li>{@code target_height_diff}: 0.5 + (target Y - maid Y) / 64</li>
 *   <li>{@code target_rel_x}: 0.5 + (target X - maid X) / 64 (destination direction)</li>
 *   <li>{@code target_rel_z}: 0.5 + (target Z - maid Z) / 64 (destination direction)</li>
 *   <li>{@code target_dist}: target distance / 32</li>
 *   <li>{@code squad_slot}: slot index in the UUID-sorted squad / squad size</li>
 *   <li>{@code squad_slot_sin}: 0.5 + 0.5*sin(2*pi*slot/squadSize)</li>
 *   <li>{@code squad_slot_cos}: 0.5 + 0.5*cos(2*pi*slot/squadSize)</li>
 * </ol>
 *
 * <p>Status effect durations are bucketed as min(durationTicks, 600) / 600.
 * No heal-item or attack cooldown features are included (left to the
 * execution layer). All methods are read-only and defensive: they never throw
 * into gameplay and clamp every value into [0,1].</p>
 */
public final class CommanderNn2Features {
    public static final String SCHEMA = "commander_nn2_v3";
    public static final String SCHEMA_V4 = "commander_nn2_v4";
    public static final String SCHEMA_V5 = "commander_nn2_v5";
    public static final String SCHEMA_V6 = "commander_nn2_v6";
    /** Experiment (par-b, 案2): v5 with target_rel_x/z replaced by the horizontal
     * direction unit vector, plus appended 1/(1+d) and log(1+d)/log(33). */
    public static final String SCHEMA_V5_UNITVEC = "commander_nn2_v5_unitvec";
    public static final int FEATURE_COUNT = 85;
    public static final int FEATURE_COUNT_V4 = FEATURE_COUNT + CommanderNn2History.FEATURE_COUNT;
    /** v5 appends the 8-value enemy-melee / cell approach-risk block after v4. */
    public static final int RISK_FEATURE_COUNT = 8;
    public static final int FEATURE_COUNT_V5 = FEATURE_COUNT_V4 + RISK_FEATURE_COUNT;
    /** v6 appends the 4-value recent per-arena outcome context block after v5. */
    public static final int OUTCOME_FEATURE_COUNT = CommanderNn2Outcome.FEATURE_COUNT;
    public static final int FEATURE_COUNT_V6 = FEATURE_COUNT_V5 + OUTCOME_FEATURE_COUNT;
    public static final int UNITVEC_EXTRA_COUNT = 2;
    public static final int FEATURE_COUNT_V5_UNITVEC = FEATURE_COUNT_V5 + UNITVEC_EXTRA_COUNT;
    /** Stage 2: v5 plus 7 weapon-availability flags and 1 bounded stagnation counter. */
    public static final String SCHEMA_V7 = "commander_nn2_v7";
    public static final int AVAILABILITY_FEATURE_COUNT = 8;
    public static final int FEATURE_COUNT_V7 = FEATURE_COUNT_V5 + AVAILABILITY_FEATURE_COUNT;
    public static final String[] AVAILABILITY_FEATURE_NAMES = {
            "avail_melee", "avail_normal", "avail_beam", "avail_spread",
            "avail_area", "avail_bow", "avail_ranged_any", "stagnation_decisions_norm"
    };
    public static final String[] FEATURE_NAMES = {
            "health_ratio",
            "mask_melee",
            "mask_ranged",
            "mask_defend",
            "mask_heal",
            "mask_guard",
            "current_ranged_exposure",
            "current_melee_threat",
            "best_min_exposure",
            "best_max_escape",
            "best_ally_line_distance",
            "enemy_count",
            "nearest_enemy_dist",
            "enemy_ranged_present",
            "enemy_weapon_normal",
            "enemy_weapon_beam",
            "team_size",
            "team_mean_health",
            "team_melee_fraction",
            "team_ranged_fraction",
            "own_rel_x",
            "own_rel_z",
            "health_abs",
            "armor_value",
            "armor_toughness",
            "weapon_melee",
            "weapon_normal",
            "weapon_beam",
            "weapon_spread",
            "weapon_area",
            "weapon_bow",
            "damage_class_normal",
            "damage_class_beam",
            "damage_class_explosive",
            "damage_class_other",
            "shield_held",
            "bandage_count",
            "food_count",
            "beam_ammo_count",
            "normal_ammo_count",
            "burning_present",
            "burning_duration",
            "poison_present",
            "poison_duration",
            "wither_present",
            "wither_duration",
            "slowness_present",
            "slowness_duration",
            "speed_present",
            "speed_duration",
            "regen_present",
            "regen_duration",
            "absorption_present",
            "absorption_duration",
            "weakness_present",
            "weakness_duration",
            "strength_present",
            "strength_duration",
            "on_ground",
            "in_water",
            "falling",
            "sprinting",
            "blocking",
            "order_role_engage",
            "order_role_engage_ranged",
            "order_role_retreat",
            "order_role_rally",
            "order_role_defend",
            "order_role_guard",
            "order_role_heal",
            "order_remaining_ticks",
            "time_since_damage",
            "nearest_ally_dist",
            "ally_count_alive",
            "enemy_count_alive",
            "targeted_by_enemy",
            "targeted_by_enemy_count",
            "nearest_enemy_height_diff",
            "target_height_diff",
            "target_unit_x",
            "target_unit_z",
            "target_dist",
            "squad_slot",
            "squad_slot_sin",
            "squad_slot_cos"
    };
    /** v4 appends the 16-value previous-decision history block. */
    public static final String[] FEATURE_NAMES_V4 = buildFeatureNamesV4();
    public static final String[] RISK_FEATURE_NAMES = {
            "enemy_melee_damage",
            "enemy_attack_damage",
            "enemy_observed_mean_damage",
            "enemy_observed_max_damage",
            "current_approach_risk",
            "current_lethal_risk",
            "best_min_approach_risk",
            "any_reachable_safe_cell"
    };
    public static final String[] FEATURE_NAMES_V5 = buildFeatureNamesV5();
    public static final String[] FEATURE_NAMES_V6 = buildFeatureNamesV6();
    public static final String[] FEATURE_NAMES_V5_UNITVEC = buildFeatureNamesV5UnitVec();

    private static String[] buildFeatureNamesV5UnitVec() {
        String[] names = new String[FEATURE_COUNT_V5_UNITVEC];
        System.arraycopy(FEATURE_NAMES_V5, 0, names, 0, FEATURE_COUNT_V5);
        names[FEATURE_COUNT_V5] = "target_dist_inv";
        names[FEATURE_COUNT_V5 + 1] = "target_dist_log";
        return names;
    }

    private static String[] buildFeatureNamesV4() {
        String[] names = new String[FEATURE_COUNT_V4];
        System.arraycopy(FEATURE_NAMES, 0, names, 0, FEATURE_COUNT);
        System.arraycopy(CommanderNn2History.FEATURE_NAMES, 0, names, FEATURE_COUNT,
                CommanderNn2History.FEATURE_COUNT);
        return names;
    }

    private static String[] buildFeatureNamesV5() {
        String[] names = new String[FEATURE_COUNT_V5];
        System.arraycopy(FEATURE_NAMES_V4, 0, names, 0, FEATURE_COUNT_V4);
        System.arraycopy(RISK_FEATURE_NAMES, 0, names, FEATURE_COUNT_V4,
                RISK_FEATURE_COUNT);
        return names;
    }

    public static String[] buildFeatureNamesV7() {
        String[] names = new String[FEATURE_COUNT_V7];
        System.arraycopy(FEATURE_NAMES_V5, 0, names, 0, FEATURE_COUNT_V5);
        System.arraycopy(AVAILABILITY_FEATURE_NAMES, 0, names, FEATURE_COUNT_V5,
                AVAILABILITY_FEATURE_COUNT);
        return names;
    }

    private static String[] buildFeatureNamesV6() {
        String[] names = new String[FEATURE_COUNT_V6];
        System.arraycopy(FEATURE_NAMES_V5, 0, names, 0, FEATURE_COUNT_V5);
        System.arraycopy(CommanderNn2Outcome.FEATURE_NAMES, 0, names, FEATURE_COUNT_V5,
                OUTCOME_FEATURE_COUNT);
        return names;
    }

    /** Append the v4 history block to the 85-value v3 vector. */
    public static double[] appendHistory(double[] baseFeatures, double[] historyFeatures) {
        double[] out = new double[FEATURE_COUNT_V4];
        if (baseFeatures != null) {
            System.arraycopy(baseFeatures, 0, out, 0,
                    Math.min(FEATURE_COUNT, baseFeatures.length));
        }
        if (historyFeatures != null) {
            for (int i = 0; i < CommanderNn2History.FEATURE_COUNT
                    && i < historyFeatures.length; i++) {
                out[FEATURE_COUNT + i] = clamp01(historyFeatures[i]);
            }
        }
        return out;
    }

    /** Append base + history + the 8-value v5 risk block (109 values total). */
    public static double[] appendV5(double[] baseFeatures, double[] historyFeatures,
                                    double[] riskFeatures) {
        double[] out = new double[FEATURE_COUNT_V5];
        if (baseFeatures != null) {
            System.arraycopy(baseFeatures, 0, out, 0,
                    Math.min(FEATURE_COUNT, baseFeatures.length));
        }
        if (historyFeatures != null) {
            for (int i = 0; i < CommanderNn2History.FEATURE_COUNT
                    && i < historyFeatures.length; i++) {
                out[FEATURE_COUNT + i] = clamp01(historyFeatures[i]);
            }
        }
        if (riskFeatures != null) {
            for (int i = 0; i < RISK_FEATURE_COUNT && i < riskFeatures.length; i++) {
                out[FEATURE_COUNT_V4 + i] = clamp01(riskFeatures[i]);
            }
        }
        return out;
    }

    /** Append base + history + risk + unitvec distance transforms (111 values). */
    public static double[] appendV5UnitVec(double[] baseFeatures, double[] historyFeatures,
                                           double[] riskFeatures, double[] unitVecExtra) {
        double[] out = new double[FEATURE_COUNT_V5_UNITVEC];
        if (baseFeatures != null) {
            System.arraycopy(baseFeatures, 0, out, 0,
                    Math.min(FEATURE_COUNT, baseFeatures.length));
        }
        if (historyFeatures != null) {
            for (int i = 0; i < CommanderNn2History.FEATURE_COUNT
                    && i < historyFeatures.length; i++) {
                out[FEATURE_COUNT + i] = clamp01(historyFeatures[i]);
            }
        }
        if (riskFeatures != null) {
            for (int i = 0; i < RISK_FEATURE_COUNT && i < riskFeatures.length; i++) {
                out[FEATURE_COUNT_V4 + i] = clamp01(riskFeatures[i]);
            }
        }
        if (unitVecExtra != null) {
            for (int i = 0; i < UNITVEC_EXTRA_COUNT && i < unitVecExtra.length; i++) {
                out[FEATURE_COUNT_V5 + i] = clamp01(unitVecExtra[i]);
            }
        }
        return out;
    }

    /** Append base + history + risk + the 8-value v7 availability/stagnation block (117 values). */
    public static double[] appendV7(double[] baseFeatures, double[] historyFeatures,
                                    double[] riskFeatures, double[] availabilityFeatures) {
        double[] out = new double[FEATURE_COUNT_V7];
        if (baseFeatures != null) {
            System.arraycopy(baseFeatures, 0, out, 0,
                    Math.min(FEATURE_COUNT, baseFeatures.length));
        }
        if (historyFeatures != null) {
            for (int i = 0; i < CommanderNn2History.FEATURE_COUNT
                    && i < historyFeatures.length; i++) {
                out[FEATURE_COUNT + i] = clamp01(historyFeatures[i]);
            }
        }
        if (riskFeatures != null) {
            for (int i = 0; i < RISK_FEATURE_COUNT && i < riskFeatures.length; i++) {
                out[FEATURE_COUNT_V4 + i] = clamp01(riskFeatures[i]);
            }
        }
        if (availabilityFeatures != null) {
            for (int i = 0; i < AVAILABILITY_FEATURE_COUNT && i < availabilityFeatures.length; i++) {
                out[FEATURE_COUNT_V5 + i] = clamp01(availabilityFeatures[i]);
            }
        }
        return out;
    }

    /**
     * Stage 2 explicit weapon-availability flags and bounded zero-damage
     * stagnation counter. Flags are 0/1 per weapon kind: a weapon of that kind
     * must be equipped (hand, arm weapon or inventory), have usable ammo where
     * applicable, be off its fire/attack cooldown, and have a living enemy
     * within its effective range. Index 6 is the OR of the five ranged kinds.
     * Index 7 is min(zeroDamageDecisions, 10) / 10.
     */
    public static double[] buildAvailabilityFeatures(EntityMaid maid, List<LivingEntity> enemies,
                                                     double[] existingFeatures,
                                                     int zeroDamageDecisionStreak) {
        double[] out = new double[AVAILABILITY_FEATURE_COUNT];
        try {
            if (maid == null) return out;
            // Stamina / availability independent of target presence.
            out[7] = clamp01(Math.max(0, zeroDamageDecisionStreak) / 10.0);
            LivingEntity nearest = nearestLivingEnemy(maid, enemies);
            double distance = nearest == null ? Double.POSITIVE_INFINITY
                    : nearest.distanceTo(maid);
            long now = maid.level() == null ? 0L : maid.level().getGameTime();
            long previousIssued = Long.MIN_VALUE;
            String previousRole = "";
            var orderState = CommanderController.INSTANCE.state(maid.getUUID()).orElse(null);
            if (orderState != null && orderState.command() != null) {
                previousIssued = orderState.command().issuedTick();
                previousRole = orderState.command().role() == null ? "" : orderState.command().role();
            }
            boolean[] category = new boolean[6];
            boolean arrows = hasArrowItem(maid);
            List<ItemStack> stacks = carriedStacks(maid);
            for (ItemStack stack : stacks) {
                if (stack == null || stack.isEmpty()) continue;
                int cat = weaponCategory(stack);
                if (cat < 0) continue;
                if (cat == 5) {
                    if (arrows && distance <= 24.0
                            && cooldownReady(previousIssued, previousRole, now, 25L)) {
                        category[5] = true;
                    }
                    continue;
                }
                if (cat == 0) {
                    if (distance <= 4.5
                            && cooldownReady(previousIssued, previousRole, now, 12L)) {
                        category[0] = true;
                    }
                    continue;
                }
                if (!TfGunSupport.hasUsableAmmo(maid, stack)) continue;
                double range = switch (cat) {
                    case 1 -> 24.0;
                    case 2 -> 32.0;
                    case 3 -> 16.0;
                    case 4 -> 24.0;
                    default -> 24.0;
                };
                int interval = Math.max(1, TfGunSupport.fireIntervalTicks(stack));
                if (distance <= range
                        && cooldownReady(previousIssued, previousRole, now, interval)) {
                    category[cat] = true;
                }
            }
            for (int i = 0; i < 6; i++) out[i] = category[i] ? 1.0 : 0.0;
            out[6] = (category[1] || category[2] || category[3]
                    || category[4] || category[5]) ? 1.0 : 0.0;
        } catch (RuntimeException e) {
            // Feature extraction must never crash gameplay; keep defaults.
            for (int i = 0; i < 6; i++) out[i] = 0.0;
            out[6] = 0.0;
        }
        return out;
    }

    private static boolean cooldownReady(long previousIssued, String previousRole,
                                         long now, long intervalTicks) {
        if (previousIssued == Long.MIN_VALUE || previousRole == null) return true;
        if (!"engage".equals(previousRole) && !"engage-ranged".equals(previousRole)) return true;
        if (now < previousIssued) return true;
        return now - previousIssued >= Math.max(1L, intervalTicks);
    }

    private static LivingEntity nearestLivingEnemy(EntityMaid maid, List<LivingEntity> enemies) {
        if (enemies == null) return null;
        LivingEntity nearest = null;
        double best = Double.POSITIVE_INFINITY;
        for (LivingEntity enemy : enemies) {
            if (enemy == null || !enemy.isAlive()) continue;
            double d = maid.distanceToSqr(enemy);
            if (d < best) { best = d; nearest = enemy; }
        }
        return nearest;
    }

    private static List<ItemStack> carriedStacks(EntityMaid maid) {
        java.util.ArrayList<ItemStack> stacks = new java.util.ArrayList<>();
        stacks.add(maid.getMainHandItem());
        stacks.add(maid.getOffhandItem());
        ResourceLocation armId = ArenaController.INSTANCE.arenaArmWeaponId(maid);
        if (armId != null) {
            net.minecraft.world.item.Item armItem = ForgeRegistries.ITEMS.getValue(armId);
            if (armItem != null) stacks.add(new ItemStack(armItem));
        }
        var inv = maid.getMaidInv();
        for (int i = 0; i < inv.getSlots(); i++) stacks.add(inv.getStackInSlot(i));
        return stacks;
    }

    /**
     * Stage 4 Arm A: carried weapon presence independent of target distance and
     * attack cooldown. Returns {meleeCarried, rangedLoaded}: melee is true when
     * any melee weapon is carried; ranged is true when any firearm has usable
     * ammo or a bow/crossbow is carried with arrows. Used by the improved
     * weapon-availability mask so only true ammo-out/unarmed states are masked
     * (range/cooldown masking in the legacy flags over-suppressed ranged use).
     */
    public static boolean[] buildCarriedWeaponPresence(EntityMaid maid) {
        boolean[] out = new boolean[2];
        try {
            if (maid == null) return out;
            boolean arrows = hasArrowItem(maid);
            for (ItemStack stack : carriedStacks(maid)) {
                if (stack == null || stack.isEmpty()) continue;
                int cat = weaponCategory(stack);
                if (cat < 0) continue;
                if (cat == 0) {
                    out[0] = true;
                } else if (cat == 5) {
                    if (arrows) out[1] = true;
                } else if (TfGunSupport.hasUsableAmmo(maid, stack)) {
                    out[1] = true;
                }
            }
        } catch (RuntimeException e) {
            // Feature extraction must never crash gameplay; keep defaults.
            out[0] = false;
            out[1] = false;
        }
        return out;
    }

    private static boolean hasArrowItem(EntityMaid maid) {
        for (ItemStack stack : carriedStacks(maid)) {
            if (stack != null && !stack.isEmpty() && stack.getItem() instanceof ArrowItem) return true;
        }
        return false;
    }

    /** Same category mapping as heldWeaponCategory but for an arbitrary stack. */
    private static int weaponCategory(ItemStack held) {
        if (held == null || held.isEmpty()) return -1;
        ResourceLocation id = ForgeRegistries.ITEMS.getKey(held.getItem());
        if (held.getItem() instanceof BowItem || held.getItem() instanceof CrossbowItem) return 5;
        if (TfGunSupport.isTfFirearm(held)) {
            CommanderFeatures.WeaponProfile profile = CommanderFeatures.weaponProfile(held);
            if (profile.kind() == CommanderFeatures.WeaponKind.SPREAD) return 3;
            if (profile.kind() == CommanderFeatures.WeaponKind.AREA) return 4;
            if (profile.damageClass() == CommanderFeatures.DamageClass.BEAM) return 2;
            return 1;
        }
        if (held.is(Items.SHIELD) || held.isEdible() || isBandageItem(held) || isAmmoItem(id)) {
            return -1;
        }
        if (held.getItem() instanceof SwordItem || held.getItem() instanceof AxeItem
                || held.getItem() instanceof TridentItem) {
            return 0;
        }
        if (id != null && "resurrecttf".equals(id.getNamespace())
                && (id.getPath().contains("sword") || id.getPath().contains("edge")
                || id.getPath().contains("lance") || id.getPath().contains("blade"))) {
            return 0;
        }
        return -1;
    }

    /**
     * Distance transforms for the unitvec schema: {1/(1+d), log(1+d)/log(33)}
     * with d the exact 3D target distance. No target uses the d=32 sentinel,
     * matching target_dist=1 in the base vector.
     */
    public static double[] buildUnitVecExtra(EntityMaid maid, List<LivingEntity> enemies,
                                             UUID targetUuid) {
        double d = 32.0;
        try {
            LivingEntity targetEntity = maid == null ? null : findTarget(enemies, targetUuid, maid);
            if (targetEntity != null) d = targetEntity.distanceTo(maid);
        } catch (RuntimeException e) {
            d = 32.0;
        }
        return new double[]{1.0 / (1.0 + d), clamp01(Math.log1p(d) / Math.log(33.0))};
    }

    /** Append base + history + risk + the 4-value v6 outcome context (113 values). */
    public static double[] appendV6(double[] baseFeatures, double[] historyFeatures,
                                    double[] riskFeatures, double[] outcomeFeatures) {
        double[] out = new double[FEATURE_COUNT_V6];
        if (baseFeatures != null) {
            System.arraycopy(baseFeatures, 0, out, 0,
                    Math.min(FEATURE_COUNT, baseFeatures.length));
        }
        if (historyFeatures != null) {
            for (int i = 0; i < CommanderNn2History.FEATURE_COUNT
                    && i < historyFeatures.length; i++) {
                out[FEATURE_COUNT + i] = clamp01(historyFeatures[i]);
            }
        }
        if (riskFeatures != null) {
            for (int i = 0; i < RISK_FEATURE_COUNT && i < riskFeatures.length; i++) {
                out[FEATURE_COUNT_V4 + i] = clamp01(riskFeatures[i]);
            }
        }
        if (outcomeFeatures != null) {
            for (int i = 0; i < OUTCOME_FEATURE_COUNT && i < outcomeFeatures.length; i++) {
                out[FEATURE_COUNT_V5 + i] = clamp01(outcomeFeatures[i]);
            }
        }
        return out;
    }

    /**
     * Build the 8-value v5 enemy melee-damage / cell approach-risk block.
     * Sensitive values are normalized by 200 (the observed one-shot damage
     * scale), so 200 damage saturates to 1.0.
     */
    public static double[] buildRiskFeatures(EntityMaid maid, List<EntityMaid> maids,
                                             List<LivingEntity> enemies,
                                             CommanderFeatures.DecisionFeatures decisionFeatures,
                                             UUID targetUuid) {
        double[] out = new double[RISK_FEATURE_COUNT];
        try {
            if (maid == null || decisionFeatures == null) return out;
            List<CommanderFeatures.EnemyFeature> enemyFeatures = decisionFeatures.enemyFeatures();
            CommanderFeatures.EnemyFeature target = targetEnemy(enemyFeatures, targetUuid);
            if (target != null) {
                out[0] = clamp01(target.meleeDamage() / 200.0);
                out[1] = clamp01(Math.max(0.0, target.attackDamage()) / 200.0);
                out[2] = clamp01(target.observedMeanDamage() / 200.0);
                out[3] = clamp01(target.observedMaxDamage() / 200.0);
            }
            CommanderFeatures.MaidFeature maidFeature = decisionFeatures.maid(maid.getUUID());
            List<CommanderFeatures.PathCandidate> candidates =
                    maidFeature == null ? List.of() : maidFeature.candidates();
            CommanderFeatures.PathCandidate current = nearestCandidate(maid, candidates);
            if (current != null) {
                out[4] = clamp01(current.approachRisk() / 200.0);
                out[5] = current.lethalRisk() ? 1.0 : 0.0;
            }
            List<CommanderFeatures.PathCandidate> pool = reachableOrAll(candidates);
            if (!pool.isEmpty()) {
                double minRisk = 1.0;
                boolean anySafe = false;
                for (CommanderFeatures.PathCandidate candidate : pool) {
                    minRisk = Math.min(minRisk, clamp01(candidate.approachRisk() / 200.0));
                    if (!candidate.lethalRisk()) anySafe = true;
                }
                out[6] = clamp01(minRisk);
                out[7] = anySafe ? 1.0 : 0.0;
            }
        } catch (RuntimeException e) {
            // Feature extraction must never crash gameplay; keep defaults.
        }
        return out;
    }

    private static final String[] ORDER_ROLES = {
            "engage", "engage-ranged", "retreat", "rally", "defend", "guard", "heal"
    };

    private CommanderNn2Features() {}

    /**
     * Build the 85-value vector for one maid. {@code targetUuid} selects which
     * enemy is the squad target (weapon class summary + relative vector); when
     * null or unknown the enemy closest to the maid is used for the relative
     * vector and the closest to the squad centroid for weapon-class summary.
     */
    public static double[] build(EntityMaid maid, List<EntityMaid> maids,
                                 List<LivingEntity> enemies,
                                 CommanderFeatures.DecisionFeatures decisionFeatures,
                                 UUID targetUuid) {
        double[] out = new double[FEATURE_COUNT];
        try {
            if (maid == null || decisionFeatures == null) return out;
            double[] values = out;
            CommanderFeatures.MaidFeature maidFeature = decisionFeatures.maid(maid.getUUID());

            double maxHealth = Math.max(1.0, maid.getMaxHealth());
            values[0] = clamp01(maid.getHealth() / maxHealth);

            CommanderFeatures.ActionMask mask = maidFeature == null ? null : maidFeature.mask();
            if (mask != null) {
                values[1] = mask.melee() ? 1.0 : 0.0;
                values[2] = mask.ranged() ? 1.0 : 0.0;
                values[3] = mask.defend() ? 1.0 : 0.0;
                values[4] = mask.heal() ? 1.0 : 0.0;
                values[5] = mask.guard() ? 1.0 : 0.0;
            }

            List<CommanderFeatures.PathCandidate> candidates =
                    maidFeature == null ? List.of() : maidFeature.candidates();
            CommanderFeatures.PathCandidate current = nearestCandidate(maid, candidates);
            if (current != null) {
                values[6] = clamp01(current.rangedExposure());
                values[7] = current.meleeThreat() < 0.0
                        ? 0.0 : clamp01(1.0 - current.meleeThreat() / 32.0);
            }

            List<CommanderFeatures.PathCandidate> pool = reachableOrAll(candidates);
            if (!pool.isEmpty()) {
                double minExposure = 1.0;
                double maxEscape = 0.0;
                boolean hasAllyLine = false;
                double maxAllyLine = 0.0;
                for (CommanderFeatures.PathCandidate candidate : pool) {
                    minExposure = Math.min(minExposure, clamp01(candidate.rangedExposure()));
                    if (candidate.escapeExists()) {
                        double score = 1.0 / (1.0
                                + Math.max(0.0, candidate.escapeTime()) / 40.0
                                + Math.max(0.0, candidate.escapeExposure()) / 10.0);
                        maxEscape = Math.max(maxEscape, clamp01(score));
                    }
                    if (candidate.allyLineDistance() >= 0.0) {
                        hasAllyLine = true;
                        maxAllyLine = Math.max(maxAllyLine,
                                clamp01(candidate.allyLineDistance() / 32.0));
                    }
                }
                values[8] = clamp01(minExposure);
                values[9] = clamp01(maxEscape);
                values[10] = hasAllyLine ? clamp01(maxAllyLine) : 1.0;
            } else {
                values[8] = 0.0;
                values[9] = 0.0;
                values[10] = 1.0;
            }

            int enemyCount = enemies == null ? 0 : enemies.size();
            List<CommanderFeatures.EnemyFeature> enemyFeatures = decisionFeatures.enemyFeatures();
            if (enemyCount == 0 && enemyFeatures != null) enemyCount = enemyFeatures.size();
            values[11] = clamp01(enemyCount / 8.0);

            if (current != null && current.distEnemy() >= 0.0) {
                values[12] = clamp01(current.distEnemy() / 32.0);
            } else if (enemies != null && !enemies.isEmpty()) {
                double nearest = Double.POSITIVE_INFINITY;
                for (LivingEntity enemy : enemies) {
                    if (enemy != null) nearest = Math.min(nearest, enemy.distanceTo(maid));
                }
                values[12] = Double.isFinite(nearest) ? clamp01(nearest / 32.0) : 0.0;
            }

            boolean rangedPresent = false;
            for (CommanderFeatures.EnemyFeature enemy : enemyFeatures) {
                if (enemy.ranged()) {
                    rangedPresent = true;
                    break;
                }
            }
            if (!rangedPresent && (enemyFeatures == null || enemyFeatures.isEmpty())
                    && enemies != null) {
                for (LivingEntity enemy : enemies) {
                    if (enemy != null && CommanderFeatures.isRangedEnemy(enemy)) {
                        rangedPresent = true;
                        break;
                    }
                }
            }
            values[13] = rangedPresent ? 1.0 : 0.0;

            CommanderFeatures.EnemyFeature target = targetEnemy(enemyFeatures, targetUuid);
            if (target != null && target.weaponClassDamage() != null) {
                values[14] = clamp01(normalizeDamage(target.weaponClassDamage().get("normal")));
                values[15] = clamp01(normalizeDamage(target.weaponClassDamage().get("beam")));
            }

            int squadSize = maids == null ? 1 : Math.max(1, maids.size());
            Vec3 centroid = Vec3.ZERO;
            if (maids != null) {
                for (EntityMaid member : maids) {
                    if (member != null) centroid = centroid.add(member.position());
                }
            }
            if (maids != null && !maids.isEmpty()) centroid = centroid.scale(1.0 / maids.size());
            double healthSum = 0.0;
            int meleeCount = 0;
            int rangedCount = 0;
            for (EntityMaid member : maids == null ? List.<EntityMaid>of() : maids) {
                if (member == null) continue;
                double ratio = clamp01(member.getHealth() / Math.max(1.0, member.getMaxHealth()));
                healthSum += ratio;
                CommanderFeatures.MaidFeature memberFeature =
                        decisionFeatures.maid(member.getUUID());
                if (memberFeature != null && memberFeature.mask() != null) {
                    if (memberFeature.mask().melee()) meleeCount++;
                    if (memberFeature.mask().ranged()) rangedCount++;
                }
            }
            values[16] = clamp01(squadSize / 8.0);
            values[17] = clamp01(healthSum / squadSize);
            values[18] = clamp01(meleeCount / (double) squadSize);
            values[19] = clamp01(rangedCount / (double) squadSize);
            values[20] = clamp01((0.5 + (maid.getX() - centroid.x) / 64.0));
            values[21] = clamp01((0.5 + (maid.getZ() - centroid.z) / 64.0));

            // ---- v2 maid status / equipment / effects / movement ----
            values[22] = clamp01(maid.getHealth() / 40.0);
            values[23] = clamp01(maid.getArmorValue() / 30.0);
            double toughness = 0.0;
            try {
                toughness = maid.getAttributeValue(Attributes.ARMOR_TOUGHNESS);
            } catch (RuntimeException ignored) {
                toughness = 0.0;
            }
            values[24] = clamp01(toughness / 20.0);

            int weaponIndex = heldWeaponCategory(maid);
            if (weaponIndex >= 0) values[25 + weaponIndex] = 1.0;
            int damageClassIndex = heldDamageClass(maid);
            if (damageClassIndex >= 0) values[31 + damageClassIndex] = 1.0;
            values[35] = (maid.getMainHandItem().is(Items.SHIELD)
                    || maid.getOffhandItem().is(Items.SHIELD)) ? 1.0 : 0.0;
            values[36] = clamp01(countItems(maid, CommanderNn2Features::isBandageItem) / 16.0);
            values[37] = clamp01(countItems(maid, ItemStack::isEdible) / 16.0);
            int[] ammo = ammoCounts(maid);
            values[38] = clamp01(ammo[0] / 128.0);
            values[39] = clamp01(ammo[1] / 128.0);

            values[40] = maid.getRemainingFireTicks() > 0 ? 1.0 : 0.0;
            values[41] = clamp01(Math.max(0, maid.getRemainingFireTicks()) / 200.0);
            setEffect(values, 42, maid, MobEffects.POISON);
            setEffect(values, 44, maid, MobEffects.WITHER);
            setEffect(values, 46, maid, MobEffects.MOVEMENT_SLOWDOWN);
            setEffect(values, 48, maid, MobEffects.MOVEMENT_SPEED);
            setEffect(values, 50, maid, MobEffects.REGENERATION);
            setEffect(values, 52, maid, MobEffects.ABSORPTION);
            setEffect(values, 54, maid, MobEffects.WEAKNESS);
            setEffect(values, 56, maid, MobEffects.DAMAGE_BOOST);

            values[58] = maid.onGround() ? 1.0 : 0.0;
            values[59] = maid.isInWater() ? 1.0 : 0.0;
            values[60] = maid.fallDistance > 0.0F ? 1.0 : 0.0;
            values[61] = maid.isSprinting() ? 1.0 : 0.0;
            values[62] = maid.isBlocking() ? 1.0 : 0.0;

            long now = maid.level().getGameTime();
            var orderState = CommanderController.INSTANCE.state(maid.getUUID()).orElse(null);
            if (orderState != null) {
                String role = orderState.command().role();
                for (int i = 0; i < ORDER_ROLES.length; i++) {
                    if (ORDER_ROLES[i].equals(role)) {
                        values[63 + i] = 1.0;
                        break;
                    }
                }
                long remaining = orderState.command().expiresTick() - now;
                values[70] = clamp01(remaining / 200.0);
            }
            long sinceDamageTicks;
            if (maid.hurtTime > 0) {
                sinceDamageTicks = Math.max(0, 20 - maid.hurtTime);
            } else {
                int timestamp = maid.getLastHurtByMobTimestamp();
                sinceDamageTicks = timestamp > 0 ? Math.max(0, now - timestamp) : 200;
            }
            values[71] = clamp01(sinceDamageTicks / 200.0);

            double nearestAlly = Double.POSITIVE_INFINITY;
            int alliesAlive = 0;
            if (maids != null) {
                for (EntityMaid member : maids) {
                    if (member == null || member == maid || !member.isAlive()) continue;
                    alliesAlive++;
                    nearestAlly = Math.min(nearestAlly, member.distanceTo(maid));
                }
            }
            values[72] = Double.isFinite(nearestAlly) ? clamp01(nearestAlly / 32.0) : 1.0;
            values[73] = clamp01(alliesAlive / 8.0);

            LivingEntity nearestEnemy = null;
            double nearestEnemyDistSqr = Double.POSITIVE_INFINITY;
            int livingEnemies = 0;
            int targeting = 0;
            if (enemies != null) {
                for (LivingEntity enemy : enemies) {
                    if (enemy == null || !enemy.isAlive()) continue;
                    livingEnemies++;
                    double distSqr = maid.distanceToSqr(enemy);
                    if (distSqr < nearestEnemyDistSqr) {
                        nearestEnemyDistSqr = distSqr;
                        nearestEnemy = enemy;
                    }
                    if (enemy instanceof Mob mob && mob.getTarget() != null
                            && maid.getUUID().equals(mob.getTarget().getUUID())) {
                        targeting++;
                    }
                }
            }
            values[74] = clamp01(livingEnemies / 8.0);
            values[75] = targeting > 0 ? 1.0 : 0.0;
            values[76] = clamp01(targeting / 8.0);
            values[77] = nearestEnemy == null
                    ? 0.5 : clamp01(0.5 + (nearestEnemy.getY() - maid.getY()) / 64.0);

            LivingEntity targetEntity = findTarget(enemies, targetUuid, maid);
            if (targetEntity != null) {
                values[78] = clamp01(0.5 + (targetEntity.getY() - maid.getY()) / 64.0);
                // 案2 unitvec: direction only; magnitude lives in target_dist
                // and the appended distance transforms.
                double dx = targetEntity.getX() - maid.getX();
                double dz = targetEntity.getZ() - maid.getZ();
                double horizontal = Math.sqrt(dx * dx + dz * dz);
                values[79] = horizontal > 1.0e-9 ? clamp01(0.5 + 0.5 * dx / horizontal) : 0.5;
                values[80] = horizontal > 1.0e-9 ? clamp01(0.5 + 0.5 * dz / horizontal) : 0.5;
                values[81] = clamp01(targetEntity.distanceTo(maid) / 32.0);
            } else {
                values[78] = 0.5;
                values[79] = 0.5;
                values[80] = 0.5;
                values[81] = 1.0;
            }

            // ---- v3 squad slot / ring angle block ----
            // Slot order matches RuleCommander/NeuralCommander2: the squad is
            // sorted by UUID string, and the ring angle is 2*pi*slot/squadSize
            // (the same angle the rule teacher uses for engage/rally rings).
            java.util.List<EntityMaid> ordered = new java.util.ArrayList<>();
            if (maids != null) {
                for (EntityMaid member : maids) if (member != null) ordered.add(member);
            }
            ordered.sort(java.util.Comparator.comparing(member -> member.getUUID().toString()));
            int slot = 0;
            for (int i = 0; i < ordered.size(); i++) {
                if (ordered.get(i).getUUID().equals(maid.getUUID())) {
                    slot = i;
                    break;
                }
            }
            int slotSquadSize = Math.max(1, ordered.isEmpty() ? 1 : ordered.size());
            double angle = 2.0 * Math.PI * slot / slotSquadSize;
            values[82] = clamp01(slot / (double) slotSquadSize);
            values[83] = clamp01(0.5 + 0.5 * Math.sin(angle));
            values[84] = clamp01(0.5 + 0.5 * Math.cos(angle));
        } catch (RuntimeException e) {
            // Feature extraction must never crash gameplay; keep defaults.
        }
        return out;
    }

    private static void setEffect(double[] values, int index, EntityMaid maid, MobEffect effect) {
        MobEffectInstance instance = maid.getEffect(effect);
        if (instance == null) {
            values[index] = 0.0;
            values[index + 1] = 0.0;
        } else {
            values[index] = 1.0;
            values[index + 1] = clamp01(Math.max(0, instance.getDuration()) / 600.0);
        }
    }

    /** 0 melee, 1 normal, 2 beam, 3 spread, 4 area, 5 bow; -1 none/unrecognized. */
    private static int heldWeaponCategory(EntityMaid maid) {
        ItemStack held = maid.getMainHandItem();
        if (held == null || held.isEmpty()) return -1;
        ResourceLocation id = ForgeRegistries.ITEMS.getKey(held.getItem());
        if (held.getItem() instanceof BowItem || held.getItem() instanceof CrossbowItem) return 5;
        if (TfGunSupport.isTfFirearm(held)) {
            CommanderFeatures.WeaponProfile profile = CommanderFeatures.weaponProfile(held);
            if (profile.kind() == CommanderFeatures.WeaponKind.SPREAD) return 3;
            if (profile.kind() == CommanderFeatures.WeaponKind.AREA) return 4;
            if (profile.damageClass() == CommanderFeatures.DamageClass.BEAM) return 2;
            return 1;
        }
        if (held.is(Items.SHIELD) || held.isEdible() || isBandageItem(held) || isAmmoItem(id)) {
            return -1;
        }
        if (held.getItem() instanceof SwordItem || held.getItem() instanceof AxeItem
                || held.getItem() instanceof TridentItem) {
            return 0;
        }
        // Arena melee weapons (for example ResurrectTF tempered_sword/charge
        // swords) are Item subclasses that may not extend SwordItem in every
        // runtime mapping; any remaining held item with a weapon-like id is melee.
        if (id != null && "resurrecttf".equals(id.getNamespace())
                && (id.getPath().contains("sword") || id.getPath().contains("edge")
                || id.getPath().contains("lance") || id.getPath().contains("blade"))) {
            return 0;
        }
        return -1;
    }

    /** 0 normal, 1 beam, 2 explosive, 3 other. */
    private static int heldDamageClass(EntityMaid maid) {
        ItemStack held = maid.getMainHandItem();
        if (held == null || held.isEmpty()) return -1;
        CommanderFeatures.WeaponProfile profile = CommanderFeatures.weaponProfile(held);
        return switch (profile.damageClass()) {
            case NORMAL -> 0;
            case BEAM -> 1;
            case EXPLOSIVE -> 2;
            case OTHER -> 3;
        };
    }

    private static boolean isBandageItem(ItemStack stack) {
        if (stack == null || stack.isEmpty()) return false;
        ResourceLocation id = ForgeRegistries.ITEMS.getKey(stack.getItem());
        if (id == null || !"resurrecttf".equals(id.getNamespace())) return false;
        return switch (id.getPath()) {
            case "vantage", "vantage_aid", "aidvantage" -> true;
            default -> false;
        };
    }

    private static boolean isAmmoItem(ResourceLocation id) {
        if (id == null) return false;
        if ("minecraft".equals(id.getNamespace()) && "arrow".equals(id.getPath())) return true;
        return "resurrecttf".equals(id.getNamespace()) && isBoxAmmoPath(id.getPath());
    }

    private static boolean isBoxAmmoPath(String path) {
        return path != null && path.startsWith("box") && !"boxenergy".equals(path);
    }

    private static int countItems(EntityMaid maid, java.util.function.Predicate<ItemStack> predicate) {
        int total = 0;
        total += stackCount(maid.getMainHandItem(), predicate);
        total += stackCount(maid.getOffhandItem(), predicate);
        var inv = maid.getMaidInv();
        for (int i = 0; i < inv.getSlots(); i++) {
            total += stackCount(inv.getStackInSlot(i), predicate);
        }
        return total;
    }

    private static int stackCount(ItemStack stack, java.util.function.Predicate<ItemStack> predicate) {
        if (stack == null || stack.isEmpty()) return 0;
        return predicate.test(stack) ? stack.getCount() : 0;
    }

    /** Returns {beamAmmo, normalAmmo} item counts across hands and inventory. */
    private static int[] ammoCounts(EntityMaid maid) {
        int[] counts = new int[2];
        addAmmo(maid.getMainHandItem(), counts);
        addAmmo(maid.getOffhandItem(), counts);
        var inv = maid.getMaidInv();
        for (int i = 0; i < inv.getSlots(); i++) {
            addAmmo(inv.getStackInSlot(i), counts);
        }
        return counts;
    }

    private static void addAmmo(ItemStack stack, int[] counts) {
        if (stack == null || stack.isEmpty()) return;
        ResourceLocation id = ForgeRegistries.ITEMS.getKey(stack.getItem());
        if (id == null) return;
        if ("resurrecttf".equals(id.getNamespace())) {
            if ("boxenergy".equals(id.getPath())) {
                counts[0] += stack.getCount();
                return;
            }
            if (isBoxAmmoPath(id.getPath())) {
                counts[1] += stack.getCount();
                return;
            }
        }
        if ("minecraft".equals(id.getNamespace()) && "arrow".equals(id.getPath())) {
            counts[1] += stack.getCount();
        }
    }

    private static LivingEntity findTarget(List<LivingEntity> enemies, UUID targetUuid,
                                           EntityMaid maid) {
        if (enemies == null) return null;
        LivingEntity nearest = null;
        double best = Double.POSITIVE_INFINITY;
        for (LivingEntity enemy : enemies) {
            if (enemy == null || !enemy.isAlive()) continue;
            if (targetUuid != null && targetUuid.equals(enemy.getUUID())) return enemy;
            double dist = maid.distanceToSqr(enemy);
            if (dist < best) {
                best = dist;
                nearest = enemy;
            }
        }
        return nearest;
    }

    private static CommanderFeatures.PathCandidate nearestCandidate(
            EntityMaid maid, List<CommanderFeatures.PathCandidate> candidates) {
        CommanderFeatures.PathCandidate best = null;
        double bestDist = Double.POSITIVE_INFINITY;
        for (CommanderFeatures.PathCandidate candidate : candidates) {
            double dx = candidate.centerX() - maid.getX();
            double dz = candidate.centerZ() - maid.getZ();
            double dist = dx * dx + dz * dz;
            if (dist < bestDist) {
                bestDist = dist;
                best = candidate;
            }
        }
        return best;
    }

    private static List<CommanderFeatures.PathCandidate> reachableOrAll(
            List<CommanderFeatures.PathCandidate> candidates) {
        if (candidates == null || candidates.isEmpty()) return List.of();
        java.util.List<CommanderFeatures.PathCandidate> reachable = new java.util.ArrayList<>();
        for (CommanderFeatures.PathCandidate candidate : candidates) {
            if (candidate.reachable()) reachable.add(candidate);
        }
        return reachable.isEmpty() ? candidates : reachable;
    }

    private static CommanderFeatures.EnemyFeature targetEnemy(
            List<CommanderFeatures.EnemyFeature> enemies, UUID targetUuid) {
        if (enemies == null || enemies.isEmpty()) return null;
        if (targetUuid != null) {
            for (CommanderFeatures.EnemyFeature enemy : enemies) {
                if (targetUuid.equals(enemy.uuid())) return enemy;
            }
        }
        CommanderFeatures.EnemyFeature nearest = null;
        double best = Double.POSITIVE_INFINITY;
        for (CommanderFeatures.EnemyFeature enemy : enemies) {
            double distance = enemy.distSquadCentroid();
            if (!Double.isFinite(distance)) distance = Double.POSITIVE_INFINITY;
            if (distance < best) {
                best = distance;
                nearest = enemy;
            }
        }
        return nearest;
    }

    private static double normalizeDamage(Double value) {
        if (value == null || value.isNaN() || value.isInfinite() || value < 0.0) return 0.0;
        return value / 24.0;
    }

    private static double clamp01(double value) {
        if (Double.isNaN(value) || value <= 0.0) return 0.0;
        if (value >= 1.0) return 1.0;
        return value;
    }
}
