package com.bigmoon77.maidmind.commander;

import com.bigmoon77.maidmind.MaidMind;
import com.github.tartaricacid.touhoulittlemaid.entity.passive.EntityMaid;
import com.google.gson.Gson;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.monster.Enemy;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.UUID;

/**
 * NN commander v2: consumes the fixed feature vector from
 * {@link CommanderNn2Features} (schema v3, 85 values, or schema v4, 101 values
 * including the previous-decision history block from
 * {@link CommanderNn2History}), predicts a role (classification) and a
 * destination offset (role-gated regression), and issues real commander orders
 * through {@link CommanderController}. Action masks are enforced; a masked-out
 * prediction falls back to the next highest-scoring valid role (ultimately
 * rally). Weights may contain one or more tanh hidden layers.
 *
 * <p>Loads weights exported by {@code tools/commander/train_nn2.py} from the
 * configured JSON file in the server working directory (default
 * {@code commander_weights2.json}). Legacy single-hidden v3 weights remain
 * loadable.</p>
 */
public final class NeuralCommander2 {
    public static final String DEFAULT_WEIGHTS_FILE = "commander_weights2.json";
    public static final int DEFAULT_DECISION_INTERVAL_TICKS = 40;
    public static final NeuralCommander2 INSTANCE = new NeuralCommander2(null);
    private static final long ORDER_DURATION_TICKS = 80;
    private static final double ENEMY_SCAN_RADIUS = 32.0;
    /** Standard deviation (normalized destination offsets) for rollout exploration. */
    private static final double DEST_EXPLORATION_SIGMA = 0.15;
    private static final String[] KNOWN_ROLES = {
            "engage", "engage-ranged", "retreat", "rally", "defend", "guard", "heal", "move"
    };

    private boolean enabled;
    private long nextDecisionTick;
    private long decisionIndex;
    private int decisionIntervalTicks = DEFAULT_DECISION_INTERVAL_TICKS;
    private String weightsFile = DEFAULT_WEIGHTS_FILE;
    /** Mask-respecting uniform role exploration probability (0 = greedy). */
    private double explorationEpsilon;
    /** Mask-respecting softmax role sampling temperature (0 = greedy). */
    private double explorationTemperature;
    /** When exploration is enabled, append RL trajectory rows per decision. */
    private boolean trajectoryLogging;
    private java.util.Random explorationRandom = new java.util.Random();
    /** Optional deterministic exploration seed (-1 = default time-seeded random). */
    private long explorationSeed = -1L;

    private String[] roles = new String[0];
    private String schema = CommanderNn2Features.SCHEMA;
    private int inputFeatureCount = CommanderNn2Features.FEATURE_COUNT;
    /** Ablation checkpoints trained with the v4 history block 85-100 permanently zeroed. */
    private boolean zeroHistoryInputs;
    /** Ablation: ban engage as fallback when engage-ranged is ineligible. */
    private boolean pureFallbackBan;
    /** Design A: engage banned by default, allowed in short bursts after ammo-out. */
    private boolean conditionalEngageAllow;
    private final java.util.Map<String, CondAllowState> condAllowStates =
            new java.util.HashMap<>();
    /**
     * Domain-preserving stall-breaker: keep engage banned by default and allow
     * a bounded melee burst only after observable ranged stagnation. Absent
     * flag leaves all inference behavior byte-identical to the base weights.
     */
    private boolean stallBreakEngage;
    private String stallTriggerMode = "zero_damage_while_ranged";
    private int stallStagnationDecisions = 2;
    private int stallBurstDecisions = 4;
    private int stallCooldownDecisions = 8;
    private int stallMaxEngageDecisionsPerEpisode = 8;
    private double stallMinMaidHpFraction = 0.4;
    private double stallMaxTargetDistance = 24.0;
    private boolean stallAbortOnMaidHpDrop = true;
    private double stallEngageLogitBonus = 30.0;
    /** Optional Stage 3 multiplier applied to the engage logit after the stall-break bonus. */
    private double stallEngageLogitScale = 1.0;
    /** Optional Stage 4 additive penalty subtracted from the engage logit after the bonus. */
    private double stallEngageLogitPenalty = 0.0;
    /** Learned stall detector (optional; absent keeps candidate A rule unchanged). */
    private boolean stallUseLearnedDetector;
    private int[] stallDetectorFeatureIndices = new int[0];
    private double[] stallDetectorMean = new double[0];
    private double[] stallDetectorStd = new double[0];
    private double[] stallDetectorWeights = new double[0];
    private double stallDetectorBias;
    private double stallDetectorThreshold = 0.5;
    private String stallTrainingLogPath = "";
    /** Stage 2: optional decision log for BC on successful candidate-A episodes. */
    private String policyDataLogPath = "";
    /** Optional adaptive occlusion-boundary candidate-cell refinement. */
    private boolean adaptiveCellRefinement;
    /** Stage 2: when true, mask roles whose required weapon is not currently usable. */
    private boolean weaponAvailabilityMask;
    /**
     * Stage 4 Arm A improved availability mask: when true, engage-ranged is
     * masked only when no ranged weapon with usable ammo is carried (range and
     * cooldown are ignored), engage still requires the legacy melee flag, and
     * retreat is suppressed as a fallback when this mask blocks the highest
     * logit attack role and another non-retreat role remains allowed.
     */
    private boolean weaponAvailabilityMaskArmedNoRetreat;
    /** Stage 2: per scope+slot zero-damage decision streak state {episode, streak, seenEnemy}. */
    private final java.util.Map<String, int[]> zeroDamageStreakStates =
            new java.util.HashMap<>();
    /** Subset of the existing 109 v5 features used by the learned stall detector. */
    public static final int[] STALL_DETECTOR_DEFAULT_FEATURES = {
            0, 1, 2, 6, 7, 8, 11, 12, 17, 25, 26, 27, 28, 30, 35, 36, 37,
            38, 39, 61, 63, 64, 70, 71, 74, 75, 76, 81, 86, 93, 96, 97,
            98, 99, 100, 101, 108
    };
    private final java.util.Map<String, StallBreakState> stallBreakStates =
            new java.util.HashMap<>();
    /** Optional dense-centroid prototype role head (weights flag). When
     * present, role logits are cosine similarities between the standardized
     * raw feature vector (order/history blocks zeroed) and per-role
     * prototypes, replacing the NN role head. Destination head unchanged. */
    private double[] protoMean;
    private double[] protoStd;
    private double[][] protoVectors;
    /** Optional OG-PPO option head with low-rank, zero-gate head corrections. */
    private boolean ogppoEnabled;
    private int ogppoOptions;
    private int ogppoRank;
    private double[] ogppoOptionBias = new double[0];
    private double[][] ogppoOptionWeights = new double[0][];
    private double[] ogppoGate = new double[0];
    private double[][] ogppoRoleU = new double[0][];
    private double[][][] ogppoRoleV = new double[0][][];
    private double[][] ogppoDestU = new double[0][];
    private double[][][] ogppoDestV = new double[0][][];
    private double ogppoOptionEpsilon = 0.2;
    private double ogppoOptionTemperature = 1.0;
    private long[] ogppoTimingOptionCounts = new long[0];

    private static final class CondAllowState {
        boolean seenRangedWeapon;
        int burstRemaining;
        int cooldownRemaining;
    }

    /** Per-slot episode state for the stall-breaker. Server thread only. */
    private static final class StallBreakState {
        int episode = Integer.MIN_VALUE;
        String lastRole;
        int zeroDamageStreak;
        UUID lastTargetUuid;
        float lastTargetHealth;
        int targetHpStallStreak;
        double lastMaidHp = Double.NaN;
        int burstRemaining;
        int cooldownRemaining;
        int engageDecisionsUsed;
    }
    private int[] hiddenLayers = new int[0];
    private int roleCount;
    private double[][][] layerWeights = new double[0][][];
    private double[][] layerBiases = new double[0][];
    private double[][] wr, wd;
    private double[] br, bd;

    // Server-thread-only inference timing / order-keep counters.
    private long timingDecisions;
    private long timingMaidDecisions;
    private long timingFeatureNanos;
    private long timingForwardNanos;
    private long timingModelNanos;
    private long keptExistingOrders;

    private final CommanderScope scope;

    public NeuralCommander2(CommanderScope scope) { this.scope = scope; }
    public CommanderScope scope() { return scope; }
    public int decisionIntervalTicks() { return decisionIntervalTicks; }
    public String weightsFile() { return weightsFile; }
    public double explorationEpsilon() { return explorationEpsilon; }
    public double explorationTemperature() { return explorationTemperature; }
    public long explorationSeed() { return explorationSeed; }
    public boolean trajectoryLogging() { return trajectoryLogging; }

    /** Select the decision interval and weights file used on the next enable. */
    public void configure(int decisionIntervalTicks, String weightsFile) {
        configure(decisionIntervalTicks, weightsFile, 0.0, 0.0);
    }

    /**
     * Configure greedy inference when {@code explorationEpsilon <= 0}, or
     * mask-respecting uniform role exploration plus RL trajectory logging when
     * a positive epsilon is supplied.
     */
    public void configure(int decisionIntervalTicks, String weightsFile,
                          double explorationEpsilon) {
        configure(decisionIntervalTicks, weightsFile, explorationEpsilon, 0.0);
    }

    /**
     * Configure greedy inference when both exploration knobs are zero. A
     * positive epsilon selects uniform exploration among mask-valid roles; a
     * positive temperature samples mask-valid roles from softmax(logits/T).
     * Either stochastic mode logs RL trajectory rows with action logprobs.
     */
    public void configure(int decisionIntervalTicks, String weightsFile,
                          double explorationEpsilon, double explorationTemperature) {
        configure(decisionIntervalTicks, weightsFile, explorationEpsilon,
                explorationTemperature, -1L);
    }

    /**
     * Same as the four-argument configure, with an optional deterministic
     * seed for the exploration RNG (negative keeps the default time-seeded
     * stream). Used to pair collection seeds across experiment arms.
     */
    public void configure(int decisionIntervalTicks, String weightsFile,
                          double explorationEpsilon, double explorationTemperature,
                          long explorationSeed) {
        this.decisionIntervalTicks = Math.max(1, decisionIntervalTicks);
        this.weightsFile = weightsFile == null || weightsFile.isBlank()
                ? DEFAULT_WEIGHTS_FILE : weightsFile;
        this.explorationEpsilon = Math.max(0.0, Math.min(1.0, explorationEpsilon));
        this.explorationTemperature = Double.isFinite(explorationTemperature)
                ? Math.max(0.0, Math.min(10.0, explorationTemperature)) : 0.0;
        this.trajectoryLogging = this.explorationEpsilon > 0.0
                || this.explorationTemperature > 0.0;
        this.explorationSeed = explorationSeed;
        if (explorationSeed >= 0L) {
            this.explorationRandom = new java.util.Random(explorationSeed);
        }
    }

    public boolean setEnabled(boolean enabled) {
        if (enabled && !loadWeights()) return false;
        boolean wasEnabled = this.enabled;
        this.enabled = enabled;
        if (!enabled && wasEnabled) logTimingSummary();
        if (!enabled) {
            timingDecisions = 0;
            timingMaidDecisions = 0;
            timingFeatureNanos = 0;
            timingForwardNanos = 0;
            timingModelNanos = 0;
            keptExistingOrders = 0;
        }
        MaidMind.LOGGER.info("[NeuralCommander2] enabled={} roles={} interval={} weights={} schema={} epsilon={} temperature={} rlTrajectory={}",
                enabled, roleCount, decisionIntervalTicks, weightsFile, schema,
                explorationEpsilon, explorationTemperature, trajectoryLogging);
        return true;
    }
    public boolean isEnabled() { return enabled; }
    public long decisionIndex() { return decisionIndex; }

    private boolean loadWeights() {
        try {
            Path path = Path.of(weightsFile);
            JsonObject root = new Gson().fromJson(Files.readString(path), JsonObject.class);
            if (root == null) throw new IllegalStateException("empty weights file");
            roles = strings(root.getAsJsonArray("roles"));
            if (roles.length == 0) throw new IllegalStateException("no roles in weights");
            for (String role : roles) {
                boolean known = false;
                for (String candidate : KNOWN_ROLES) {
                    if (candidate.equals(role)) { known = true; break; }
                }
                if (!known) throw new IllegalStateException("unknown role " + role);
            }
            schema = root.has("schema")
                    ? root.get("schema").getAsString() : CommanderNn2Features.SCHEMA;
            inputFeatureCount = switch (schema) {
                case CommanderNn2Features.SCHEMA_V5_UNITVEC -> CommanderNn2Features.FEATURE_COUNT_V5_UNITVEC;
                case CommanderNn2Features.SCHEMA_V7 -> CommanderNn2Features.FEATURE_COUNT_V7;
                case CommanderNn2Features.SCHEMA_V6 -> CommanderNn2Features.FEATURE_COUNT_V6;
                case CommanderNn2Features.SCHEMA_V5 -> CommanderNn2Features.FEATURE_COUNT_V5;
                case CommanderNn2Features.SCHEMA_V4 -> CommanderNn2Features.FEATURE_COUNT_V4;
                default -> CommanderNn2Features.FEATURE_COUNT;
            };
            zeroHistoryInputs = root.has("zero_history_inputs")
                    && root.get("zero_history_inputs").getAsBoolean();
            pureFallbackBan = root.has("pure_fallback_ban")
                    && root.get("pure_fallback_ban").isJsonPrimitive()
                    && root.get("pure_fallback_ban").getAsJsonPrimitive().isBoolean()
                    && root.get("pure_fallback_ban").getAsBoolean();
            conditionalEngageAllow = root.has("conditional_engage_allow")
                    && root.get("conditional_engage_allow").isJsonPrimitive()
                    && root.get("conditional_engage_allow").getAsJsonPrimitive().isBoolean()
                    && root.get("conditional_engage_allow").getAsBoolean();
            condAllowStates.clear();
            stallBreakEngage = false;
            stallTriggerMode = "zero_damage_while_ranged";
            stallStagnationDecisions = 2;
            stallBurstDecisions = 4;
            stallCooldownDecisions = 8;
            stallMaxEngageDecisionsPerEpisode = 8;
            stallMinMaidHpFraction = 0.4;
            stallMaxTargetDistance = 24.0;
            stallAbortOnMaidHpDrop = true;
            stallEngageLogitBonus = 30.0;
            stallEngageLogitScale = 1.0;
            stallEngageLogitPenalty = 0.0;
            stallUseLearnedDetector = false;
            stallDetectorFeatureIndices = STALL_DETECTOR_DEFAULT_FEATURES.clone();
            stallDetectorMean = new double[0];
            stallDetectorStd = new double[0];
            stallDetectorWeights = new double[0];
            stallDetectorBias = 0.0;
            stallDetectorThreshold = 0.5;
            stallTrainingLogPath = "";
            policyDataLogPath = "";
            adaptiveCellRefinement = false;
            weaponAvailabilityMask = false;
            weaponAvailabilityMaskArmedNoRetreat = false;
            zeroDamageStreakStates.clear();
            stallBreakStates.clear();
            if (root.has("stall_break_engage")
                    && root.get("stall_break_engage").isJsonObject()) {
                JsonObject stall = root.getAsJsonObject("stall_break_engage");
                stallBreakEngage = !stall.has("enabled")
                        || stall.get("enabled").getAsBoolean();
                if (stall.has("training_log")) {
                    stallTrainingLogPath = stall.get("training_log").getAsString();
                }
                if (stall.has("feature_indices")) {
                    JsonArray idxArray = stall.getAsJsonArray("feature_indices");
                    stallDetectorFeatureIndices = new int[idxArray.size()];
                    for (int i = 0; i < idxArray.size(); i++) {
                        int index = idxArray.get(i).getAsInt();
                        if (index < 0 || index >= inputFeatureCount) {
                            throw new IllegalStateException(
                                    "stall detector feature index out of range: " + index);
                        }
                        stallDetectorFeatureIndices[i] = index;
                    }
                }
                if (stall.has("detector") && stall.get("detector").isJsonObject()) {
                    JsonObject detector = stall.getAsJsonObject("detector");
                    String type = detector.has("type")
                            ? detector.get("type").getAsString() : "rule";
                    if ("learned".equals(type)) {
                        stallUseLearnedDetector = true;
                        if (detector.has("feature_indices")) {
                            JsonArray idxArray = detector.getAsJsonArray("feature_indices");
                            stallDetectorFeatureIndices = new int[idxArray.size()];
                            for (int i = 0; i < idxArray.size(); i++) {
                                int index = idxArray.get(i).getAsInt();
                                if (index < 0 || index >= inputFeatureCount) {
                                    throw new IllegalStateException(
                                            "stall detector feature index out of range: " + index);
                                }
                                stallDetectorFeatureIndices[i] = index;
                            }
                        }
                        stallDetectorMean = vector(detector.getAsJsonArray("mean"));
                        stallDetectorStd = vector(detector.getAsJsonArray("std"));
                        stallDetectorWeights = vector(detector.getAsJsonArray("weights"));
                        stallDetectorBias = detector.has("bias")
                                ? detector.get("bias").getAsDouble() : 0.0;
                        stallDetectorThreshold = detector.has("threshold")
                                ? detector.get("threshold").getAsDouble() : 0.5;
                        int n = stallDetectorFeatureIndices.length;
                        if (n <= 0 || stallDetectorMean.length != n
                                || stallDetectorStd.length != n
                                || stallDetectorWeights.length != n) {
                            throw new IllegalStateException(
                                    "stall detector dimension mismatch: features=" + n
                                            + " mean=" + stallDetectorMean.length
                                            + " std=" + stallDetectorStd.length
                                            + " weights=" + stallDetectorWeights.length);
                        }
                    } else if (!"rule".equals(type)) {
                        throw new IllegalStateException(
                                "unknown stall detector type " + type);
                    }
                }
                if (stall.has("trigger_mode")) {
                    stallTriggerMode = stall.get("trigger_mode").getAsString();
                }
                if (!stallTriggerMode.equals("zero_damage_while_ranged")
                        && !stallTriggerMode.equals("target_hp_stall")) {
                    throw new IllegalStateException(
                            "unknown stall_break_engage trigger_mode " + stallTriggerMode);
                }
                if (stall.has("stagnation_decisions")) {
                    stallStagnationDecisions = Math.max(1,
                            stall.get("stagnation_decisions").getAsInt());
                }
                if (stall.has("burst_decisions")) {
                    stallBurstDecisions = Math.max(1,
                            stall.get("burst_decisions").getAsInt());
                }
                if (stall.has("cooldown_decisions")) {
                    stallCooldownDecisions = Math.max(0,
                            stall.get("cooldown_decisions").getAsInt());
                }
                if (stall.has("max_engage_decisions_per_episode")) {
                    stallMaxEngageDecisionsPerEpisode = Math.max(0,
                            stall.get("max_engage_decisions_per_episode").getAsInt());
                }
                if (stall.has("min_maid_hp_fraction")) {
                    stallMinMaidHpFraction = Math.max(0.0, Math.min(1.0,
                            stall.get("min_maid_hp_fraction").getAsDouble()));
                }
                if (stall.has("max_target_distance")) {
                    stallMaxTargetDistance = Math.max(0.0,
                            stall.get("max_target_distance").getAsDouble());
                }
                if (stall.has("abort_on_maid_hp_drop")) {
                    stallAbortOnMaidHpDrop = stall.get("abort_on_maid_hp_drop").getAsBoolean();
                }
                if (stall.has("engage_logit_bonus")) {
                    stallEngageLogitBonus = stall.get("engage_logit_bonus").getAsDouble();
                }
                if (stall.has("engage_logit_scale")) {
                    double scale = stall.get("engage_logit_scale").getAsDouble();
                    if (!Double.isFinite(scale) || scale < 0.0) {
                        throw new IllegalStateException(
                                "engage_logit_scale must be a finite non-negative number");
                    }
                    stallEngageLogitScale = scale;
                }
                if (stall.has("engage_logit_penalty")) {
                    double penalty = stall.get("engage_logit_penalty").getAsDouble();
                    if (!Double.isFinite(penalty) || penalty < 0.0) {
                        throw new IllegalStateException(
                                "engage_logit_penalty must be a finite non-negative number");
                    }
                    stallEngageLogitPenalty = penalty;
                }
            }
            if (root.has("policy_data_log") && root.get("policy_data_log").isJsonPrimitive()) {
                policyDataLogPath = root.get("policy_data_log").getAsString();
            }
            adaptiveCellRefinement = root.has("adaptive_cell_refinement")
                    && root.get("adaptive_cell_refinement").isJsonPrimitive()
                    && root.get("adaptive_cell_refinement").getAsJsonPrimitive().isBoolean()
                    && root.get("adaptive_cell_refinement").getAsBoolean();
            weaponAvailabilityMask = root.has("weapon_availability_mask")
                    && root.get("weapon_availability_mask").isJsonPrimitive()
                    && root.get("weapon_availability_mask").getAsJsonPrimitive().isBoolean()
                    && root.get("weapon_availability_mask").getAsBoolean();
            if (root.has("weapon_availability_mask_mode")) {
                String maskMode = root.get("weapon_availability_mask_mode").getAsString();
                if ("armed_no_retreat".equals(maskMode)) {
                    weaponAvailabilityMaskArmedNoRetreat = true;
                } else if (!"legacy".equals(maskMode)) {
                    throw new IllegalStateException(
                            "unknown weapon_availability_mask_mode " + maskMode);
                }
            }
            protoMean = null;
            protoStd = null;
            protoVectors = null;
            if (root.has("prototype_role_head")
                    && root.get("prototype_role_head").isJsonObject()) {
                JsonObject proto = root.getAsJsonObject("prototype_role_head");
                protoMean = vector(proto.getAsJsonArray("mean"));
                protoStd = vector(proto.getAsJsonArray("std"));
                protoVectors = matrix(proto.getAsJsonArray("prototypes"));
            }
            ogppoEnabled = false;
            ogppoOptions = 0;
            ogppoRank = 0;
            ogppoOptionBias = new double[0];
            ogppoOptionWeights = new double[0][];
            ogppoGate = new double[0];
            ogppoRoleU = new double[0][];
            ogppoRoleV = new double[0][][];
            ogppoDestU = new double[0][];
            ogppoDestV = new double[0][][];
            ogppoOptionEpsilon = 0.2;
            ogppoOptionTemperature = 1.0;
            ogppoTimingOptionCounts = new long[0];
            if (root.has("ogppo") && root.get("ogppo").isJsonObject()) {
                JsonObject og = root.getAsJsonObject("ogppo");
                ogppoOptions = og.get("num_options").getAsInt();
                ogppoRank = og.get("rank").getAsInt();
                if (ogppoOptions <= 0 || ogppoRank <= 0) {
                    throw new IllegalStateException("ogppo options/rank must be positive");
                }
                ogppoOptionBias = vector(og.getAsJsonArray("option_bias"));
                if (ogppoOptionBias.length != ogppoOptions) {
                    throw new IllegalStateException("ogppo option_bias dimension mismatch");
                }
                ogppoOptionWeights = matrix(og.getAsJsonArray("option_weights"));
                ogppoGate = new double[]{og.get("option_gate").getAsDouble()};
                if (!Double.isFinite(ogppoGate[0])) {
                    throw new IllegalStateException("ogppo option_gate must be finite");
                }
                ogppoRoleU = matrix(og.getAsJsonArray("role_u"));
                ogppoDestU = matrix(og.getAsJsonArray("dest_u"));
                ogppoRoleV = tensor3d(og.getAsJsonArray("role_v"));
                ogppoDestV = tensor3d(og.getAsJsonArray("dest_v"));
                if (og.has("option_epsilon")) {
                    ogppoOptionEpsilon = Math.max(0.0, Math.min(1.0,
                            og.get("option_epsilon").getAsDouble()));
                }
                if (og.has("option_temperature")) {
                    double t = og.get("option_temperature").getAsDouble();
                    ogppoOptionTemperature = Double.isFinite(t) && t > 0.0 ? t : 1.0;
                }
                ogppoEnabled = true;
                ogppoTimingOptionCounts = new long[ogppoOptions];
            }
            int declaredInput = root.has("input_dim") ? root.get("input_dim").getAsInt()
                    : inputFeatureCount;
            if (declaredInput != inputFeatureCount) {
                throw new IllegalStateException("schema " + schema + " expects "
                        + inputFeatureCount + " inputs but weights declare " + declaredInput);
            }

            List<double[][]> weights = new ArrayList<>();
            List<double[]> biases = new ArrayList<>();
            int layerIndex = 1;
            while (root.has("W" + layerIndex)) {
                double[][] w = matrix(root.getAsJsonArray("W" + layerIndex));
                double[] b = vector(root.getAsJsonArray("b" + layerIndex));
                if (!root.has("b" + layerIndex)) {
                    throw new IllegalStateException("missing b" + layerIndex);
                }
                if (w.length == 0 || b.length == 0) {
                    throw new IllegalStateException("empty layer " + layerIndex);
                }
                if (w.length != (layerIndex == 1 ? inputFeatureCount : weights.get(layerIndex - 2)[0].length)) {
                    throw new IllegalStateException("layer " + layerIndex + " input dim mismatch");
                }
                int width = b.length;
                for (double[] row : w) {
                    if (row.length != width) {
                        throw new IllegalStateException("layer " + layerIndex + " hidden dim mismatch");
                    }
                }
                weights.add(w);
                biases.add(b);
                layerIndex++;
            }
            if (weights.isEmpty()) throw new IllegalStateException("no hidden layers in weights");
            layerWeights = weights.toArray(new double[0][][]);
            layerBiases = biases.toArray(new double[0][]);
            hiddenLayers = new int[layerBiases.length];
            for (int i = 0; i < layerBiases.length; i++) hiddenLayers[i] = layerBiases[i].length;

            int lastHidden = hiddenLayers[hiddenLayers.length - 1];
            wr = matrix(root.getAsJsonArray("Wr"));
            br = vector(root.getAsJsonArray("br"));
            wd = matrix(root.getAsJsonArray("Wd"));
            bd = vector(root.getAsJsonArray("bd"));
            roleCount = roles.length;
            if (wr.length != lastHidden || br.length != roleCount) {
                throw new IllegalStateException("role head dimension mismatch");
            }
            if (wd.length != lastHidden || bd.length != roleCount * 2) {
                throw new IllegalStateException("destination head dimension mismatch");
            }
            for (double[] row : wr) {
                if (row.length != roleCount) throw new IllegalStateException("Wr dim mismatch");
            }
            for (double[] row : wd) {
                if (row.length != roleCount * 2) throw new IllegalStateException("Wd dim mismatch");
            }
            if (ogppoEnabled) {
                if (ogppoOptionWeights.length != lastHidden) {
                    throw new IllegalStateException("ogppo option_weights dim mismatch");
                }
                for (double[] row : ogppoOptionWeights) {
                    if (row.length != ogppoOptions) {
                        throw new IllegalStateException("ogppo option_weights width mismatch");
                    }
                }
                if (ogppoRoleU.length != lastHidden || ogppoDestU.length != lastHidden) {
                    throw new IllegalStateException("ogppo U dim mismatch");
                }
                for (double[] row : ogppoRoleU) {
                    if (row.length != ogppoRank) throw new IllegalStateException("ogppo role_u dim mismatch");
                }
                for (double[] row : ogppoDestU) {
                    if (row.length != ogppoRank) throw new IllegalStateException("ogppo dest_u dim mismatch");
                }
                if (ogppoRoleV.length != ogppoOptions || ogppoDestV.length != ogppoOptions) {
                    throw new IllegalStateException("ogppo V option dim mismatch");
                }
                for (int k = 0; k < ogppoOptions; k++) {
                    if (ogppoRoleV[k].length != ogppoRank || ogppoDestV[k].length != ogppoRank) {
                        throw new IllegalStateException("ogppo V rank dim mismatch");
                    }
                    for (double[] row : ogppoRoleV[k]) {
                        if (row.length != roleCount) throw new IllegalStateException("ogppo role_v dim mismatch");
                    }
                    for (double[] row : ogppoDestV[k]) {
                        if (row.length != roleCount * 2) throw new IllegalStateException("ogppo dest_v dim mismatch");
                    }
                }
            }
            if (protoVectors != null && (protoMean.length != inputFeatureCount
                    || protoStd.length != inputFeatureCount
                    || protoVectors.length != roleCount)) {
                throw new IllegalStateException("prototype role head dimension mismatch");
            }
            for (double[] row : protoVectors == null ? new double[0][] : protoVectors) {
                if (row.length != inputFeatureCount) {
                    throw new IllegalStateException("prototype row dim mismatch");
                }
            }
            MaidMind.LOGGER.info(
                    "[NeuralCommander2] weights loaded: file={} schema={} inputs={} hidden={} "
                            + "roles={} zeroHistoryInputs={} pureFallbackBan={} "
                            + "conditionalEngageAllow={} prototypeRoleHead={} "
                            + "stallBreakEngage={} stallMode={} stallStagnation={} "
                            + "stallBurst={} stallCooldown={} stallEpisodeCap={} "
                            + "stallDetector={} stallTrainingLog={} adaptiveCellRefinement={} "
                            + "ogppoEnabled={} ogppoOptions={} ogppoRank={} ogppoGate={} ogppoOptionEpsilon={}",
                    weightsFile, schema, inputFeatureCount, List.of(hiddenLayers), List.of(roles),
                    zeroHistoryInputs, pureFallbackBan, conditionalEngageAllow,
                    protoVectors != null, stallBreakEngage, stallTriggerMode,
                    stallStagnationDecisions, stallBurstDecisions, stallCooldownDecisions,
                    stallMaxEngageDecisionsPerEpisode,
                    stallUseLearnedDetector ? "learned" : "rule",
                    stallTrainingLogPath.isEmpty() ? "off" : stallTrainingLogPath,
                    adaptiveCellRefinement,
                    ogppoEnabled, ogppoOptions, ogppoRank,
                    ogppoGate.length > 0 ? ogppoGate[0] : 0.0, ogppoOptionEpsilon);
            return true;
        } catch (Exception e) {
            MaidMind.LOGGER.warn("[NeuralCommander2] weights load failed file={}: {}",
                    weightsFile, e.toString());
            return false;
        }
    }

    private static double[][] matrix(JsonArray a) {
        double[][] m = new double[a.size()][];
        for (int i = 0; i < a.size(); i++) m[i] = vector(a.get(i).getAsJsonArray());
        return m;
    }
    private static double[][][] tensor3d(JsonArray a) {
        double[][][] t = new double[a.size()][][];
        for (int i = 0; i < a.size(); i++) t[i] = matrix(a.get(i).getAsJsonArray());
        return t;
    }
    private static double[] vector(JsonArray a) {
        double[] v = new double[a.size()];
        for (int i = 0; i < a.size(); i++) v[i] = a.get(i).getAsDouble();
        return v;
    }
    private static String[] strings(JsonArray a) {
        String[] out = new String[a.size()];
        for (int i = 0; i < a.size(); i++) out[i] = a.get(i).getAsString();
        return out;
    }

    public void tick(MinecraftServer server) {
        if (!enabled || server == null) return;
        long now = server.overworld().getGameTime();
        if (now < nextDecisionTick) return;
        nextDecisionTick = now + decisionIntervalTicks;
        for (ServerLevel level : server.getAllLevels()) decide(level, now);
    }

    private void decide(ServerLevel level, long now) {
        if (scope != null && !scope.appliesTo(level)) return;
        List<EntityMaid> maids = new ArrayList<>();
        List<LivingEntity> registeredEnemies = new ArrayList<>();
        if (scope != null) {
            for (UUID id : scope.memberIds()) {
                Entity entity = level.getEntity(id);
                if (entity instanceof EntityMaid maid && maid.isAlive() && !maid.isRemoved()) {
                    maids.add(maid);
                }
                if (entity instanceof LivingEntity living && living.isAlive() && !living.isRemoved()
                        && (living instanceof Enemy
                                || living.getType().getCategory() == net.minecraft.world.entity.MobCategory.MONSTER)) {
                    registeredEnemies.add(living);
                }
            }
        } else {
            AABB scanBox = new AABB(-64, level.getMinBuildHeight(), -64, 64,
                    level.getMaxBuildHeight(), 64);
            maids = level.getEntitiesOfClass(EntityMaid.class, scanBox,
                    maid -> maid.isAlive() && !maid.isRemoved());
        }
        if (maids.isEmpty()) return;
        maids.sort(Comparator.comparing(maid -> maid.getUUID().toString()));
        Vec3 centroid = Vec3.ZERO;
        for (EntityMaid maid : maids) centroid = centroid.add(maid.position());
        centroid = centroid.scale(1.0 / maids.size());
        final Vec3 squadCentroid = centroid;
        List<LivingEntity> enemies = scope != null
                ? registeredEnemies
                : level.getEntitiesOfClass(LivingEntity.class,
                        new AABB(centroid, centroid).inflate(ENEMY_SCAN_RADIUS),
                        e -> (e instanceof Enemy
                                || e.getType().getCategory() == net.minecraft.world.entity.MobCategory.MONSTER)
                                && e.isAlive() && !e.isRemoved());
        enemies.sort(Comparator.comparingDouble((LivingEntity e) -> e.distanceToSqr(squadCentroid))
                .thenComparing(e -> e.getUUID().toString()));
        LivingEntity squadTarget = enemies.isEmpty() ? null : enemies.get(0);

        CommanderFeatures.DecisionFeatures decisionFeatures =
                CommanderFeatures.compute(level, scope, maids, enemies,
                        adaptiveCellRefinement);

        String scopeId = scope == null ? "global" : scope.id();
        long recordDecisionIndex = decisionIndex;
        List<MaidTrajectory> trajectoryRows = trajectoryLogging ? new ArrayList<>() : null;
        CommanderOutcomeStats.INSTANCE.beginDecision(scopeId, decisionIndex, now);
        for (int maidIndex = 0; maidIndex < maids.size(); maidIndex++) {
            EntityMaid maid = maids.get(maidIndex);
            try {
                MaidTrajectory row = issueForMaid(
                        maid, maidIndex, scopeId, maids, enemies, squadTarget,
                        decisionFeatures, now);
                if (trajectoryRows != null && row != null) trajectoryRows.add(row);
            } catch (RuntimeException e) {
                MaidMind.LOGGER.warn("[NeuralCommander2] decision failed for maid {}: {}",
                        maid.getUUID(), e.toString());
            }
        }
        timingDecisions++;
        decisionIndex++;
        CommanderOutcomeStats.INSTANCE.endDecision();
        if (trajectoryRows != null) {
            appendTrajectoryRecord(level, now, scopeId, recordDecisionIndex,
                    maids, enemies, squadTarget, decisionFeatures, trajectoryRows);
        }
    }

    private static final class MaidTrajectory {
        final EntityMaid maid;
        final String role;
        final CommanderCommand command;
        final CommanderController.Status status;
        final double[] baseFeatures;
        final double[] riskFeatures;
        final CommanderNn2Outcome.Snapshot outcome;
        final CommanderNn2History.Snapshot history;
        final boolean explored;
        final List<String> allowedRoles;
        final double roleLogprob;
        final double[] destinationMean;
        final double[] destinationOffset;
        final double destinationLogprob;
        final double explorationTemperature;
        final int option;
        final double optionLogprob;
        final double[] inputFeatures;

        MaidTrajectory(EntityMaid maid, String role, CommanderCommand command,
                       CommanderController.Status status, double[] baseFeatures,
                       double[] riskFeatures, CommanderNn2Outcome.Snapshot outcome,
                       CommanderNn2History.Snapshot history, boolean explored,
                       List<String> allowedRoles, double roleLogprob,
                       double[] destinationMean, double[] destinationOffset,
                       double destinationLogprob, double explorationTemperature,
                       int option, double optionLogprob, double[] inputFeatures) {
            this.maid = maid;
            this.role = role;
            this.command = command;
            this.status = status;
            this.baseFeatures = baseFeatures;
            this.riskFeatures = riskFeatures;
            this.outcome = outcome;
            this.history = history;
            this.explored = explored;
            this.allowedRoles = allowedRoles;
            this.roleLogprob = roleLogprob;
            this.destinationMean = destinationMean;
            this.destinationOffset = destinationOffset;
            this.destinationLogprob = destinationLogprob;
            this.explorationTemperature = explorationTemperature;
            this.option = option;
            this.optionLogprob = optionLogprob;
            this.inputFeatures = inputFeatures;
        }
    }

    private MaidTrajectory issueForMaid(EntityMaid maid, int maidIndex, String scopeId,
                              List<EntityMaid> maids,
                              List<LivingEntity> enemies, LivingEntity squadTarget,
                              CommanderFeatures.DecisionFeatures decisionFeatures, long now) {
        long maidStart = System.nanoTime();
        long featureStart = maidStart;
        int livingEnemies = 0;
        if (enemies != null) {
            for (LivingEntity enemy : enemies) {
                if (enemy != null && enemy.isAlive() && !enemy.isRemoved()) livingEnemies++;
            }
        }
        boolean usesHistory = inputFeatureCount == CommanderNn2Features.FEATURE_COUNT_V4
                || inputFeatureCount == CommanderNn2Features.FEATURE_COUNT_V5
                || inputFeatureCount == CommanderNn2Features.FEATURE_COUNT_V5_UNITVEC
                || inputFeatureCount == CommanderNn2Features.FEATURE_COUNT_V6
                || inputFeatureCount == CommanderNn2Features.FEATURE_COUNT_V7;
        CommanderNn2History.Snapshot history = null;
        if (usesHistory) {
            history = CommanderNn2History.snapshot(maid, now, livingEnemies);
        }
        java.util.UUID featureTargetUuid = squadTarget == null ? null : squadTarget.getUUID();
        double[] baseX = CommanderNn2Features.build(
                maid, maids, enemies, decisionFeatures, featureTargetUuid);
        double[] riskFeatures = CommanderNn2Features.buildRiskFeatures(
                maid, maids, enemies, decisionFeatures, featureTargetUuid);
        CommanderNn2Outcome.Snapshot outcome = CommanderNn2Outcome.snapshot(maid);
        double[] x;
        double[] availability = null;
        int stagnationStreak = 0;
        if (inputFeatureCount == CommanderNn2Features.FEATURE_COUNT_V7 || weaponAvailabilityMask) {
            stagnationStreak = updateZeroDamageStreak(scopeId, maidIndex, maid, enemies,
                    history, now);
            availability = CommanderNn2Features.buildAvailabilityFeatures(
                    maid, enemies, null, stagnationStreak);
        }
        if (inputFeatureCount == CommanderNn2Features.FEATURE_COUNT_V7) {
            x = CommanderNn2Features.appendV7(
                    baseX, history.features, riskFeatures, availability);
        } else if (inputFeatureCount == CommanderNn2Features.FEATURE_COUNT_V6) {
            x = CommanderNn2Features.appendV6(baseX, history.features, riskFeatures,
                    outcome.features);
        } else if (inputFeatureCount == CommanderNn2Features.FEATURE_COUNT_V5_UNITVEC) {
            double[] unitVecExtra = CommanderNn2Features.buildUnitVecExtra(
                    maid, enemies, featureTargetUuid);
            x = CommanderNn2Features.appendV5UnitVec(
                    baseX, history.features, riskFeatures, unitVecExtra);
        } else if (inputFeatureCount == CommanderNn2Features.FEATURE_COUNT_V5) {
            x = CommanderNn2Features.appendV5(baseX, history.features, riskFeatures);
        } else if (inputFeatureCount == CommanderNn2Features.FEATURE_COUNT_V4) {
            x = CommanderNn2Features.appendHistory(baseX, history.features);
        } else {
            x = baseX;
        }
        // The stall detector takes a subset of the full 109-feature v5 vector
        // before the candidate-A zero_history_inputs ablation clears 85-100.
        double[] stallInputFull = null;
        if (stallBreakEngage && x.length >= CommanderNn2Features.FEATURE_COUNT_V5
                && (stallUseLearnedDetector || !stallTrainingLogPath.isEmpty())) {
            stallInputFull = x.clone();
        }
        if (zeroHistoryInputs && x.length >= CommanderNn2Features.FEATURE_COUNT_V4) {
            // History ablation: zero the 16-value previous-decision block at inference
            // exactly as it was zeroed during training (indices 85-100).
            java.util.Arrays.fill(x, CommanderNn2Features.FEATURE_COUNT,
                    CommanderNn2Features.FEATURE_COUNT_V4, 0.0);
        }
        long featureNanos = System.nanoTime() - featureStart;

        long forwardStart = System.nanoTime();
        double[] h = x;
        for (int layer = 0; layer < layerWeights.length; layer++) {
            double[][] w = layerWeights[layer];
            double[] b = layerBiases[layer];
            int width = b.length;
            double[] next = new double[width];
            for (int j = 0; j < width; j++) {
                double sum = b[j];
                for (int k = 0; k < h.length; k++) sum += h[k] * w[k][j];
                next[j] = Math.tanh(sum);
            }
            h = next;
        }
        double[] logits = new double[roleCount];
        if (protoVectors != null) {
            // Dense-centroid prototype role head: standardize raw features
            // with order (63:71) and history (85:101) blocks zeroed exactly
            // as in the offline validation, L2-normalize, cosine vs
            // per-role prototypes (already L2-normalized).
            double[] v = new double[protoMean.length];
            double norm = 0.0;
            for (int i = 0; i < protoMean.length; i++) {
                double xi = (i >= 63 && i < 71) || (i >= 85 && i < 101) ? 0.0 : x[i];
                v[i] = (xi - protoMean[i]) / protoStd[i];
                norm += v[i] * v[i];
            }
            norm = Math.sqrt(norm);
            if (norm < 1e-12) norm = 1.0;
            for (int r = 0; r < roleCount; r++) {
                double sum = 0.0;
                for (int i = 0; i < protoMean.length; i++) sum += (v[i] / norm) * protoVectors[r][i];
                logits[r] = sum;
            }
        } else {
            for (int r = 0; r < roleCount; r++) {
                double sum = br[r];
                for (int j = 0; j < h.length; j++) sum += h[j] * wr[j][r];
                logits[r] = sum;
            }
        }
        int chosenOption = 0;
        double optionLogprob = 0.0;
        double[] destCorrection = new double[roleCount * 2];
        if (ogppoEnabled) {
            double optTemp = ogppoOptionTemperature > 0.0 ? ogppoOptionTemperature : 1.0;
            double[] optLogits = new double[ogppoOptions];
            double maxOpt = Double.NEGATIVE_INFINITY;
            for (int k = 0; k < ogppoOptions; k++) {
                double sum = ogppoOptionBias[k];
                for (int j = 0; j < h.length; j++) sum += h[j] * ogppoOptionWeights[j][k];
                optLogits[k] = sum;
                if (sum > maxOpt) maxOpt = sum;
            }
            double[] optProbs = new double[ogppoOptions];
            double optTotal = 0.0;
            for (int k = 0; k < ogppoOptions; k++) {
                optProbs[k] = Math.exp((optLogits[k] - maxOpt) / optTemp);
                optTotal += optProbs[k];
            }
            if (trajectoryLogging) {
                if (explorationRandom.nextDouble() < ogppoOptionEpsilon) {
                    chosenOption = explorationRandom.nextInt(ogppoOptions);
                } else {
                    double draw = explorationRandom.nextDouble() * optTotal;
                    chosenOption = ogppoOptions - 1;
                    double cumulative = 0.0;
                    for (int k = 0; k < ogppoOptions; k++) {
                        cumulative += optProbs[k];
                        if (draw <= cumulative) { chosenOption = k; break; }
                    }
                }
                double baseSelected = optProbs[chosenOption] / optTotal;
                double mixed = (1.0 - ogppoOptionEpsilon) * baseSelected
                        + ogppoOptionEpsilon / ogppoOptions;
                optionLogprob = Math.log(Math.max(1e-300, mixed));
            } else {
                for (int k = 1; k < ogppoOptions; k++) {
                    if (optLogits[k] > optLogits[chosenOption]) chosenOption = k;
                }
                optTotal = Math.max(optTotal, 1e-300);
                optionLogprob = Math.log(Math.max(1e-300,
                        optProbs[chosenOption] / optTotal));
            }
            if (ogppoTimingOptionCounts.length == ogppoOptions) {
                ogppoTimingOptionCounts[chosenOption]++;
            }
            double gate = ogppoGate.length > 0 ? ogppoGate[0] : 0.0;
            if (gate != 0.0) {
                double[] roleA = new double[ogppoRank];
                double[] destA = new double[ogppoRank];
                for (int l = 0; l < ogppoRank; l++) {
                    double sr = 0.0;
                    double sd = 0.0;
                    for (int j = 0; j < h.length; j++) {
                        sr += h[j] * ogppoRoleU[j][l];
                        sd += h[j] * ogppoDestU[j][l];
                    }
                    roleA[l] = sr;
                    destA[l] = sd;
                }
                for (int r = 0; r < roleCount; r++) {
                    double corr = 0.0;
                    for (int l = 0; l < ogppoRank; l++) {
                        corr += roleA[l] * ogppoRoleV[chosenOption][l][r];
                    }
                    logits[r] += gate * corr;
                }
                for (int d = 0; d < roleCount * 2; d++) {
                    double corr = 0.0;
                    for (int l = 0; l < ogppoRank; l++) {
                        corr += destA[l] * ogppoDestV[chosenOption][l][d];
                    }
                    destCorrection[d] = gate * corr;
                }
            }
        }
        Integer[] order = new Integer[roleCount];
        for (int r = 0; r < roleCount; r++) order[r] = r;
        java.util.Arrays.sort(order, (a, b) -> Double.compare(logits[b], logits[a]));

        CommanderFeatures.MaidFeature maidFeature = decisionFeatures.maid(maid.getUUID());
        CommanderFeatures.ActionMask mask = maidFeature == null ? null : maidFeature.mask();
        LivingEntity target = nearestEnemy(maid, enemies);
        if (target == null) target = squadTarget;

        // Pure fallback-ban ablation: when engage-ranged is ineligible and
        // engage is not the overall top-logit role (first max in roles
        // order, matching np.argmax tie handling), engage is excluded so a
        // masked ranged choice cannot fall back to melee. If ranged is
        // eligible or engage is top-logit, behavior is unchanged.
        int topRole = 0;
        for (int r = 1; r < roleCount; r++) {
            if (logits[r] > logits[topRole]) topRole = r;
        }
        boolean rangedEligible = roleAllowed("engage-ranged", mask, target) && target != null;
        boolean banEngageFallback = pureFallbackBan && !rangedEligible
                && !"engage".equals(roles[topRole]);
        boolean condEngageAllowed = false;
        boolean stallBreakAllowed = false;
        if (stallBreakEngage) {
            stallBreakAllowed = updateStallBreakState(
                    maid, maidIndex, scopeId, maids, mask, target,
                    livingEnemies, now, history, stallInputFull);
            int engageIndex = roleIndex("engage");
            if (stallBreakAllowed && engageIndex >= 0) {
                logits[engageIndex] += stallEngageLogitBonus;
                if (stallEngageLogitPenalty != 0.0) {
                    logits[engageIndex] -= stallEngageLogitPenalty;
                }
                if (stallEngageLogitScale != 1.0) {
                    logits[engageIndex] *= stallEngageLogitScale;
                }
                java.util.Arrays.sort(order,
                        (a, b) -> Double.compare(logits[b], logits[a]));
            }
        } else if (conditionalEngageAllow) {
            condEngageAllowed = updateCondAllowState(
                    maid, maidIndex, scopeId, maids, mask, target, livingEnemies);
            int engageIndex = roleIndex("engage");
            if (condEngageAllowed && engageIndex >= 0) {
                // Undo the br[engage] -= 30 penalty baked into the weights so
                // engage competes normally during the allowance burst.
                logits[engageIndex] += 30.0;
                java.util.Arrays.sort(order,
                        (a, b) -> Double.compare(logits[b], logits[a]));
            }
        }
        boolean[] carriedWeapons = weaponAvailabilityMask && availability != null
                && weaponAvailabilityMaskArmedNoRetreat
                ? CommanderNn2Features.buildCarriedWeaponPresence(maid) : null;
        boolean availabilityBlockedHighest = false;
        if (carriedWeapons != null && order.length > 0) {
            String highestRole = roles[order[0]];
            if (highestRole.equals("engage-ranged") && !carriedWeapons[1]) {
                availabilityBlockedHighest = true;
            } else if (highestRole.equals("engage") && availability[0] < 0.5) {
                availabilityBlockedHighest = true;
            }
        }
        List<Integer> allowedRoles = new ArrayList<>();
        Integer deferredRetreat = null;
        for (int index : order) {
            String role = roles[index];
            if (banEngageFallback && role.equals("engage")) continue;
            if (weaponAvailabilityMask && availability != null) {
                if (carriedWeapons != null) {
                    // Arm A: only true unarmed/ammo-out states mask ranged use;
                    // engage keeps the legacy ready-melee requirement.
                    if (role.equals("engage-ranged") && !carriedWeapons[1]) continue;
                    if (role.equals("engage") && availability[0] < 0.5) continue;
                } else {
                    if (role.equals("engage-ranged") && availability[6] < 0.5) continue;
                    if (role.equals("engage") && availability[0] < 0.5) continue;
                }
            }
            if (stallBreakEngage && !stallBreakAllowed && role.equals("engage")) continue;
            if (conditionalEngageAllow && !condEngageAllowed
                    && role.equals("engage")) continue;
            if (!roleAllowed(role, mask, target)) continue;
            // engage/engage-ranged need a live target; otherwise treat as masked.
            if ((role.equals("engage") || role.equals("engage-ranged")) && target == null) continue;
            if (carriedWeapons != null && availabilityBlockedHighest
                    && role.equals("retreat") && deferredRetreat == null) {
                deferredRetreat = index;
                continue;
            }
            allowedRoles.add(index);
        }
        if (allowedRoles.isEmpty() && deferredRetreat != null) {
            allowedRoles.add(deferredRetreat);
        }
        List<String> allowedRoleNames = new ArrayList<>();
        for (int index : allowedRoles) allowedRoleNames.add(roles[index]);
        int chosen = -1;
        boolean explored = false;
        double chosenLogprob = 0.0;
        if (!allowedRoles.isEmpty()) {
            double maxAllowed = Double.NEGATIVE_INFINITY;
            for (int index : allowedRoles) maxAllowed = Math.max(maxAllowed, logits[index]);
            double baseTemperature = explorationTemperature > 0.0
                    ? explorationTemperature : 1.0;
            double[] probs = new double[allowedRoles.size()];
            double total = 0.0;
            for (int i = 0; i < allowedRoles.size(); i++) {
                probs[i] = Math.exp((logits[allowedRoles.get(i)] - maxAllowed)
                        / baseTemperature);
                total += probs[i];
            }
            int greedyIndex = allowedRoles.get(0);
            double greedyProb = probs[0] / total;
            if (explorationEpsilon > 0.0 && explorationRandom.nextDouble() < explorationEpsilon) {
                chosen = allowedRoles.get(explorationRandom.nextInt(allowedRoles.size()));
                explored = true;
            } else if (explorationTemperature > 0.0) {
                double draw = explorationRandom.nextDouble() * total;
                int sampled = allowedRoles.size() - 1;
                double cumulative = 0.0;
                for (int i = 0; i < allowedRoles.size(); i++) {
                    cumulative += probs[i];
                    if (draw <= cumulative) { sampled = i; break; }
                }
                chosen = allowedRoles.get(sampled);
                explored = chosen != greedyIndex;
            } else {
                chosen = greedyIndex;
                if (explorationEpsilon > 0.0) {
                    explored = false;
                }
            }
            int chosenPosition = allowedRoles.indexOf(chosen);
            double baseProb = chosenPosition < 0 ? 0.0
                    : probs[chosenPosition] / total;
            if (explorationEpsilon > 0.0) {
                // Behavior policy is the epsilon-mixture of the base softmax
                // (temperature or greedy/T=1) and a uniform mask-valid role.
                double mixed = (1.0 - explorationEpsilon) * baseProb
                        + explorationEpsilon / allowedRoles.size();
                chosenLogprob = Math.log(Math.max(1e-300, mixed));
            } else {
                chosenLogprob = Math.log(Math.max(1e-300, baseProb));
            }
        }
        if (chosen < 0) {
            chosen = roleIndex("rally");
            if (chosen < 0) return null;
            chosenLogprob = 0.0;
        }
        String role = roles[chosen];
        double[] destinationMean = new double[2];
        double[] destOffsets = new double[2];
        double destinationLogprob = 0.0;
        for (int k = 0; k < 2; k++) {
            double sum = bd[chosen * 2 + k] + destCorrection[chosen * 2 + k];
            for (int j = 0; j < h.length; j++) {
                sum += h[j] * wd[j][chosen * 2 + k];
            }
            double mean = Double.isFinite(sum) ? Math.max(-4.0, Math.min(4.0, sum)) : 0.0;
            destinationMean[k] = mean;
            if (trajectoryLogging) {
                double sampled = mean + DEST_EXPLORATION_SIGMA * explorationRandom.nextGaussian();
                sampled = Math.max(-4.0, Math.min(4.0, sampled));
                destOffsets[k] = sampled;
                double z = (sampled - mean) / DEST_EXPLORATION_SIGMA;
                destinationLogprob += -0.5 * z * z
                        - Math.log(DEST_EXPLORATION_SIGMA * Math.sqrt(2.0 * Math.PI));
            } else {
                destOffsets[k] = mean;
            }
        }
        Vec3 dest = new Vec3(maid.getX() + destOffsets[0] * 16.0,
                maid.getY(), maid.getZ() + destOffsets[1] * 16.0);
        dest = decisionFeatures.snapDestination(maid, role, dest);
        long forwardNanos = System.nanoTime() - forwardStart;
        long policyInferenceNanos = System.nanoTime() - maidStart;

        CommanderCommand command;
        switch (role) {
            case "engage" -> {
                if (target == null) {
                    command = rallyCommand(maid, dest, now).withRole("rally");
                    role = "rally";
                } else {
                    command = CommanderCommand.attack(maid.getUUID(), target.getUUID(),
                            now, ORDER_DURATION_TICKS).withRole("engage");
                }
            }
            case "engage-ranged" -> {
                if (target == null) {
                    command = rallyCommand(maid, dest, now).withRole("rally");
                    role = "rally";
                } else {
                    command = CommanderCommand.attackRanged(maid.getUUID(), target.getUUID(),
                            dest, now, ORDER_DURATION_TICKS).withRole("engage-ranged");
                }
            }
            case "retreat" -> command = CommanderCommand.moveFixed(
                    maid.getUUID(), dest, now, ORDER_DURATION_TICKS).withRole("retreat");
            case "move" -> command = CommanderCommand.moveFixed(
                    maid.getUUID(), dest, now, ORDER_DURATION_TICKS).withRole("move");
            case "defend" -> command = CommanderCommand.defend(
                    maid.getUUID(), target == null ? null : target.getUUID(),
                    now, ORDER_DURATION_TICKS).withRole("defend");
            case "guard" -> command = CommanderCommand.guard(
                    maid.getUUID(), dest, now, ORDER_DURATION_TICKS).withRole("guard");
            case "heal" -> command = CommanderCommand.heal(
                    maid.getUUID(), now, ORDER_DURATION_TICKS).withRole("heal");
            default -> command = rallyCommand(maid, dest, now).withRole("rally");
        }
        CommanderController.IssueResult issueResult =
                CommanderController.INSTANCE.issueKeepIfSame(maid, command);
        if (issueResult.keptExisting()) keptExistingOrders++;
        CommanderCommand effective = issueResult.command();
        CommanderOutcomeStats.INSTANCE.onOrderIssued(maid, effective);
        if (usesHistory) {
            CommanderNn2History.recordDecision(maid, role, effective.destination(),
                    now, livingEnemies, baseX);
        }
        if (stallBreakEngage) {
            recordStallBreakRole(scopeId, maidIndex, role);
        }
        if (!policyDataLogPath.isEmpty() && inputFeatureCount == CommanderNn2Features.FEATURE_COUNT_V7) {
            appendPolicyDataSample(scopeId, maidIndex, maid, now, role, x, effective,
                    availability, stagnationStreak, chosenOption, optionLogprob);
        }

        timingMaidDecisions++;
        timingFeatureNanos += Math.max(0L, featureNanos);
        timingForwardNanos += Math.max(0L, forwardNanos);
        timingModelNanos += Math.max(0L, policyInferenceNanos);
        return new MaidTrajectory(maid, role, effective, issueResult.status(),
                baseX, riskFeatures, outcome, history, explored,
                allowedRoleNames, chosenLogprob, destinationMean, destOffsets,
                destinationLogprob, explorationTemperature, chosenOption,
                optionLogprob, x);
    }

    /**
     * Update the Stage 2 explicit zero-damage decision counter for one maid.
     * Reset on episode change, when no living enemy is present, or whenever
     * positive damage was dealt since the previous decision.
     */
    private int updateZeroDamageStreak(String scopeId, int maidIndex, EntityMaid maid,
                                       List<LivingEntity> enemies,
                                       CommanderNn2History.Snapshot history, long now) {
        String key = scopeId + ":" + maidIndex;
        int[] state = zeroDamageStreakStates.computeIfAbsent(key, k -> new int[]{-1, 0, 0});
        int episode = ArenaController.INSTANCE.episodeFor(maid);
        if (state[0] != episode) {
            state[0] = episode;
            state[1] = 0;
            state[2] = 0;
        }
        boolean hasEnemy = false;
        if (enemies != null) {
            for (LivingEntity enemy : enemies) {
                if (enemy != null && enemy.isAlive() && !enemy.isRemoved()) { hasEnemy = true; break; }
            }
        }
        if (!hasEnemy) {
            state[1] = 0;
            state[2] = 0;
            return 0;
        }
        if (state[2] == 0) {
            state[2] = 1;
            state[1] = 0;
            return 0;
        }
        double dealt = history == null ? 0.0 : history.damageDealtSinceLastDecision;
        if (history == null || history.previousRole == null) {
            state[1] = 0;
        } else if (dealt > 1e-6) {
            state[1] = 0;
        } else {
            state[1] = Math.min(10000, state[1] + 1);
        }
        return state[1];
    }

    private void appendPolicyDataSample(String scopeId, int maidIndex, EntityMaid maid,
                                        long now, String role, double[] features,
                                        CommanderCommand effective, double[] availability,
                                        int stagnationStreak, int option, double optionLogprob) {
        try {
            int episode = ArenaController.INSTANCE.episodeFor(maid);
            double dx = 0.0;
            double dz = 0.0;
            boolean useDestination = false;
            if (effective != null && effective.destination() != null) {
                dx = (effective.destination().x - maid.getX()) / 16.0;
                dz = (effective.destination().z - maid.getZ()) / 16.0;
                if (!Double.isFinite(dx) || !Double.isFinite(dz)) {
                    dx = 0.0; dz = 0.0; useDestination = false;
                } else {
                    useDestination = true;
                }
            } else {
                useDestination = "rally".equals(role);
            }
            StringBuilder sb = new StringBuilder(1024);
            sb.append("{\"schema\":\"stage2_decision_v1\",\"scope\":\"").append(scopeId).append('"')
                    .append(",\"episode\":").append(episode)
                    .append(",\"tick\":").append(now)
                    .append(",\"slot\":").append(maidIndex)
                    .append(",\"role\":\"").append(role).append('"')
                    .append(",\"option\":").append(option)
                    .append(",\"option_logprob\":").append(optionLogprob)
                    .append(",\"stagnation\":").append(stagnationStreak)
                    .append(",\"dest\":[").append(fmt(dx)).append(',').append(fmt(dz)).append(']')
                    .append(",\"use_destination\":").append(useDestination)
                    .append(",\"availability\":[");
            if (availability != null) {
                for (int i = 0; i < availability.length; i++) {
                    if (i > 0) sb.append(',');
                    sb.append(fmt(availability[i]));
                }
            }
            sb.append("],\"features\":[");
            for (int i = 0; i < features.length; i++) {
                if (i > 0) sb.append(',');
                sb.append(fmt(features[i]));
            }
            sb.append("]}\n");
            Path path = Path.of(policyDataLogPath);
            if (path.getParent() != null) Files.createDirectories(path.getParent());
            Files.writeString(path, sb.toString(), StandardCharsets.UTF_8,
                    StandardOpenOption.CREATE, StandardOpenOption.APPEND);
        } catch (IOException | RuntimeException e) {
            MaidMind.LOGGER.warn("[NeuralCommander2] policy data log failed: {}", e.toString());
        }
    }

    private static String fmt(double value) {
        if (!Double.isFinite(value)) return "0.0";
        return Double.toString(value);
    }

    private static void resetStallBreakEpisode(StallBreakState state, int episode) {
        state.episode = episode;
        state.lastRole = null;
        state.zeroDamageStreak = 0;
        state.lastTargetUuid = null;
        state.lastTargetHealth = 0.0F;
        state.targetHpStallStreak = 0;
        state.lastMaidHp = Double.NaN;
        state.burstRemaining = 0;
        state.cooldownRemaining = 0;
        state.engageDecisionsUsed = 0;
    }

    /**
     * Bounded stall-breaker state machine keyed by scope + maid slot and reset
     * on each arena episode. Engage stays banned unless a short burst is
     * started by observable stagnation; every burst is capped and followed by
     * a cooldown, and total engage decisions per episode cannot exceed
     * {@link #stallMaxEngageDecisionsPerEpisode}. Returns whether engage is
     * allowed on this decision.
     */
    private boolean updateStallBreakState(EntityMaid maid, int maidIndex,
                                          String scopeId, List<EntityMaid> maids,
                                          CommanderFeatures.ActionMask mask,
                                          LivingEntity target, int livingEnemies,
                                          long now, CommanderNn2History.Snapshot history,
                                          double[] fullFeatures) {
        String key = scopeId + ":" + maidIndex;
        StallBreakState state = stallBreakStates.computeIfAbsent(
                key, k -> new StallBreakState());
        int episode = ArenaController.INSTANCE.episodeFor(maid);
        if (state.episode != episode) {
            resetStallBreakEpisode(state, episode);
        }
        double hpFraction = maid.getMaxHealth() > 0.0F
                ? maid.getHealth() / maid.getMaxHealth() : 0.0;
        boolean hadMaidHpDrop = !Double.isNaN(state.lastMaidHp)
                && maid.getHealth() < state.lastMaidHp - 1e-4;
        state.lastMaidHp = maid.getHealth();
        if (livingEnemies <= 0 || target == null) {
            state.lastRole = null;
            state.zeroDamageStreak = 0;
            state.lastTargetUuid = null;
            state.targetHpStallStreak = 0;
            state.burstRemaining = 0;
            state.cooldownRemaining = 0;
            return false;
        }
        double distance = Math.sqrt(maid.distanceToSqr(target));
        double dealt = history == null ? 0.0 : history.damageDealtSinceLastDecision;
        if (state.lastRole == null || dealt > 1e-6) {
            state.zeroDamageStreak = 0;
        } else {
            state.zeroDamageStreak++;
        }
        UUID targetUuid = target.getUUID();
        float targetHealth = target.getHealth();
        if (state.lastTargetUuid != null && state.lastTargetUuid.equals(targetUuid)
                && targetHealth >= state.lastTargetHealth - 1e-4F) {
            state.targetHpStallStreak++;
        } else {
            state.targetHpStallStreak = 0;
        }
        state.lastTargetUuid = targetUuid;
        state.lastTargetHealth = targetHealth;

        boolean previousRanged = "engage-ranged".equals(state.lastRole);
        boolean safe = mask != null && mask.melee()
                && hpFraction >= stallMinMaidHpFraction
                && distance <= stallMaxTargetDistance;

        if (state.burstRemaining > 0) {
            String abortReason = null;
            if (state.engageDecisionsUsed >= stallMaxEngageDecisionsPerEpisode) {
                abortReason = "episode_cap";
            } else if (mask == null || !mask.melee() || target == null) {
                abortReason = "mask_or_target";
            } else if (hpFraction < stallMinMaidHpFraction) {
                abortReason = "low_hp";
            } else if (distance > stallMaxTargetDistance) {
                abortReason = "too_far";
            } else if (stallAbortOnMaidHpDrop && hadMaidHpDrop) {
                abortReason = "maid_hp_drop";
            }
            if (abortReason != null) {
                state.burstRemaining = 0;
                state.cooldownRemaining = stallCooldownDecisions;
                MaidMind.LOGGER.info(
                        "[NeuralCommander2] stallBreak burst abort scope={} slot={} "
                                + "episode={} reason={} hp={} dist={} used={}",
                        scopeId, maidIndex, episode, abortReason, hpFraction,
                        distance, state.engageDecisionsUsed);
                return false;
            }
            state.burstRemaining--;
            state.engageDecisionsUsed++;
            if (state.burstRemaining == 0) {
                state.cooldownRemaining = stallCooldownDecisions;
                MaidMind.LOGGER.info(
                        "[NeuralCommander2] stallBreak burst end scope={} slot={} "
                                + "episode={} reason=length used={} hp={} dist={}",
                        scopeId, maidIndex, episode,
                        state.engageDecisionsUsed, hpFraction, distance);
            }
            return true;
        }
        if (state.cooldownRemaining > 0) {
            state.cooldownRemaining--;
            return false;
        }
        int stagnation = stallTriggerMode.equals("target_hp_stall")
                ? state.targetHpStallStreak : state.zeroDamageStreak;
        boolean safetyEligible = safe
                && !(stallAbortOnMaidHpDrop && hadMaidHpDrop)
                && state.engageDecisionsUsed + stallBurstDecisions
                        <= stallMaxEngageDecisionsPerEpisode;
        boolean ruleDetection = previousRanged
                && stagnation >= stallStagnationDecisions;
        boolean ruleTrigger = safetyEligible && ruleDetection;
        if (!stallTrainingLogPath.isEmpty()) {
            appendStallTrainingSample(fullFeatures, ruleTrigger, safetyEligible,
                    previousRanged, stagnation, hpFraction, distance, targetHealth,
                    episode);
        }
        boolean detected = ruleDetection;
        if (stallUseLearnedDetector) {
            double probability = stallDetectorProbability(fullFeatures);
            detected = probability >= stallDetectorThreshold;
        }
        if (safetyEligible && detected) {
            state.burstRemaining = stallBurstDecisions;
            state.engageDecisionsUsed++;
            state.burstRemaining--;
            if (state.burstRemaining == 0) {
                state.cooldownRemaining = stallCooldownDecisions;
            }
            MaidMind.LOGGER.info(
                    "[NeuralCommander2] stallBreak burst start scope={} slot={} "
                            + "episode={} mode={} stagnation={} burst={} used={}/{} "
                            + "hp={} dist={} targetHp={}",
                    scopeId, maidIndex, episode, stallTriggerMode, stagnation,
                    stallBurstDecisions, state.engageDecisionsUsed,
                    stallMaxEngageDecisionsPerEpisode, hpFraction, distanceValue(distance),
                    targetHealth);
            return true;
        }
        return false;
    }

    private static double distanceValue(double distance) {
        return Double.isFinite(distance) ? distance : -1.0;
    }

    private double stallDetectorProbability(double[] fullFeatures) {
        if (fullFeatures == null) return 0.0;
        double z = stallDetectorBias;
        for (int j = 0; j < stallDetectorWeights.length; j++) {
            int index = stallDetectorFeatureIndices[j];
            if (index < 0 || index >= fullFeatures.length) continue;
            double std = stallDetectorStd[j] > 1e-12 ? stallDetectorStd[j] : 1.0;
            z += stallDetectorWeights[j] * ((fullFeatures[index] - stallDetectorMean[j]) / std);
        }
        if (z < -40.0) return 0.0;
        if (z > 40.0) return 1.0;
        return 1.0 / (1.0 + Math.exp(-z));
    }

    private void appendStallTrainingSample(double[] fullFeatures, boolean fired,
                                           boolean safetyEligible, boolean previousRanged,
                                           int stagnation, double hpFraction,
                                           double distance, float targetHealth,
                                           int episode) {
        if (fullFeatures == null) return;
        StringBuilder sb = new StringBuilder(512);
        sb.append("{\"label\":").append(fired ? 1 : 0);
        sb.append(",\"episode\":").append(episode);
        sb.append(",\"safety_eligible\":").append(safetyEligible);
        sb.append(",\"previous_ranged\":").append(previousRanged);
        sb.append(",\"stagnation\":").append(stagnation);
        sb.append(",\"hp_fraction\":").append(hpFraction);
        sb.append(",\"distance\":").append(Double.isFinite(distance) ? distance : -1.0);
        sb.append(",\"target_hp\":").append(targetHealth);
        sb.append(",\"features\":[");
        for (int j = 0; j < stallDetectorFeatureIndices.length; j++) {
            if (j > 0) sb.append(',');
            int index = stallDetectorFeatureIndices[j];
            double value = index >= 0 && index < fullFeatures.length
                    ? fullFeatures[index] : 0.0;
            sb.append(value);
        }
        sb.append("]}\n");
        try {
            Path path = Path.of(stallTrainingLogPath);
            if (path.getParent() != null) Files.createDirectories(path.getParent());
            Files.writeString(path, sb.toString(), StandardCharsets.UTF_8,
                    StandardOpenOption.CREATE, StandardOpenOption.APPEND);
        } catch (IOException e) {
            MaidMind.LOGGER.warn("[NeuralCommander2] stall training log failed: {}",
                    e.toString());
        }
    }

    private void recordStallBreakRole(String scopeId, int maidIndex, String role) {
        String key = scopeId + ":" + maidIndex;
        StallBreakState state = stallBreakStates.get(key);
        if (state != null) {
            state.lastRole = role;
        }
    }

    /**
     * Design A allowance state machine, keyed by scope + maid slot because
     * maid UUIDs change across episodes. Engage is allowed only in a burst
     * of at most 5 decisions after ranged ammo runs out (having previously
     * had a usable ranged weapon), under HP/distance safety conditions,
     * followed by a 5-decision cooldown. Order features remain zeroed in
     * the weights at all times, so allowance cannot re-enter self-fixation
     * through the order one-hot.
     */
    private boolean updateCondAllowState(EntityMaid maid, int maidIndex,
                                         String scopeId, List<EntityMaid> maids,
                                         CommanderFeatures.ActionMask mask,
                                         LivingEntity target, int livingEnemies) {
        String key = scopeId + ":" + maidIndex;
        CondAllowState state = condAllowStates.computeIfAbsent(
                key, k -> new CondAllowState());
        if (livingEnemies <= 0 || target == null) {
            state.seenRangedWeapon = false;
            state.burstRemaining = 0;
            state.cooldownRemaining = 0;
            return false;
        }
        if (CommanderFeatures.hasUsableRangedWeapon(maid)) {
            state.seenRangedWeapon = true;
            state.burstRemaining = 0;
            state.cooldownRemaining = 0;
            return false;
        }
        double hpFraction = maid.getMaxHealth() > 0.0F
                ? maid.getHealth() / maid.getMaxHealth() : 0.0;
        double distance = Math.sqrt(maid.distanceToSqr(target));
        if (state.cooldownRemaining > 0) {
            state.cooldownRemaining--;
            return false;
        }
        if (state.burstRemaining > 0) {
            if (hpFraction < 0.35 || distance > 24.0) {
                state.burstRemaining = 0;
                state.cooldownRemaining = 5;
                MaidMind.LOGGER.info(
                        "[NeuralCommander2] condAllow burst released scope={} slot={} "
                                + "hp={} dist={}", scopeId, maidIndex, hpFraction, distance);
                return false;
            }
            state.burstRemaining--;
            if (state.burstRemaining == 0) {
                state.cooldownRemaining = 5;
                MaidMind.LOGGER.info(
                        "[NeuralCommander2] condAllow burst ended scope={} slot={} "
                                + "hp={} dist={}", scopeId, maidIndex, hpFraction, distance);
            }
            return true;
        }
        double meanHpFraction = 0.0;
        for (EntityMaid ally : maids) {
            meanHpFraction += ally.getMaxHealth() > 0.0F
                    ? ally.getHealth() / ally.getMaxHealth() : 0.0;
        }
        meanHpFraction /= Math.max(1, maids.size());
        if (state.seenRangedWeapon && hpFraction >= 0.50
                && meanHpFraction >= 0.40 && distance <= 20.0
                && mask != null && mask.melee()) {
            state.burstRemaining = 4;
            MaidMind.LOGGER.info(
                    "[NeuralCommander2] condAllow burst start scope={} slot={} "
                            + "hp={} meanHp={} dist={}",
                    scopeId, maidIndex, hpFraction, meanHpFraction, distance);
            return true;
        }
        return false;
    }

    private void appendTrajectoryRecord(ServerLevel level, long now, String scopeId,
                                        long recordDecisionIndex, List<EntityMaid> maids,
                                        List<LivingEntity> enemies, LivingEntity squadTarget,
                                        CommanderFeatures.DecisionFeatures features,
                                        List<MaidTrajectory> rows) {
        if (rows == null || rows.isEmpty()) return;
        Vec3 centroid = Vec3.ZERO;
        for (EntityMaid maid : maids) centroid = centroid.add(maid.position());
        centroid = centroid.scale(1.0 / maids.size());
        int episode = rows.get(0).maid == null ? -1
                : ArenaController.INSTANCE.episodeFor(rows.get(0).maid);
        StringBuilder record = new StringBuilder();
        record.append("{\"schemaVersion\":2,\"scope\":\"").append(scopeId).append('"')
                .append(",\"decision\":").append(recordDecisionIndex)
                .append(",\"tick\":").append(now)
                .append(",\"episode\":").append(episode)
                .append(",\"dimension\":\"").append(level.dimension().location()).append('"')
                .append(",\"centroid\":").append(vec(centroid))
                .append(",\"enemies\":").append(enemies == null ? 0 : enemies.size())
                .append(",\"target\":").append(squadTarget == null ? "null"
                        : "\"" + squadTarget.getUUID() + "\"")
                .append(",\"explorationEpsilon\":").append(explorationEpsilon)
                .append(",\"explorationTemperature\":").append(explorationTemperature)
                .append(",\"explorationOptionEpsilon\":").append(ogppoEnabled
                        ? ogppoOptionEpsilon : 0.0)
                .append(",\"optionTemperature\":").append(ogppoEnabled
                        ? ogppoOptionTemperature : 1.0)
                .append(",\"rewardComponents\":")
                .append(CommanderOutcomeStats.INSTANCE.latestDecisionRewardJson(scopeId))
                .append(",\"rewardV1Components\":")
                .append(CommanderOutcomeStats.INSTANCE.latestDecisionRewardV1Json(scopeId))
                .append(",\"maids\":[");
        for (int i = 0; i < rows.size(); i++) {
            if (i > 0) record.append(',');
            MaidTrajectory row = rows.get(i);
            EntityMaid maid = row.maid;
            CommanderCommand command = row.command;
            record.append("{\"uuid\":\"").append(maid.getUUID()).append('"')
                    .append(",\"pos\":").append(vec(maid.position()))
                    .append(",\"health\":").append(maid.getHealth())
                    .append(",\"maxHealth\":").append(maid.getMaxHealth())
                    .append(",\"role\":\"").append(row.role).append('"')
                    .append(",\"order\":\"").append(command.type()).append('"')
                    .append(",\"dest\":").append(command.destination() == null ? "null"
                            : vec(command.destination()))
                    .append(",\"status\":\"").append(row.status).append('"')
                    .append(",\"explored\":").append(row.explored)
                    .append(",\"option\":").append(row.option)
                    .append(",\"optionLogprob\":").append(row.optionLogprob)
                    .append(",\"roleLogprob\":").append(row.roleLogprob)
                    .append(",\"allowedRoles\":[");
            for (int a = 0; a < row.allowedRoles.size(); a++) {
                if (a > 0) record.append(',');
                record.append('"').append(row.allowedRoles.get(a)).append('"');
            }
            record.append(']')
                    .append(",\"destMean\":[").append(row.destinationMean[0])
                    .append(',').append(row.destinationMean[1]).append(']')
                    .append(",\"destOffset\":[").append(row.destinationOffset[0])
                    .append(',').append(row.destinationOffset[1]).append(']')
                    .append(",\"destLogprob\":").append(row.destinationLogprob)
                    .append(",\"explorationTemperature\":").append(row.explorationTemperature)
                    .append(",\"mask\":").append(features.maskJson(maid.getUUID()))
                    .append(",\"inputFeatures\":[");
            for (int f = 0; f < row.inputFeatures.length; f++) {
                if (f > 0) record.append(',');
                record.append(row.inputFeatures[f]);
            }
            record.append(']').append(",\"nn2Features\":[");
            for (int f = 0; f < row.baseFeatures.length; f++) {
                if (f > 0) record.append(',');
                record.append(row.baseFeatures[f]);
            }
            record.append(']').append(",\"nn2RiskFeatures\":[");
            for (int f = 0; f < row.riskFeatures.length; f++) {
                if (f > 0) record.append(',');
                record.append(row.riskFeatures[f]);
            }
            record.append(']');
            if (row.outcome != null) {
                record.append(",\"nn2OutcomeFeatures\":[");
                for (int f = 0; f < row.outcome.features.length; f++) {
                    if (f > 0) record.append(',');
                    record.append(row.outcome.features[f]);
                }
                record.append(']');
                record.append(",\"outcomeContext\":{\"lastEpisodeResult\":")
                        .append(row.outcome.lastEpisodeResult == null ? "null"
                                : "\"" + row.outcome.lastEpisodeResult + "\"")
                        .append(",\"lastEpisodeMaidDeaths\":")
                        .append(row.outcome.lastEpisodeMaidDeaths)
                        .append(",\"recentMaxDamageTakenPerHit\":")
                        .append(row.outcome.recentMaxDamageTakenPerHit)
                        .append(",\"episodesVsEnemyType\":")
                        .append(row.outcome.episodesVsEnemyType)
                        .append(",\"recentWindowTicks\":")
                        .append(row.outcome.recentWindowTicks)
                        .append('}');
            }
            if (row.history != null) {
                CommanderNn2History.Snapshot history = row.history;
                record.append(",\"history\":{\"previousRole\":")
                        .append(history.previousRole == null ? "null"
                                : "\"" + history.previousRole + "\"")
                        .append(",\"ticksSinceRoleChange\":")
                        .append(history.ticksSinceRoleChange)
                        .append(",\"previousDestinationOffset\":[")
                        .append(history.previousDestOffsetXBlocks).append(',')
                        .append(history.previousDestOffsetZBlocks).append(']')
                        .append(",\"hpDelta\":").append(history.hpDelta)
                        .append(",\"damageDealtSinceLastDecision\":")
                        .append(history.damageDealtSinceLastDecision)
                        .append(",\"damageTakenSinceLastDecision\":")
                        .append(history.damageTakenSinceLastDecision)
                        .append(",\"enemyCountDelta\":").append(history.enemyCountDelta)
                        .append(",\"previousTargetDistance\":")
                        .append(history.previousTargetDistanceNorm)
                        .append(",\"features\":[");
                for (int f = 0; f < history.features.length; f++) {
                    if (f > 0) record.append(',');
                    record.append(history.features[f]);
                }
                record.append("]}");
            }
            if (features.arena()) {
                record.append(",\"candidates\":").append(features.candidatesJson(maid.getUUID()));
            }
            record.append('}');
        }
        record.append(']');
        if (features.arena()) {
            record.append(",\"enemyFeatures\":").append(features.enemyFeaturesJson())
                    .append(",\"spatialRegions\":").append(features.spatialRegionsJson())
                    .append(",\"transformerCandidates\":")
                    .append(features.transformerCandidatesJson());
        }
        record.append('}');
        try {
            Path path = Path.of("commander_trajectory.jsonl");
            Files.writeString(path, record + System.lineSeparator(), StandardCharsets.UTF_8,
                    StandardOpenOption.CREATE, StandardOpenOption.APPEND);
        } catch (IOException e) {
            MaidMind.LOGGER.warn("[NeuralCommander2] trajectory write failed: {}", e.toString());
        }
    }

    private static String vec(Vec3 v) {
        return "[" + v.x + "," + v.y + "," + v.z + "]";
    }

    private void logTimingSummary() {
        if (timingMaidDecisions <= 0) return;
        double featureMs = timingFeatureNanos / 1_000_000.0 / timingMaidDecisions;
        double forwardMs = timingForwardNanos / 1_000_000.0 / timingMaidDecisions;
        double perMaidMs = timingModelNanos / 1_000_000.0 / timingMaidDecisions;
        double perDecisionMs = timingDecisions == 0 ? 0.0
                : timingModelNanos / 1_000_000.0 / timingDecisions;
        MaidMind.LOGGER.info(
                "[NeuralCommander2] timing scope={} weights={} schema={} hidden={} interval={} "
                        + "decisions={} maidDecisions={} avgFeatureMs={} avgForwardMs={} "
                        + "avgPerMaidMs={} avgPerDecisionMs={} keptOrders={} "
                        + "adaptiveCellRefinement={} candidates=[{}] "
                        + "ogppoOptions={} optionCounts={}",
                scope == null ? "global" : scope.id(), weightsFile, schema,
                java.util.Arrays.toString(hiddenLayers), decisionIntervalTicks,
                timingDecisions, timingMaidDecisions,
                String.format(java.util.Locale.ROOT, "%.4f", featureMs),
                String.format(java.util.Locale.ROOT, "%.4f", forwardMs),
                String.format(java.util.Locale.ROOT, "%.4f", perMaidMs),
                String.format(java.util.Locale.ROOT, "%.4f", perDecisionMs),
                keptExistingOrders, adaptiveCellRefinement,
                CommanderFeatures.candidateRefinementSummary(),
                ogppoEnabled ? ogppoOptions : 0,
                java.util.Arrays.toString(ogppoTimingOptionCounts));
    }

    private CommanderCommand rallyCommand(EntityMaid maid, Vec3 dest, long now) {
        return maid.position().distanceTo(dest) <= 1.5
                ? CommanderCommand.hold(maid.getUUID(), now, ORDER_DURATION_TICKS)
                : CommanderCommand.moveFixed(maid.getUUID(), dest, now, ORDER_DURATION_TICKS);
    }

    private boolean roleAllowed(String role, CommanderFeatures.ActionMask mask,
                                LivingEntity target) {
        if (mask == null) {
            return role.equals("rally") || role.equals("retreat");
        }
        return switch (role) {
            case "engage" -> mask.melee();
            case "engage-ranged" -> mask.ranged();
            case "retreat" -> mask.move();
            case "move" -> mask.move();
            case "rally" -> mask.move() || mask.hold();
            case "defend" -> mask.defend();
            case "guard" -> mask.guard();
            case "heal" -> mask.heal();
            default -> false;
        };
    }

    private int roleIndex(String role) {
        for (int i = 0; i < roles.length; i++) {
            if (roles[i].equals(role)) return i;
        }
        return -1;
    }

    private static LivingEntity nearestEnemy(EntityMaid maid, List<LivingEntity> enemies) {
        LivingEntity nearest = null;
        double best = Double.POSITIVE_INFINITY;
        for (LivingEntity enemy : enemies) {
            if (enemy == null) continue;
            double dist = maid.distanceToSqr(enemy);
            if (dist < best) {
                best = dist;
                nearest = enemy;
            }
        }
        return nearest;
    }
}
