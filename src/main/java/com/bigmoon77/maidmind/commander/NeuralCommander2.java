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
                case CommanderNn2Features.SCHEMA_V6 -> CommanderNn2Features.FEATURE_COUNT_V6;
                case CommanderNn2Features.SCHEMA_V5 -> CommanderNn2Features.FEATURE_COUNT_V5;
                case CommanderNn2Features.SCHEMA_V4 -> CommanderNn2Features.FEATURE_COUNT_V4;
                default -> CommanderNn2Features.FEATURE_COUNT;
            };
            zeroHistoryInputs = root.has("zero_history_inputs")
                    && root.get("zero_history_inputs").getAsBoolean();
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
            MaidMind.LOGGER.info(
                    "[NeuralCommander2] weights loaded: file={} schema={} inputs={} hidden={} "
                            + "roles={} zeroHistoryInputs={}",
                    weightsFile, schema, inputFeatureCount, List.of(hiddenLayers), List.of(roles),
                    zeroHistoryInputs);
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
                CommanderFeatures.compute(level, scope, maids, enemies);

        String scopeId = scope == null ? "global" : scope.id();
        long recordDecisionIndex = decisionIndex;
        List<MaidTrajectory> trajectoryRows = trajectoryLogging ? new ArrayList<>() : null;
        CommanderOutcomeStats.INSTANCE.beginDecision(scopeId, decisionIndex, now);
        for (EntityMaid maid : maids) {
            try {
                MaidTrajectory row = issueForMaid(
                        maid, maids, enemies, squadTarget, decisionFeatures, now);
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

        MaidTrajectory(EntityMaid maid, String role, CommanderCommand command,
                       CommanderController.Status status, double[] baseFeatures,
                       double[] riskFeatures, CommanderNn2Outcome.Snapshot outcome,
                       CommanderNn2History.Snapshot history, boolean explored,
                       List<String> allowedRoles, double roleLogprob,
                       double[] destinationMean, double[] destinationOffset,
                       double destinationLogprob, double explorationTemperature) {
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
        }
    }

    private MaidTrajectory issueForMaid(EntityMaid maid, List<EntityMaid> maids,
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
                || inputFeatureCount == CommanderNn2Features.FEATURE_COUNT_V6;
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
        if (inputFeatureCount == CommanderNn2Features.FEATURE_COUNT_V6) {
            x = CommanderNn2Features.appendV6(baseX, history.features, riskFeatures,
                    outcome.features);
        } else if (inputFeatureCount == CommanderNn2Features.FEATURE_COUNT_V5) {
            x = CommanderNn2Features.appendV5(baseX, history.features, riskFeatures);
        } else if (inputFeatureCount == CommanderNn2Features.FEATURE_COUNT_V4) {
            x = CommanderNn2Features.appendHistory(baseX, history.features);
        } else {
            x = baseX;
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
        for (int r = 0; r < roleCount; r++) {
            double sum = br[r];
            for (int j = 0; j < h.length; j++) sum += h[j] * wr[j][r];
            logits[r] = sum;
        }
        Integer[] order = new Integer[roleCount];
        for (int r = 0; r < roleCount; r++) order[r] = r;
        java.util.Arrays.sort(order, (a, b) -> Double.compare(logits[b], logits[a]));

        CommanderFeatures.MaidFeature maidFeature = decisionFeatures.maid(maid.getUUID());
        CommanderFeatures.ActionMask mask = maidFeature == null ? null : maidFeature.mask();
        LivingEntity target = nearestEnemy(maid, enemies);
        if (target == null) target = squadTarget;

        List<Integer> allowedRoles = new ArrayList<>();
        for (int index : order) {
            String role = roles[index];
            if (!roleAllowed(role, mask, target)) continue;
            // engage/engage-ranged need a live target; otherwise treat as masked.
            if ((role.equals("engage") || role.equals("engage-ranged")) && target == null) continue;
            allowedRoles.add(index);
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
            double sum = bd[chosen * 2 + k];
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

        timingMaidDecisions++;
        timingFeatureNanos += Math.max(0L, featureNanos);
        timingForwardNanos += Math.max(0L, forwardNanos);
        timingModelNanos += Math.max(0L, policyInferenceNanos);
        return new MaidTrajectory(maid, role, effective, issueResult.status(),
                baseX, riskFeatures, outcome, history, explored,
                allowedRoleNames, chosenLogprob, destinationMean, destOffsets,
                destinationLogprob, explorationTemperature);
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
                    .append(",\"nn2Features\":[");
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
                        + "avgPerMaidMs={} avgPerDecisionMs={} keptOrders={}",
                scope == null ? "global" : scope.id(), weightsFile, schema,
                java.util.Arrays.toString(hiddenLayers), decisionIntervalTicks,
                timingDecisions, timingMaidDecisions,
                String.format(java.util.Locale.ROOT, "%.4f", featureMs),
                String.format(java.util.Locale.ROOT, "%.4f", forwardMs),
                String.format(java.util.Locale.ROOT, "%.4f", perMaidMs),
                String.format(java.util.Locale.ROOT, "%.4f", perDecisionMs),
                keptExistingOrders);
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
