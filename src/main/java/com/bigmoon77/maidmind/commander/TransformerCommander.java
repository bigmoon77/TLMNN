package com.bigmoon77.maidmind.commander;

import com.bigmoon77.maidmind.MaidMind;
import com.github.tartaricacid.touhoulittlemaid.entity.passive.EntityMaid;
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
 * Transformer commander v1: one Transformer forward pass encodes commander,
 * maid, enemy, spatial-summary, and candidate-cell tokens, then predicts per
 * maid slot a role, an enemy pointer (8 enemy slots + none), and a candidate
 * cell pointer. Orders are issued through {@link CommanderController} with the
 * existing action-mask fallback rules.
 */
public final class TransformerCommander {
    public static final String DEFAULT_WEIGHTS_FILE = "commander_transformer_weights.json";
    public static final int DEFAULT_DECISION_INTERVAL_TICKS = 40;
    public static final TransformerCommander INSTANCE = new TransformerCommander(null);
    private static final long ORDER_DURATION_TICKS = 80;
    private static final double ENEMY_SCAN_RADIUS = 32.0;
    private static final String[] CANONICAL_ROLES = {
            "engage", "engage-ranged", "retreat", "rally", "defend", "guard", "heal", "move"
    };

    private boolean enabled;
    private long nextDecisionTick;
    private long decisionIndex;
    private int decisionIntervalTicks = DEFAULT_DECISION_INTERVAL_TICKS;
    private String weightsFile = DEFAULT_WEIGHTS_FILE;
    private double explorationEpsilon;
    private boolean trajectoryLogging;
    private final java.util.Random explorationRandom = new java.util.Random();
    private TransformerCommanderModel model;

    private long timingDecisions;
    private long timingMaidDecisions;
    private long timingFeatureNanos;
    private long timingForwardNanos;
    private long timingModelNanos;
    private long keptExistingOrders;

    private long sidecarRequests;
    private long sidecarCompleted;
    private long sidecarFallbackJava;
    private long sidecarSkipped;
    private long sidecarTimeouts;
    private long sidecarFailures;
    private long timingSidecarComputeNanos;
    private long timingSidecarRoundtripNanos;

    private static final class DecisionSnapshot {
        final long decisionTick;
        final TransformerCommanderTokens.Tokens tokens;
        final List<EntityMaid> maids;
        final List<LivingEntity> enemies;
        final LivingEntity squadTarget;
        final CommanderFeatures.DecisionFeatures features;

        DecisionSnapshot(long decisionTick, TransformerCommanderTokens.Tokens tokens,
                         List<EntityMaid> maids, List<LivingEntity> enemies,
                         LivingEntity squadTarget,
                         CommanderFeatures.DecisionFeatures features) {
            this.decisionTick = decisionTick;
            this.tokens = tokens;
            this.maids = maids;
            this.enemies = enemies;
            this.squadTarget = squadTarget;
            this.features = features;
        }
    }

    private static final class PendingDecision {
        final DecisionSnapshot snapshot;
        final TransformerSidecarClient.Ticket ticket;

        PendingDecision(DecisionSnapshot snapshot, TransformerSidecarClient.Ticket ticket) {
            this.snapshot = snapshot;
            this.ticket = ticket;
        }
    }

    private PendingDecision pendingSidecar;

    private final CommanderScope scope;

    public TransformerCommander(CommanderScope scope) { this.scope = scope; }
    public CommanderScope scope() { return scope; }
    public int decisionIntervalTicks() { return decisionIntervalTicks; }
    public String weightsFile() { return weightsFile; }
    public double explorationEpsilon() { return explorationEpsilon; }
    public boolean trajectoryLogging() { return trajectoryLogging; }
    public boolean isEnabled() { return enabled; }
    public long decisionIndex() { return decisionIndex; }

    public void configure(int decisionIntervalTicks, String weightsFile) {
        configure(decisionIntervalTicks, weightsFile, 0.0);
    }

    public void configure(int decisionIntervalTicks, String weightsFile,
                          double explorationEpsilon) {
        this.decisionIntervalTicks = Math.max(1, decisionIntervalTicks);
        this.weightsFile = weightsFile == null || weightsFile.isBlank()
                ? DEFAULT_WEIGHTS_FILE : weightsFile;
        this.explorationEpsilon = Math.max(0.0, Math.min(1.0, explorationEpsilon));
        this.trajectoryLogging = this.explorationEpsilon > 0.0;
    }

    public boolean setEnabled(boolean enabled) {
        if (enabled && !loadWeights()) return false;
        boolean wasEnabled = this.enabled;
        this.enabled = enabled;
        if (!enabled) {
            if (pendingSidecar != null) {
                pendingSidecar.ticket.cancel();
                pendingSidecar = null;
            }
            if (wasEnabled) logTimingSummary();
            timingDecisions = 0;
            timingMaidDecisions = 0;
            timingFeatureNanos = 0;
            timingForwardNanos = 0;
            timingModelNanos = 0;
            keptExistingOrders = 0;
            sidecarRequests = 0;
            sidecarCompleted = 0;
            sidecarFallbackJava = 0;
            sidecarSkipped = 0;
            sidecarTimeouts = 0;
            sidecarFailures = 0;
            timingSidecarComputeNanos = 0;
            timingSidecarRoundtripNanos = 0;
        }
        boolean sidecarMode = enabled && TransformerSidecarClient.sidecarEnabled();
        if (sidecarMode) {
            TransformerSidecarClient.INSTANCE.ensureStarted(weightsFile);
        }
        MaidMind.LOGGER.info(
                "[TransformerCommander] enabled={} interval={} weights={} schema={} sidecar={} fallback={} epsilon={} rlTrajectory={}",
                enabled, decisionIntervalTicks, weightsFile,
                model == null ? "none" : model.schema(),
                sidecarMode ? TransformerSidecarClient.INSTANCE.describe() : "off",
                sidecarMode ? TransformerSidecarClient.fallbackMode() : "n/a",
                explorationEpsilon, trajectoryLogging);
        return true;
    }

    private boolean loadWeights() {
        try {
            model = TransformerCommanderModel.load(Path.of(weightsFile));
            MaidMind.LOGGER.info(
                    "[TransformerCommander] weights loaded: file={} schema={} layers={} heads={} dModel={} ffn={} roles={}",
                    weightsFile, model.schema(), model.layers(), model.heads(),
                    model.dModel(), model.ffn(), List.of(model.roles()));
            return true;
        } catch (Exception e) {
            model = null;
            MaidMind.LOGGER.warn("[TransformerCommander] weights load failed file={}: {}",
                    weightsFile, e.toString());
            return false;
        }
    }

    public void tick(MinecraftServer server) {
        if (!enabled || server == null || model == null) return;
        long now = server.overworld().getGameTime();
        if (pendingSidecar != null) {
            pollPendingSidecar(now);
            if (pendingSidecar != null) return;
        }
        if (now < nextDecisionTick) return;
        nextDecisionTick = now + decisionIntervalTicks;
        for (ServerLevel level : server.getAllLevels()) decide(level, now);
    }

    private void pollPendingSidecar(long serverTick) {
        PendingDecision pending = pendingSidecar;
        if (pending == null) return;
        TransformerSidecarClient.Ticket ticket = pending.ticket;
        long observedNanos = System.nanoTime();
        if (ticket.isDone()) {
            pendingSidecar = null;
            if (ticket.output() != null) {
                sidecarCompleted++;
                timingSidecarComputeNanos += (long) (ticket.computeMs() * 1_000_000.0);
                long completedAt = ticket.completedNanos;
                timingSidecarRoundtripNanos += (completedAt > 0L ? completedAt : observedNanos)
                        - ticket.submittedNanos();
                applyDecision(pending.snapshot, ticket.output());
            } else {
                sidecarFailures++;
                MaidMind.LOGGER.debug("[TransformerCommander] sidecar request failed scope={}: {}",
                        scope == null ? "global" : scope.id(), ticket.error());
                handleSidecarFailure(pending.snapshot);
            }
            return;
        }
        long timeoutNanos = TransformerSidecarClient.timeoutMs() * 1_000_000L;
        if (observedNanos - ticket.submittedNanos() > timeoutNanos) {
            pendingSidecar = null;
            ticket.cancel();
            sidecarTimeouts++;
            MaidMind.LOGGER.debug("[TransformerCommander] sidecar request timed out scope={} timeoutMs={}",
                    scope == null ? "global" : scope.id(), TransformerSidecarClient.timeoutMs());
            handleSidecarFailure(pending.snapshot);
        }
    }

    private void handleSidecarFailure(DecisionSnapshot snapshot) {
        if ("skip".equals(TransformerSidecarClient.fallbackMode())) {
            sidecarSkipped++;
            return;
        }
        sidecarFallbackJava++;
        long forwardStart = System.nanoTime();
        TransformerCommanderModel.Outputs outputs = model.forward(
                snapshot.tokens.content, snapshot.tokens.pos,
                snapshot.tokens.types, snapshot.tokens.mask);
        long forwardNanos = System.nanoTime() - forwardStart;
        timingForwardNanos += forwardNanos;
        timingModelNanos += forwardNanos;
        applyDecision(snapshot, outputs);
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
                                || living.getType().getCategory()
                                        == net.minecraft.world.entity.MobCategory.MONSTER)) {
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
        List<LivingEntity> enemies = scope != null ? registeredEnemies
                : level.getEntitiesOfClass(LivingEntity.class,
                        new AABB(centroid, centroid).inflate(ENEMY_SCAN_RADIUS),
                        e -> (e instanceof Enemy
                                || e.getType().getCategory()
                                        == net.minecraft.world.entity.MobCategory.MONSTER)
                                && e.isAlive() && !e.isRemoved());
        enemies.sort(Comparator.comparingDouble((LivingEntity e) -> e.distanceToSqr(squadCentroid))
                .thenComparing(e -> e.getUUID().toString()));
        LivingEntity squadTarget = enemies.isEmpty() ? null : enemies.get(0);

        CommanderFeatures.DecisionFeatures features =
                CommanderFeatures.compute(level, scope, maids, enemies);
        long featureStart = System.nanoTime();
        TransformerCommanderTokens.Tokens tokens = TransformerCommanderTokens.build(
                maids, enemies, features, squadTarget == null ? null : squadTarget.getUUID());
        long featureNanos = System.nanoTime() - featureStart;
        DecisionSnapshot snapshot = new DecisionSnapshot(now, tokens,
                new ArrayList<>(maids), new ArrayList<>(enemies), squadTarget, features);
        if (TransformerSidecarClient.sidecarEnabled()) {
            timingFeatureNanos += featureNanos;
            TransformerSidecarClient.Observation observation = new TransformerSidecarClient.Observation(
                    tokens.content, tokens.pos, tokens.types, tokens.mask);
            TransformerSidecarClient.Ticket ticket =
                    TransformerSidecarClient.INSTANCE.submit(observation);
            pendingSidecar = new PendingDecision(snapshot, ticket);
            sidecarRequests++;
            return;
        }
        long forwardStart = System.nanoTime();
        TransformerCommanderModel.Outputs outputs = model.forward(
                tokens.content, tokens.pos, tokens.types, tokens.mask);
        long forwardNanos = System.nanoTime() - forwardStart;
        timingFeatureNanos += featureNanos;
        timingForwardNanos += forwardNanos;
        timingModelNanos += featureNanos + forwardNanos;
        applyDecision(snapshot, outputs);
    }

    private static final class TrajectoryMaid {
        final EntityMaid maid;
        final String role;
        final CommanderCommand command;
        final CommanderController.Status status;
        final double[] baseFeatures;
        final double[] riskFeatures;
        final CommanderNn2History.Snapshot history;
        final boolean explored;

        TrajectoryMaid(EntityMaid maid, String role, CommanderCommand command,
                       CommanderController.Status status, double[] baseFeatures,
                       double[] riskFeatures, CommanderNn2History.Snapshot history,
                       boolean explored) {
            this.maid = maid;
            this.role = role;
            this.command = command;
            this.status = status;
            this.baseFeatures = baseFeatures;
            this.riskFeatures = riskFeatures;
            this.history = history;
            this.explored = explored;
        }
    }

    private void applyDecision(DecisionSnapshot snapshot,
                               TransformerCommanderModel.Outputs outputs) {
        String scopeId = scope == null ? "global" : scope.id();
        long recordDecisionIndex = decisionIndex;
        List<TrajectoryMaid> trajectoryRows = trajectoryLogging ? new ArrayList<>() : null;
        CommanderOutcomeStats.INSTANCE.beginDecision(scopeId, decisionIndex, snapshot.decisionTick);
        int slots = Math.min(TransformerCommanderModel.MAX_MAIDS, snapshot.maids.size());
        for (int slot = 0; slot < slots; slot++) {
            EntityMaid maid = snapshot.maids.get(slot);
            if (maid == null || !maid.isAlive() || maid.isRemoved()) continue;
            try {
                TrajectoryMaid row = issueForMaid(maid, snapshot.maids, snapshot.enemies,
                        snapshot.squadTarget, snapshot.features, outputs, slot,
                        snapshot.decisionTick);
                if (trajectoryRows != null && row != null) trajectoryRows.add(row);
            } catch (RuntimeException e) {
                MaidMind.LOGGER.warn("[TransformerCommander] decision failed for maid {}: {}",
                        maid.getUUID(), e.toString());
            }
        }
        timingDecisions++;
        decisionIndex++;
        CommanderOutcomeStats.INSTANCE.endDecision();
        if (trajectoryRows != null && !trajectoryRows.isEmpty()) {
            appendTrajectoryRecord(snapshot, scopeId, recordDecisionIndex, trajectoryRows);
        }
    }

    private TrajectoryMaid issueForMaid(EntityMaid maid, List<EntityMaid> maids,
                              List<LivingEntity> enemies, LivingEntity squadTarget,
                              CommanderFeatures.DecisionFeatures features,
                              TransformerCommanderModel.Outputs outputs,
                              int slot, long now) {
        CommanderFeatures.MaidFeature maidFeature = features.maid(maid.getUUID());
        CommanderFeatures.ActionMask mask = maidFeature == null ? null : maidFeature.mask();
        List<CommanderFeatures.TransformerCandidate> candidates =
                features.transformerCandidates();
        String[] roles = model.roles();
        // Enemy target from pointer head.
        int enemyPointer = argmax(outputs.enemyLogits[slot]);
        LivingEntity pointedTarget = null;
        if (enemyPointer >= 0 && enemyPointer < TransformerCommanderModel.MAX_ENEMIES
                && enemyPointer < features.enemyFeatures().size()) {
            UUID targetId = features.enemyFeatures().get(enemyPointer).uuid();
            for (LivingEntity enemy : enemies) {
                if (enemy != null && targetId.equals(enemy.getUUID())
                        && enemy.isAlive() && !enemy.isRemoved()) {
                    pointedTarget = enemy;
                    break;
                }
            }
        }
        LivingEntity target = pointedTarget;
        if (target == null) target = nearestEnemy(maid, enemies);
        if (target == null) target = squadTarget;

        List<Integer> allowedRoles = new ArrayList<>();
        for (int r = 0; r < roles.length; r++) {
            String role = roles[r];
            if (!isKnownRole(role)) continue;
            if (!roleAllowed(role, mask, target)) continue;
            if ((role.equals("engage") || role.equals("engage-ranged")) && target == null) continue;
            if (r >= outputs.roleLogits[slot].length) continue;
            allowedRoles.add(r);
        }
        int chosen = -1;
        boolean explored = false;
        if (!allowedRoles.isEmpty()) {
            if (explorationEpsilon > 0.0 && explorationRandom.nextDouble() < explorationEpsilon) {
                chosen = allowedRoles.get(explorationRandom.nextInt(allowedRoles.size()));
                explored = true;
            } else {
                double bestScore = Double.NEGATIVE_INFINITY;
                for (int r : allowedRoles) {
                    if (outputs.roleLogits[slot][r] > bestScore) {
                        bestScore = outputs.roleLogits[slot][r];
                        chosen = r;
                    }
                }
            }
        }
        String role;
        if (chosen < 0) {
            role = "rally";
        } else {
            role = roles[chosen];
        }
        // Candidate pointer destination.
        int candidateIndex = argmax(outputs.candidateLogits[slot]);
        Vec3 dest = maid.position();
        if (candidateIndex >= 0 && candidateIndex < candidates.size()
                && candidateIndex < TransformerCommanderModel.MAX_CANDIDATES) {
            dest = candidates.get(candidateIndex).cell();
        }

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
        timingMaidDecisions++;
        TrajectoryMaid row = null;
        if (trajectoryLogging) {
            int livingEnemies = 0;
            if (enemies != null) {
                for (LivingEntity enemy : enemies) {
                    if (enemy != null && enemy.isAlive() && !enemy.isRemoved()) livingEnemies++;
                }
            }
            UUID targetUuid = squadTarget == null ? null : squadTarget.getUUID();
            double[] baseX = CommanderNn2Features.build(
                    maid, maids, enemies, features, targetUuid);
            double[] riskX = CommanderNn2Features.buildRiskFeatures(
                    maid, maids, enemies, features, targetUuid);
            CommanderNn2History.Snapshot history =
                    CommanderNn2History.snapshot(maid, now, livingEnemies);
            CommanderNn2History.recordDecision(maid, role, effective.destination(),
                    now, livingEnemies, baseX);
            row = new TrajectoryMaid(maid, role, effective, issueResult.status(),
                    baseX, riskX, history, explored);
        }
        return row;
    }

    private void appendTrajectoryRecord(DecisionSnapshot snapshot, String scopeId,
                                        long recordDecisionIndex, List<TrajectoryMaid> rows) {
        Vec3 centroid = Vec3.ZERO;
        for (EntityMaid maid : snapshot.maids) centroid = centroid.add(maid.position());
        centroid = centroid.scale(1.0 / snapshot.maids.size());
        int episode = ArenaController.INSTANCE.episodeFor(rows.get(0).maid);
        StringBuilder record = new StringBuilder();
        record.append("{\"schemaVersion\":2,\"scope\":\"").append(scopeId).append('"')
                .append(",\"decision\":").append(recordDecisionIndex)
                .append(",\"tick\":").append(snapshot.decisionTick)
                .append(",\"episode\":").append(episode)
                .append(",\"dimension\":\"").append(rows.get(0).maid.level().dimension().location()).append('"')
                .append(",\"centroid\":").append(vec(centroid))
                .append(",\"enemies\":").append(snapshot.enemies == null ? 0 : snapshot.enemies.size())
                .append(",\"target\":").append(snapshot.squadTarget == null ? "null"
                        : "\"" + snapshot.squadTarget.getUUID() + "\"")
                .append(",\"explorationEpsilon\":").append(explorationEpsilon)
                .append(",\"rewardComponents\":")
                .append(CommanderOutcomeStats.INSTANCE.latestDecisionRewardJson(scopeId))
                .append(",\"rewardV1Components\":")
                .append(CommanderOutcomeStats.INSTANCE.latestDecisionRewardV1Json(scopeId))
                .append(",\"maids\":[");
        for (int i = 0; i < rows.size(); i++) {
            if (i > 0) record.append(',');
            TrajectoryMaid row = rows.get(i);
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
                    .append(",\"mask\":").append(snapshot.features.maskJson(maid.getUUID()))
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
            if (snapshot.features.arena()) {
                record.append(",\"candidates\":")
                        .append(snapshot.features.candidatesJson(maid.getUUID()));
            }
            record.append('}');
        }
        record.append(']');
        if (snapshot.features.arena()) {
            record.append(",\"enemyFeatures\":").append(snapshot.features.enemyFeaturesJson())
                    .append(",\"spatialRegions\":").append(snapshot.features.spatialRegionsJson())
                    .append(",\"transformerCandidates\":")
                    .append(snapshot.features.transformerCandidatesJson());
        }
        record.append('}');
        try {
            Path path = Path.of("commander_trajectory.jsonl");
            Files.writeString(path, record + System.lineSeparator(), StandardCharsets.UTF_8,
                    StandardOpenOption.CREATE, StandardOpenOption.APPEND);
        } catch (IOException e) {
            MaidMind.LOGGER.warn("[TransformerCommander] trajectory write failed: {}", e.toString());
        }
    }

    private static String vec(Vec3 v) {
        return "[" + v.x + "," + v.y + "," + v.z + "]";
    }

    private static int argmax(double[] values) {
        if (values == null || values.length == 0) return -1;
        int best = 0;
        double bestValue = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < values.length; i++) {
            if (values[i] > bestValue) {
                bestValue = values[i];
                best = i;
            }
        }
        return best;
    }

    private CommanderCommand rallyCommand(EntityMaid maid, Vec3 dest, long now) {
        return maid.position().distanceTo(dest) <= 1.5
                ? CommanderCommand.hold(maid.getUUID(), now, ORDER_DURATION_TICKS)
                : CommanderCommand.moveFixed(maid.getUUID(), dest, now, ORDER_DURATION_TICKS);
    }

    private static boolean isKnownRole(String role) {
        for (String candidate : CANONICAL_ROLES) {
            if (candidate.equals(role)) return true;
        }
        return false;
    }

    private static boolean roleAllowed(String role, CommanderFeatures.ActionMask mask,
                                       LivingEntity target) {
        if (mask == null) return role.equals("rally") || role.equals("retreat");
        return switch (role) {
            case "engage" -> mask.melee();
            case "engage-ranged" -> mask.ranged();
            case "retreat", "move" -> mask.move();
            case "rally" -> mask.move() || mask.hold();
            case "defend" -> mask.defend();
            case "guard" -> mask.guard();
            case "heal" -> mask.heal();
            default -> false;
        };
    }

    private static LivingEntity nearestEnemy(EntityMaid maid, List<LivingEntity> enemies) {
        LivingEntity nearest = null;
        double best = Double.POSITIVE_INFINITY;
        for (LivingEntity enemy : enemies) {
            if (enemy == null || !enemy.isAlive() || enemy.isRemoved()) continue;
            double dist = maid.distanceToSqr(enemy);
            if (dist < best) {
                best = dist;
                nearest = enemy;
            }
        }
        return nearest;
    }

    private void logTimingSummary() {
        if (timingMaidDecisions <= 0) return;
        double featureMs = timingFeatureNanos / 1_000_000.0 / timingMaidDecisions;
        double forwardMs = timingForwardNanos / 1_000_000.0 / timingMaidDecisions;
        double perMaidMs = timingModelNanos / 1_000_000.0 / timingMaidDecisions;
        double perDecisionMs = timingDecisions == 0 ? 0.0
                : timingModelNanos / 1_000_000.0 / timingDecisions;
        double sidecarComputeMs = sidecarCompleted == 0 ? 0.0
                : timingSidecarComputeNanos / 1_000_000.0 / sidecarCompleted;
        double sidecarRoundtripMs = sidecarCompleted == 0 ? 0.0
                : timingSidecarRoundtripNanos / 1_000_000.0 / sidecarCompleted;
        MaidMind.LOGGER.info(
                "[TransformerCommander] timing scope={} weights={} interval={} "
                        + "decisions={} maidDecisions={} avgFeatureMs={} avgForwardMs={} "
                        + "avgPerMaidMs={} avgPerDecisionMs={} keptOrders={} "
                        + "sidecarRequests={} sidecarCompleted={} sidecarFallbackJava={} "
                        + "sidecarSkipped={} sidecarTimeouts={} sidecarFailures={} "
                        + "avgSidecarComputeMs={} avgSidecarRoundtripMs={}",
                scope == null ? "global" : scope.id(), weightsFile, decisionIntervalTicks,
                timingDecisions, timingMaidDecisions,
                String.format(java.util.Locale.ROOT, "%.4f", featureMs),
                String.format(java.util.Locale.ROOT, "%.4f", forwardMs),
                String.format(java.util.Locale.ROOT, "%.4f", perMaidMs),
                String.format(java.util.Locale.ROOT, "%.4f", perDecisionMs),
                keptExistingOrders,
                sidecarRequests, sidecarCompleted, sidecarFallbackJava,
                sidecarSkipped, sidecarTimeouts, sidecarFailures,
                String.format(java.util.Locale.ROOT, "%.4f", sidecarComputeMs),
                String.format(java.util.Locale.ROOT, "%.4f", sidecarRoundtripMs));
    }
}
