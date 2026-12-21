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

import java.nio.file.Path;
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
    public boolean isEnabled() { return enabled; }
    public long decisionIndex() { return decisionIndex; }

    public void configure(int decisionIntervalTicks, String weightsFile) {
        this.decisionIntervalTicks = Math.max(1, decisionIntervalTicks);
        this.weightsFile = weightsFile == null || weightsFile.isBlank()
                ? DEFAULT_WEIGHTS_FILE : weightsFile;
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
                "[TransformerCommander] enabled={} interval={} weights={} schema={} sidecar={} fallback={}",
                enabled, decisionIntervalTicks, weightsFile,
                model == null ? "none" : model.schema(),
                sidecarMode ? TransformerSidecarClient.INSTANCE.describe() : "off",
                sidecarMode ? TransformerSidecarClient.fallbackMode() : "n/a");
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

    private void applyDecision(DecisionSnapshot snapshot,
                               TransformerCommanderModel.Outputs outputs) {
        CommanderOutcomeStats.INSTANCE.beginDecision(
                scope == null ? "global" : scope.id(), decisionIndex, snapshot.decisionTick);
        int slots = Math.min(TransformerCommanderModel.MAX_MAIDS, snapshot.maids.size());
        for (int slot = 0; slot < slots; slot++) {
            EntityMaid maid = snapshot.maids.get(slot);
            if (maid == null || !maid.isAlive() || maid.isRemoved()) continue;
            try {
                issueForMaid(maid, snapshot.maids, snapshot.enemies, snapshot.squadTarget,
                        snapshot.features, outputs, slot, snapshot.decisionTick);
            } catch (RuntimeException e) {
                MaidMind.LOGGER.warn("[TransformerCommander] decision failed for maid {}: {}",
                        maid.getUUID(), e.toString());
            }
        }
        timingDecisions++;
        decisionIndex++;
        CommanderOutcomeStats.INSTANCE.endDecision();
    }

    private void issueForMaid(EntityMaid maid, List<EntityMaid> maids,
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

        int chosen = -1;
        double bestScore = Double.NEGATIVE_INFINITY;
        for (int r = 0; r < roles.length; r++) {
            String role = roles[r];
            if (!isKnownRole(role)) continue;
            if (!roleAllowed(role, mask, target)) continue;
            if ((role.equals("engage") || role.equals("engage-ranged")) && target == null) continue;
            if (r < outputs.roleLogits[slot].length && outputs.roleLogits[slot][r] > bestScore) {
                bestScore = outputs.roleLogits[slot][r];
                chosen = r;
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
