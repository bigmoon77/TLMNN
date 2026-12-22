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
 * Phase 2 rule-based commander: the teacher whose decisions the learned
 * commander will imitate. Every decision interval it observes the squad
 * and nearby hostiles, then issues one structured order per maid through
 * CommanderController. Decisions are appended as JSONL trajectory records
 * (observation summary + issued orders) for later imitation learning.
 */
public final class RuleCommander {
    public static final RuleCommander INSTANCE = new RuleCommander(null);
    private static final int DECISION_INTERVAL_TICKS = 40;
    private static final long ORDER_DURATION_TICKS = 80;
    private static final double ENEMY_SCAN_RADIUS = 32.0;
    private static final double ENGAGE_RING_RADIUS = 4.0;
    private static final double RETREAT_HEALTH_FRACTION = 0.35;
    private static final double RETREAT_DISTANCE = 10.0;

    private boolean enabled;
    private long nextDecisionTick;
    private long decisionIndex;

    private final CommanderScope scope;

    public RuleCommander(CommanderScope scope) { this.scope = scope; }
    public CommanderScope scope() { return scope; }

    public void setEnabled(boolean enabled) {
        this.enabled = enabled;
        MaidMind.LOGGER.info("[RuleCommander] enabled={}", enabled);
    }
    public boolean isEnabled() { return enabled; }
    public long decisionIndex() { return decisionIndex; }

    public void tick(MinecraftServer server) {
        if (!enabled || server == null) return;
        long now = server.overworld().getGameTime();
        if (now < nextDecisionTick) return;
        nextDecisionTick = now + DECISION_INTERVAL_TICKS;
        for (ServerLevel level : server.getAllLevels()) {
            decide(level, now);
        }
    }

    private void decide(ServerLevel level, long now) {
        if (scope != null && !scope.appliesTo(level)) return;
        List<EntityMaid> maids = new ArrayList<>();
        List<LivingEntity> registeredEnemies = new ArrayList<>();
        if (scope != null) {
            // Arena scope: only combatants registered by UUID at spawn.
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
        LivingEntity target = enemies.isEmpty() ? null : enemies.get(0);

        // Observation-only judgment materials; decisions below are unchanged.
        CommanderFeatures.DecisionFeatures features =
                CommanderFeatures.compute(level, scope, maids, enemies);

        StringBuilder record = new StringBuilder();
        record.append("{\"schemaVersion\":2,\"scope\":")
                .append(scope == null ? "null" : "\"" + scope.id() + "\"")
                .append(",\"decision\":").append(decisionIndex)
                .append(",\"tick\":").append(now)
                .append(",\"dimension\":\"").append(level.dimension().location()).append('"')
                .append(",\"centroid\":").append(vec(centroid))
                .append(",\"enemies\":").append(enemies.size())
                .append(",\"target\":").append(target == null ? "null"
                        : "\"" + target.getUUID() + "\"")
                .append(",\"maids\":[");

        CommanderOutcomeStats.INSTANCE.beginDecision(
                scope == null ? "global" : scope.id(), decisionIndex, now);
        for (int i = 0; i < maids.size(); i++) {
            EntityMaid maid = maids.get(i);
            CommanderCommand command;
            String role;
            float healthFraction = maid.getHealth() / Math.max(1.0F, maid.getMaxHealth());
            if (target != null && healthFraction < RETREAT_HEALTH_FRACTION) {
                Vec3 away = maid.position().subtract(target.position());
                away = new Vec3(away.x, 0, away.z);
                if (away.lengthSqr() < 0.01) away = new Vec3(1, 0, 0);
                Vec3 dest = maid.position().add(away.normalize().scale(RETREAT_DISTANCE));
                dest = features.snapDestination(maid, "retreat", dest);
                command = CommanderCommand.moveFixed(maid.getUUID(), dest, now, ORDER_DURATION_TICKS);
                role = "retreat";
            } else if (target != null) {
                double angle = 2.0 * Math.PI * i / maids.size();
                Vec3 dest = target.position().add(
                        Math.cos(angle) * ENGAGE_RING_RADIUS, 0, Math.sin(angle) * ENGAGE_RING_RADIUS);
                boolean dangerous = target instanceof net.minecraft.world.entity.monster.Creeper
                        || target.getMaxHealth() >= 100.0F;
                // Arena arm weapon measurement: an explicitly configured ranged arm
                // weapon is preferred from the start so the arm actually shoots, even
                // when health is still high. Non-arena maids have no arm and keep the
                // original dangerous/low-health rule.
                boolean preferredRanged = ArenaController.INSTANCE.hasArenaArmWeapon(maid);
                boolean ranged = dangerous || healthFraction < 0.6F || preferredRanged;
                if (ranged) {
                    // Commander assigns an approximate firing position:
                    // ring of 12 blocks around the target, spread by slot.
                    double firingAngle = 2.0 * Math.PI * i / maids.size();
                    Vec3 firingPos = target.position().add(
                            Math.cos(firingAngle) * 12.0, 0, Math.sin(firingAngle) * 12.0);
                    firingPos = features.snapDestination(maid, "engage-ranged", firingPos);
                    command = CommanderCommand.attackRanged(maid.getUUID(), target.getUUID(),
                            firingPos, now, ORDER_DURATION_TICKS);
                    role = "engage-ranged";
                } else {
                    command = CommanderCommand.attack(maid.getUUID(), target.getUUID(), now, ORDER_DURATION_TICKS);
                    role = "engage";
                }
            } else {
                double angle = 2.0 * Math.PI * i / maids.size();
                Vec3 dest = centroid.add(Math.cos(angle) * 2.0, 0, Math.sin(angle) * 2.0);
                dest = features.snapDestination(maid, "rally", dest);
                command = maid.position().distanceTo(dest) <= 1.5
                        ? CommanderCommand.hold(maid.getUUID(), now, ORDER_DURATION_TICKS)
                        : CommanderCommand.moveFixed(maid.getUUID(), dest, now, ORDER_DURATION_TICKS);
                role = "rally";
            }
            command = command.withRole(role);
            CommanderController.Status status = CommanderController.INSTANCE.issue(maid, command);
            CommanderOutcomeStats.INSTANCE.onOrderIssued(maid, command);
            int livingEnemies = 0;
            for (LivingEntity enemy : enemies) {
                if (enemy != null && enemy.isAlive() && !enemy.isRemoved()) livingEnemies++;
            }
            CommanderNn2History.Snapshot history =
                    CommanderNn2History.snapshot(maid, now, livingEnemies);
            double[] nn2Features = CommanderNn2Features.build(
                    maid, maids, enemies, features,
                    target == null ? null : target.getUUID());
            double[] nn2RiskFeatures = CommanderNn2Features.buildRiskFeatures(
                    maid, maids, enemies, features,
                    target == null ? null : target.getUUID());
            CommanderNn2Outcome.Snapshot outcome = CommanderNn2Outcome.snapshot(maid);
            CommanderNn2History.recordDecision(maid, role, command.destination(),
                    now, livingEnemies, nn2Features);
            if (i > 0) record.append(',');
            record.append("{\"uuid\":\"").append(maid.getUUID()).append('"')
                    .append(",\"pos\":").append(vec(maid.position()))
                    .append(",\"health\":").append(maid.getHealth())
                    .append(",\"maxHealth\":").append(maid.getMaxHealth())
                    .append(",\"role\":\"").append(role).append('"')
                    .append(",\"order\":\"").append(command.type()).append('"')
                    .append(",\"dest\":").append(command.destination() == null ? "null" : vec(command.destination()))
                    .append(",\"status\":\"").append(status).append('"')
                    .append(",\"mask\":").append(features.maskJson(maid.getUUID()));
            record.append(",\"nn2Features\":[");
            for (int f = 0; f < nn2Features.length; f++) {
                if (f > 0) record.append(',');
                record.append(nn2Features[f]);
            }
            record.append(']');
            record.append(",\"nn2RiskFeatures\":[");
            for (int f = 0; f < nn2RiskFeatures.length; f++) {
                if (f > 0) record.append(',');
                record.append(nn2RiskFeatures[f]);
            }
            record.append(']');
            record.append(",\"nn2OutcomeFeatures\":[");
            for (int f = 0; f < outcome.features.length; f++) {
                if (f > 0) record.append(',');
                record.append(outcome.features[f]);
            }
            record.append(']');
            record.append(",\"outcomeContext\":{\"lastEpisodeResult\":")
                    .append(outcome.lastEpisodeResult == null ? "null"
                            : "\"" + outcome.lastEpisodeResult + "\"")
                    .append(",\"lastEpisodeMaidDeaths\":").append(outcome.lastEpisodeMaidDeaths)
                    .append(",\"recentMaxDamageTakenPerHit\":")
                    .append(outcome.recentMaxDamageTakenPerHit)
                    .append(",\"episodesVsEnemyType\":").append(outcome.episodesVsEnemyType)
                    .append(",\"recentWindowTicks\":").append(outcome.recentWindowTicks)
                    .append('}');
            // v4 previous-decision history snapshot (raw values plus the
            // Java-computed 16-value feature block). export_dataset.py
            // reconstructs the block per maid in decision order and only uses
            // the raw event damage counters here.
            record.append(",\"history\":{\"previousRole\":")
                    .append(history.previousRole == null ? "null"
                            : "\"" + history.previousRole + "\"")
                    .append(",\"ticksSinceRoleChange\":").append(history.ticksSinceRoleChange)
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
        record.append(",\"rewardComponents\":")
                .append(CommanderOutcomeStats.INSTANCE.latestDecisionRewardJson(
                        scope == null ? "global" : scope.id()));
        record.append(",\"rewardV1Components\":")
                .append(CommanderOutcomeStats.INSTANCE.latestDecisionRewardV1Json(
                        scope == null ? "global" : scope.id()));
        record.append('}');
        decisionIndex++;
        CommanderOutcomeStats.INSTANCE.endDecision();
        appendTrajectory(record.toString());
    }

    private static String vec(Vec3 v) {
        return "[" + v.x + "," + v.y + "," + v.z + "]";
    }

    private void appendTrajectory(String line) {
        try {
            Path path = Path.of("commander_trajectory.jsonl");
            Files.writeString(path, line + System.lineSeparator(), StandardCharsets.UTF_8,
                    StandardOpenOption.CREATE, StandardOpenOption.APPEND);
        } catch (IOException e) {
            MaidMind.LOGGER.warn("[RuleCommander] trajectory write failed: {}", e.toString());
        }
    }

    public List<String> summary() {
        List<String> lines = new ArrayList<>();
        lines.add("[RuleCommander] enabled=" + enabled + " decisions=" + decisionIndex);
        return lines;
    }
}
