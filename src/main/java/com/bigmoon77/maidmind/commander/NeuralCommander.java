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

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.UUID;

/**
 * Learned commander: MLP imitation of RuleCommander, weights exported by
 * tools/commander/imitation_prototype.py to commander_weights.json in the
 * server run directory. Same observation/order contract as the teacher.
 */
public final class NeuralCommander {
    public static final NeuralCommander INSTANCE = new NeuralCommander(null);
    private static final int DECISION_INTERVAL_TICKS = 40;
    private static final long ORDER_DURATION_TICKS = 80;

    private boolean enabled;
    private long nextDecisionTick;
    private long decisionIndex;
    private double[][] w1, w2, wr;
    private double[] b1, b2, br;

    private final CommanderScope scope;

    public NeuralCommander(CommanderScope scope) { this.scope = scope; }
    public CommanderScope scope() { return scope; }

    public boolean setEnabled(boolean enabled) {
        if (enabled && w1 == null && !loadWeights()) return false;
        this.enabled = enabled;
        MaidMind.LOGGER.info("[NeuralCommander] enabled={}", enabled);
        return true;
    }
    public boolean isEnabled() { return enabled; }
    public long decisionIndex() { return decisionIndex; }

    private boolean loadWeights() {
        try {
            Path path = Path.of("commander_weights.json");
            JsonObject root = new Gson().fromJson(Files.readString(path), JsonObject.class);
            w1 = matrix(root.getAsJsonArray("W1")); b1 = vector(root.getAsJsonArray("b1"));
            w2 = matrix(root.getAsJsonArray("W2")); b2 = vector(root.getAsJsonArray("b2"));
            wr = matrix(root.getAsJsonArray("Wr")); br = vector(root.getAsJsonArray("br"));
            MaidMind.LOGGER.info("[NeuralCommander] weights loaded: hidden={}", b1.length);
            return true;
        } catch (Exception e) {
            MaidMind.LOGGER.warn("[NeuralCommander] weights load failed: {}", e.toString());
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

    public void tick(MinecraftServer server) {
        if (!enabled || server == null) return;
        long now = server.overworld().getGameTime();
        if (now < nextDecisionTick) return;
        nextDecisionTick = now + DECISION_INTERVAL_TICKS;
        for (ServerLevel level : server.getAllLevels()) decide(level, now);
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
                        new AABB(centroid, centroid).inflate(32.0),
                        e -> (e instanceof Enemy
                                || e.getType().getCategory() == net.minecraft.world.entity.MobCategory.MONSTER)
                                && e.isAlive() && !e.isRemoved());
        enemies.sort(Comparator.comparingDouble(e -> e.distanceToSqr(squadCentroid)));
        LivingEntity target = enemies.isEmpty() ? null : enemies.get(0);

        CommanderOutcomeStats.INSTANCE.beginDecision(
                scope == null ? "global" : scope.id(), decisionIndex, now);
        for (int i = 0; i < maids.size(); i++) {
            EntityMaid maid = maids.get(i);
            double angle = 2.0 * Math.PI * i / maids.size();
            Vec3 rel = maid.position().subtract(centroid);
            Vec3 trel = target == null ? Vec3.ZERO : target.position().subtract(centroid);
            double[] x = {rel.x / 16, rel.z / 16,
                    maid.getHealth() / Math.max(1.0F, maid.getMaxHealth()),
                    target == null ? 0.0 : 1.0, trel.x / 16, trel.z / 16,
                    Math.sin(angle), Math.cos(angle)};
            double[] h = new double[b1.length];
            for (int j = 0; j < h.length; j++) {
                double s = b1[j];
                for (int k = 0; k < x.length; k++) s += x[k] * w1[k][j];
                h[j] = Math.tanh(s);
            }
            double[] destHeads = new double[6];
            double[] roleLogits = new double[3];
            for (int j = 0; j < h.length; j++) {
                for (int k = 0; k < 6; k++) destHeads[k] += h[j] * w2[j][k];
                for (int k = 0; k < 3; k++) roleLogits[k] += h[j] * wr[j][k];
            }
            int role = 0;
            for (int k = 1; k < 3; k++) if (roleLogits[k] + br[k] > roleLogits[role] + br[role]) role = k;
            Vec3 dest = centroid.add((destHeads[role * 2] + b2[role * 2]) * 16.0, 0,
                    (destHeads[role * 2 + 1] + b2[role * 2 + 1]) * 16.0);
            dest = new Vec3(dest.x, maid.position().y, dest.z);
            CommanderCommand command = role == 0 && maid.position().distanceTo(dest) <= 1.5
                    ? CommanderCommand.hold(maid.getUUID(), now, ORDER_DURATION_TICKS)
                    : CommanderCommand.moveFixed(maid.getUUID(), dest, now, ORDER_DURATION_TICKS);
            CommanderCommand issued = command.withRole(
                    role == 0 ? "rally" : role == 1 ? "engage" : "retreat");
            CommanderController.INSTANCE.issue(maid, issued);
            CommanderOutcomeStats.INSTANCE.onOrderIssued(maid, issued);
        }
        decisionIndex++;
        CommanderOutcomeStats.INSTANCE.endDecision();
    }
}
