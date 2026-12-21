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
 * NN commander v2: consumes the fixed 85-value feature vector from
 * {@link CommanderNn2Features}, predicts a role (classification)
 * and a destination offset (role-gated regression), and issues real commander
 * orders through {@link CommanderController}. Action masks are enforced; a
 * masked-out prediction falls back to the next highest-scoring valid role
 * (ultimately rally).
 *
 * <p>Loads weights exported by {@code tools/commander/train_nn2.py} from
 * {@code commander_weights2.json} in the server working directory.</p>
 */
public final class NeuralCommander2 {
    public static final NeuralCommander2 INSTANCE = new NeuralCommander2(null);
    private static final int DECISION_INTERVAL_TICKS = 40;
    private static final long ORDER_DURATION_TICKS = 80;
    private static final double ENEMY_SCAN_RADIUS = 32.0;
    private static final String[] KNOWN_ROLES = {
            "engage", "engage-ranged", "retreat", "rally", "defend", "guard", "heal", "move"
    };

    private boolean enabled;
    private long nextDecisionTick;
    private long decisionIndex;

    private String[] roles = new String[0];
    private int hiddenSize;
    private int roleCount;
    private double[][] w1, wd, wr;
    private double[] b1, bd, br;

    private final CommanderScope scope;

    public NeuralCommander2(CommanderScope scope) { this.scope = scope; }
    public CommanderScope scope() { return scope; }

    public boolean setEnabled(boolean enabled) {
        if (enabled && !loadWeights()) return false;
        this.enabled = enabled;
        MaidMind.LOGGER.info("[NeuralCommander2] enabled={} roles={}", enabled, roleCount);
        return true;
    }
    public boolean isEnabled() { return enabled; }
    public long decisionIndex() { return decisionIndex; }

    private boolean loadWeights() {
        try {
            Path path = Path.of("commander_weights2.json");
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
            w1 = matrix(root.getAsJsonArray("W1"));
            b1 = vector(root.getAsJsonArray("b1"));
            wr = matrix(root.getAsJsonArray("Wr"));
            br = vector(root.getAsJsonArray("br"));
            wd = matrix(root.getAsJsonArray("Wd"));
            bd = vector(root.getAsJsonArray("bd"));
            if (w1.length != CommanderNn2Features.FEATURE_COUNT) {
                throw new IllegalStateException("W1 input dim " + w1.length
                        + " != " + CommanderNn2Features.FEATURE_COUNT);
            }
            hiddenSize = b1.length;
            roleCount = roles.length;
            if (wr.length != hiddenSize || br.length != roleCount) {
                throw new IllegalStateException("role head dimension mismatch");
            }
            if (wd.length != hiddenSize || bd.length != roleCount * 2) {
                throw new IllegalStateException("destination head dimension mismatch");
            }
            for (double[] row : w1) {
                if (row.length != hiddenSize) throw new IllegalStateException("W1 hidden dim mismatch");
            }
            for (double[] row : wr) {
                if (row.length != roleCount) throw new IllegalStateException("Wr dim mismatch");
            }
            for (double[] row : wd) {
                if (row.length != roleCount * 2) throw new IllegalStateException("Wd dim mismatch");
            }
            MaidMind.LOGGER.info("[NeuralCommander2] weights loaded: hidden={} roles={}",
                    hiddenSize, List.of(roles));
            return true;
        } catch (Exception e) {
            MaidMind.LOGGER.warn("[NeuralCommander2] weights load failed: {}", e.toString());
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
        nextDecisionTick = now + DECISION_INTERVAL_TICKS;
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
        enemies.sort(Comparator.comparingDouble(e -> e.distanceToSqr(squadCentroid)));
        LivingEntity squadTarget = enemies.isEmpty() ? null : enemies.get(0);

        CommanderFeatures.DecisionFeatures decisionFeatures =
                CommanderFeatures.compute(level, scope, maids, enemies);

        CommanderOutcomeStats.INSTANCE.beginDecision(
                scope == null ? "global" : scope.id(), decisionIndex, now);
        for (EntityMaid maid : maids) {
            try {
                issueForMaid(maid, maids, enemies, squadTarget, decisionFeatures, now);
            } catch (RuntimeException e) {
                MaidMind.LOGGER.warn("[NeuralCommander2] decision failed for maid {}: {}",
                        maid.getUUID(), e.toString());
            }
        }
        decisionIndex++;
        CommanderOutcomeStats.INSTANCE.endDecision();
    }

    private void issueForMaid(EntityMaid maid, List<EntityMaid> maids,
                              List<LivingEntity> enemies, LivingEntity squadTarget,
                              CommanderFeatures.DecisionFeatures decisionFeatures, long now) {
        double[] x = CommanderNn2Features.build(
                maid, maids, enemies, decisionFeatures,
                squadTarget == null ? null : squadTarget.getUUID());
        double[] h = new double[hiddenSize];
        for (int j = 0; j < hiddenSize; j++) {
            double sum = b1[j];
            for (int k = 0; k < x.length; k++) sum += x[k] * w1[k][j];
            h[j] = Math.tanh(sum);
        }
        double[] logits = new double[roleCount];
        for (int r = 0; r < roleCount; r++) {
            double sum = br[r];
            for (int j = 0; j < hiddenSize; j++) sum += h[j] * wr[j][r];
            logits[r] = sum;
        }
        Integer[] order = new Integer[roleCount];
        for (int r = 0; r < roleCount; r++) order[r] = r;
        java.util.Arrays.sort(order, (a, b) -> Double.compare(logits[b], logits[a]));

        CommanderFeatures.MaidFeature maidFeature = decisionFeatures.maid(maid.getUUID());
        CommanderFeatures.ActionMask mask = maidFeature == null ? null : maidFeature.mask();
        LivingEntity target = nearestEnemy(maid, enemies);
        if (target == null) target = squadTarget;

        int chosen = -1;
        for (int index : order) {
            String role = roles[index];
            if (!roleAllowed(role, mask, target)) continue;
            // engage/engage-ranged need a live target; otherwise treat as masked.
            if ((role.equals("engage") || role.equals("engage-ranged")) && target == null) continue;
            chosen = index;
            break;
        }
        if (chosen < 0) {
            chosen = roleIndex("rally");
            if (chosen < 0) return;
        }
        String role = roles[chosen];
        double[] destOffsets = new double[2];
        for (int k = 0; k < 2; k++) {
            double sum = bd[chosen * 2 + k];
            for (int j = 0; j < hiddenSize; j++) {
                sum += h[j] * wd[j][chosen * 2 + k];
            }
            double value = Double.isFinite(sum) ? Math.max(-4.0, Math.min(4.0, sum)) : 0.0;
            destOffsets[k] = value;
        }
        Vec3 dest = new Vec3(maid.getX() + destOffsets[0] * 16.0,
                maid.getY(), maid.getZ() + destOffsets[1] * 16.0);
        dest = decisionFeatures.snapDestination(maid, role, dest);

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
        CommanderController.INSTANCE.issue(maid, command);
        CommanderOutcomeStats.INSTANCE.onOrderIssued(maid, command);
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
