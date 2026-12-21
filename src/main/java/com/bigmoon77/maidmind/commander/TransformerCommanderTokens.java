package com.bigmoon77.maidmind.commander;

import com.bigmoon77.maidmind.commander.CommanderFeatures.DecisionFeatures;
import com.bigmoon77.maidmind.commander.CommanderFeatures.EnemyFeature;
import com.bigmoon77.maidmind.commander.CommanderFeatures.SpatialRegion;
import com.bigmoon77.maidmind.commander.CommanderFeatures.TransformerCandidate;
import com.github.tartaricacid.touhoulittlemaid.entity.passive.EntityMaid;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.phys.Vec3;

import java.util.List;
import java.util.UUID;

/**
 * Builds the fixed 76-token content/position/mask arrays for the Transformer
 * commander from live {@link CommanderFeatures.DecisionFeatures}. The formulas
 * mirror {@code tools/commander/export_transformer_dataset.py}.
 */
public final class TransformerCommanderTokens {
    public static final class Tokens {
        public final float[][] content;
        public final float[][] pos;
        public final boolean[] mask;
        public final int[] types;

        Tokens(float[][] content, float[][] pos, boolean[] mask, int[] types) {
            this.content = content;
            this.pos = pos;
            this.mask = mask;
            this.types = types;
        }
    }

    private TransformerCommanderTokens() {}

    private static double clamp01(double v) {
        if (!Double.isFinite(v) || v <= 0.0) return 0.0;
        if (v >= 1.0) return 1.0;
        return v;
    }

    private static double normalizeDamage(Double value) {
        if (value == null || !Double.isFinite(value) || value < 0.0) return 0.0;
        return clamp01(value / 24.0);
    }

    private static void setPosition(float[][] pos, int index, Vec3 position, Vec3 centroid) {
        if (position == null || centroid == null) return;
        double dx = position.x - centroid.x;
        double dy = position.y - centroid.y;
        double dz = position.z - centroid.z;
        double horizontal = Math.sqrt(dx * dx + dz * dz);
        pos[index][0] = (float) Math.max(-1.0, Math.min(1.0, dx / 32.0));
        pos[index][1] = (float) Math.max(-1.0, Math.min(1.0, dz / 32.0));
        pos[index][2] = (float) Math.max(-1.0, Math.min(1.0, dy / 16.0));
        pos[index][3] = (float) clamp01(horizontal / 32.0);
        if (horizontal > 1e-6) {
            pos[index][4] = (float) (dx / horizontal);
            pos[index][5] = (float) (dz / horizontal);
        }
    }

    private static void writeRelative(float[] row, int offset, double cx, double cz, Vec3 ref) {
        if (ref == null) return;
        double dx = cx - ref.x;
        double dz = cz - ref.z;
        double horizontal = Math.sqrt(dx * dx + dz * dz);
        row[offset] = (float) Math.max(-1.0, Math.min(1.0, dx / 32.0));
        row[offset + 1] = (float) Math.max(-1.0, Math.min(1.0, dz / 32.0));
        row[offset + 2] = (float) clamp01(horizontal / 32.0);
        if (horizontal > 1e-6) {
            row[offset + 3] = (float) (dx / horizontal);
            row[offset + 4] = (float) (dz / horizontal);
        }
    }

    public static int[] baseTypes() {
        int[] types = new int[TransformerCommanderModel.TOKEN_COUNT];
        for (int i = 1; i <= TransformerCommanderModel.MAX_MAIDS; i++) {
            types[i] = TransformerCommanderModel.TYPE_MAID;
        }
        for (int i = 0; i < TransformerCommanderModel.MAX_ENEMIES; i++) {
            types[TransformerCommanderModel.ENEMY_START + i] =
                    TransformerCommanderModel.TYPE_ENEMY;
        }
        for (int i = 0; i < TransformerCommanderModel.NUM_SPATIAL; i++) {
            types[TransformerCommanderModel.SPATIAL_START + i] =
                    TransformerCommanderModel.TYPE_SPATIAL;
        }
        for (int i = 0; i < TransformerCommanderModel.MAX_CANDIDATES; i++) {
            types[TransformerCommanderModel.CANDIDATE_START + i] =
                    TransformerCommanderModel.TYPE_CANDIDATE;
        }
        types[0] = TransformerCommanderModel.TYPE_COMMANDER;
        return types;
    }

    public static Tokens build(List<EntityMaid> maids, List<LivingEntity> enemies,
                               DecisionFeatures features, UUID targetUuid) {
        int T = TransformerCommanderModel.TOKEN_COUNT;
        int C = TransformerCommanderModel.CONTENT_DIM;
        int P = TransformerCommanderModel.POS_DIM;
        float[][] content = new float[T][C];
        float[][] pos = new float[T][P];
        boolean[] mask = new boolean[T];
        int[] types = baseTypes();
        int maidCount = Math.min(TransformerCommanderModel.MAX_MAIDS, maids.size());
        Vec3 centroid = Vec3.ZERO;
        if (maidCount > 0) {
            for (int i = 0; i < maidCount; i++) centroid = centroid.add(maids.get(i).position());
            centroid = centroid.scale(1.0 / maidCount);
        }
        List<EnemyFeature> enemyFeatures = features.enemyFeatures();
        List<SpatialRegion> spatial = features.spatialRegions();
        List<TransformerCandidate> candidates = features.transformerCandidates();

        // Commander token.
        mask[0] = true;
        float[] commander = content[0];
        commander[0] = (float) clamp01(maidCount / 8.0);
        double healthSum = 0.0;
        int melee = 0;
        int ranged = 0;
        for (int i = 0; i < maidCount; i++) {
            EntityMaid maid = maids.get(i);
            double maxHealth = Math.max(1.0, maid.getMaxHealth());
            healthSum += clamp01(maid.getHealth() / maxHealth);
            CommanderFeatures.MaidFeature mf = features.maid(maid.getUUID());
            if (mf != null && mf.mask() != null) {
                if (mf.mask().melee()) melee++;
                if (mf.mask().ranged()) ranged++;
            }
        }
        if (maidCount > 0) {
            commander[1] = (float) clamp01(healthSum / maidCount);
            commander[2] = (float) clamp01(melee / (double) maidCount);
            commander[3] = (float) clamp01(ranged / (double) maidCount);
        }
        int enemyCount = enemies == null ? 0 : enemies.size();
        if (enemyCount == 0 && enemyFeatures != null) enemyCount = enemyFeatures.size();
        commander[4] = (float) clamp01(enemyCount / 8.0);
        boolean anyRanged = false;
        if (enemyFeatures != null) {
            for (EnemyFeature ef : enemyFeatures) {
                if (ef.ranged()) {
                    anyRanged = true;
                    break;
                }
            }
        }
        commander[5] = anyRanged ? 1.0f : 0.0f;
        commander[6] = spatial != null && !spatial.isEmpty() ? 1.0f : 0.0f;
        commander[7] = (float) clamp01(
                (candidates == null ? 0 : candidates.size()) / 48.0);

        // Maid tokens.
        for (int i = 0; i < maidCount; i++) {
            EntityMaid maid = maids.get(i);
            int index = TransformerCommanderModel.MAID_START + i;
            mask[index] = true;
            double[] nn2 = CommanderNn2Features.build(maid, maids, enemies,
                    features, targetUuid);
            for (int k = 0; k < 85 && k < nn2.length; k++) {
                content[index][k] = (float) clamp01(nn2[k]);
            }
            setPosition(pos, index, maid.position(), centroid);
        }

        // Enemy tokens.
        int enemySlots = enemyFeatures == null ? 0
                : Math.min(TransformerCommanderModel.MAX_ENEMIES, enemyFeatures.size());
        for (int j = 0; j < enemySlots; j++) {
            EnemyFeature enemy = enemyFeatures.get(j);
            int index = TransformerCommanderModel.ENEMY_START + j;
            mask[index] = true;
            float[] row = content[index];
            double maxHealth = Math.max(1.0, enemy.maxHealth());
            row[0] = 1.0f;
            row[1] = enemy.ranged() ? 1.0f : 0.0f;
            row[2] = (float) clamp01(enemy.health() / maxHealth);
            row[3] = (float) clamp01(maxHealth / 100.0);
            row[4] = (float) clamp01(enemy.speed());
            row[5] = (float) clamp01(enemy.distSquadCentroid() / 32.0);
            row[6] = (float) normalizeDamage(enemy.weaponClassDamage() == null
                    ? null : enemy.weaponClassDamage().get("normal"));
            row[7] = (float) normalizeDamage(enemy.weaponClassDamage() == null
                    ? null : enemy.weaponClassDamage().get("beam"));
            row[8] = (float) normalizeDamage(enemy.weaponClassDamage() == null
                    ? null : enemy.weaponClassDamage().get("explosive"));
            row[9] = targetUuid != null && targetUuid.equals(enemy.uuid()) ? 1.0f : 0.0f;
            row[10] = (float) clamp01(enemy.meleeDamage() / 200.0);
            row[11] = (float) clamp01(Math.max(0.0, enemy.attackDamage()) / 200.0);
            row[12] = (float) clamp01(enemy.observedMeanDamage() / 200.0);
            row[13] = (float) clamp01(enemy.observedMaxDamage() / 200.0);
            Vec3 enemyPos = enemy.position() == null ? centroid : enemy.position();
            setPosition(pos, index, enemyPos, centroid);
        }

        // Spatial tokens.
        int spatialCount = spatial == null ? 0
                : Math.min(TransformerCommanderModel.NUM_SPATIAL, spatial.size());
        for (int r = 0; r < spatialCount; r++) {
            SpatialRegion region = spatial.get(r);
            int index = TransformerCommanderModel.SPATIAL_START + r;
            mask[index] = true;
            float[] row = content[index];
            row[0] = (float) clamp01(region.walkableRate());
            row[1] = (float) clamp01(region.coverRate());
            row[2] = (float) clamp01(region.meanRangedExposure());
            row[3] = (float) clamp01(region.maxRangedExposure());
            row[4] = (float) clamp01(region.enemyCount());
            row[5] = (float) clamp01(region.allyCount());
            row[6] = (r / 4) / 3.0f;
            row[7] = (r % 4) / 3.0f;
            row[8] = (float) clamp01(region.maxApproachRisk() / 200.0);
            setPosition(pos, index, region.position(), centroid);
        }

        // Target enemy position for candidate relative-to-target features.
        Vec3 targetPos = null;
        if (targetUuid != null && enemyFeatures != null) {
            for (EnemyFeature ef : enemyFeatures) {
                if (targetUuid.equals(ef.uuid())) {
                    targetPos = ef.position();
                    break;
                }
            }
        }
        // Candidate tokens.
        int candidateCount = candidates == null ? 0
                : Math.min(TransformerCommanderModel.MAX_CANDIDATES, candidates.size());
        for (int k = 0; k < candidateCount; k++) {
            TransformerCandidate candidate = candidates.get(k);
            int index = TransformerCommanderModel.CANDIDATE_START + k;
            mask[index] = true;
            float[] row = content[index];
            double meleeThreat = candidate.meleeThreat();
            boolean escapeExists = candidate.escapeExists();
            double escapeTime = Math.max(0.0, candidate.escapeTime());
            double escapeExposure = Math.max(0.0, candidate.escapeExposure());
            double allyLine = candidate.allyLineDistance();
            double distEnemy = candidate.distEnemy();
            row[0] = (float) clamp01(candidate.exposure());
            row[1] = (float) clamp01(candidate.rangedExposure());
            row[2] = (float) (meleeThreat < 0.0 ? 0.0
                    : (meleeThreat >= 1e9 ? 0.0 : clamp01(1.0 - meleeThreat / 32.0)));
            row[3] = (float) (meleeThreat >= 0.0 ? clamp01(meleeThreat / 32.0) : 0.0);
            row[4] = escapeExists ? 1.0f : 0.0f;
            row[5] = (float) (escapeExists
                    ? clamp01(1.0 / (1.0 + escapeTime / 40.0 + escapeExposure / 10.0)) : 0.0);
            row[6] = (float) clamp01(escapeTime / 200.0);
            row[7] = (float) clamp01(escapeExposure / 40.0);
            row[8] = (float) clamp01(candidate.exits() / 4.0);
            row[9] = (float) (allyLine < 0.0 ? 1.0 : clamp01(allyLine / 32.0));
            row[10] = (float) clamp01(candidate.alliesAtRisk() / 3.0);
            row[11] = candidate.losToTarget() ? 1.0f : 0.0f;
            row[12] = (float) (distEnemy < 0.0 ? 1.0 : clamp01(distEnemy / 32.0));
            row[13] = 1.0f;
            Vec3 cellPos = candidate.cell();
            if (cellPos != null) {
                writeRelative(row, 14, cellPos.x, cellPos.z, targetPos);
                row[19] = targetPos != null ? 1.0f : 0.0f;
                for (int maidI = 0; maidI < TransformerCommanderModel.MAX_MAIDS; maidI++) {
                    Vec3 ref = maidI < maidCount ? maids.get(maidI).position() : null;
                    writeRelative(row, 20 + maidI * 5, cellPos.x, cellPos.z, ref);
                }
            }
            // Cell approach-risk features (v1 content columns appended after
            // the candidate slot one-hot block so earlier columns stay stable).
            row[83] = (float) clamp01(candidate.approachRisk() / 200.0);
            row[84] = candidate.lethalRisk() ? 1.0f : 0.0f;
            // Candidate slot positional feature (one-hot over the 48 ordered slots).
            if (k < TransformerCommanderModel.MAX_CANDIDATES) row[35 + k] = 1.0f;
            setPosition(pos, index, cellPos, centroid);
        }
        return new Tokens(content, pos, mask, types);
    }
}
