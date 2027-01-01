package com.bigmoon77.maidmind.commander;

/**
 * Spatial context features appended to the commander observation
 * (experiment exp/spatial-features, 2026-12-23 / parallel exp 16 dims).
 *
 * <p>Heading-relative (forward = toward the nearest enemy), normalized and
 * clipped, and never contain absolute coordinates.</p>
 *
 * <pre>
 *  0 allyA forward   1 allyA right    2 allyA distance
 *  3 allyB forward   4 allyB right    5 allyB distance
 *  6 clearance back  7 clearance left 8 clearance right
 *  9 los to nearest enemy (1/0)
 * 10 in cover (1 when LOS blocked, else 0)
 * 11 nearest-enemy distance (normalized, -1 when no enemy)
 * 12 enemy inverse distance 1/(1+d)
 * 13 enemy inverse distance squared 1/(1+d)^2
 * 14 enemy distance squared, clipped
 * 15 enemy relative forward component, signed square
 * </pre>
 */
final class SpatialFeatures {
    static final int DIM = 16;
    static final double DIST_SCALE = 16.0;
    static final double CLEARANCE_MAX = 12.0;

    private SpatialFeatures() {}

    /** Supplies walkable clearance in blocks along a unit direction. */
    interface ClearanceProbe {
        double clearance(double dirX, double dirZ);
    }

    static double[] compute(double[] self, double[][] allies, double[] enemy,
                            boolean los, ClearanceProbe probe) {
        double[] out = new double[DIM];
        double fx = 0.0, fz = -1.0;
        double enemyDist = -1.0;
        if (enemy != null) {
            double dx = enemy[0] - self[0];
            double dz = enemy[1] - self[1];
            double len = Math.hypot(dx, dz);
            enemyDist = len;
            if (len > 1e-6) {
                fx = dx / len;
                fz = dz / len;
            }
        }
        double rx = -fz, rz = fx;

        for (int i = 0; i < 2; i++) {
            if (allies == null || i >= allies.length || allies[i] == null) continue;
            double dx = allies[i][0] - self[0];
            double dz = allies[i][1] - self[1];
            out[i * 3] = clip((dx * fx + dz * fz) / DIST_SCALE);
            out[i * 3 + 1] = clip((dx * rx + dz * rz) / DIST_SCALE);
            out[i * 3 + 2] = clip01(Math.hypot(dx, dz) / DIST_SCALE);
        }

        if (probe != null) {
            out[6] = clip01(probe.clearance(-fx, -fz) / CLEARANCE_MAX);
            out[7] = clip01(probe.clearance(-rx, -rz) / CLEARANCE_MAX);
            out[8] = clip01(probe.clearance(rx, rz) / CLEARANCE_MAX);
        } else {
            out[6] = out[7] = out[8] = 1.0;
        }

        out[9] = enemy != null && los ? 1.0 : 0.0;
        out[10] = enemy != null && !los ? 1.0 : 0.0;
        out[11] = enemyDist < 0 ? -1.0 : clip01(enemyDist / DIST_SCALE);
        if (enemyDist >= 0) {
            double inv = 1.0 / (1.0 + enemyDist);
            out[12] = inv;
            out[13] = inv * inv;
            double dn = enemyDist / DIST_SCALE;
            out[14] = clip01(dn * dn);
            double fwd = clip((enemy[0] - self[0]) * fx / DIST_SCALE
                    + (enemy[1] - self[1]) * fz / DIST_SCALE);
            out[15] = Math.signum(fwd) * fwd * fwd;
        }
        return out;
    }

    private static double clip(double v) {
        return Math.max(-1.0, Math.min(1.0, v));
    }

    private static double clip01(double v) {
        return Math.max(0.0, Math.min(1.0, v));
    }

    static String toJson(double[] features) {
        StringBuilder json = new StringBuilder("[");
        for (int i = 0; i < features.length; i++) {
            if (i > 0) json.append(',');
            json.append(String.format(java.util.Locale.ROOT, "%.4f", features[i]));
        }
        return json.append(']').toString();
    }
}
