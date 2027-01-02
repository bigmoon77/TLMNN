package com.bigmoon77.maidmind.commander;

import java.util.ArrayList;
import java.util.List;

/**
 * Pure decision helpers for adaptive occlusion-boundary candidate-cell
 * refinement. Kept free of Minecraft types so the ON/OFF invariants can be
 * checked without loading the game runtime.
 */
final class AdaptiveCellRefinement {
    /** Minimum coarse-neighbour exposure difference that marks a boundary cell. */
    static final double BOUNDARY_EPSILON = 0.01;
    /** Hard cap on observation candidates: 9 coarse + up to 16 refined. */
    static final int CANDIDATE_LIMIT = 25;
    /** 1-block sub-cell offsets inside a 3-block coarse cell (center excluded). */
    static final int[][] SUB_CELL_OFFSETS = {
            {-1, -1}, {0, -1}, {1, -1}, {-1, 0}, {1, 0}, {-1, 1}, {0, 1}, {1, 1}
    };

    private AdaptiveCellRefinement() {}

    /** True when two neighbouring coarse cells differ enough in occlusion. */
    static boolean exposureDiffers(double exposure, double rangedExposure,
                                   double neighborExposure, double neighborRangedExposure) {
        return Math.abs(neighborRangedExposure - rangedExposure) >= BOUNDARY_EPSILON
                || Math.abs(neighborExposure - exposure) >= BOUNDARY_EPSILON;
    }

    /**
     * Sub-cell offsets to add for one coarse candidate cell. Disabled or
     * non-boundary cells return an empty list; the remaining budget enforces
     * the global candidate cap.
     */
    static List<int[]> refinementOffsets(boolean enabled, boolean boundary,
                                         int coarseCount, int refinedSoFar) {
        List<int[]> offsets = new ArrayList<>();
        if (!enabled || !boundary) return offsets;
        int remaining = CANDIDATE_LIMIT - coarseCount - refinedSoFar;
        if (remaining <= 0) return offsets;
        for (int[] offset : SUB_CELL_OFFSETS) {
            if (offsets.size() >= remaining) break;
            offsets.add(offset);
        }
        return offsets;
    }
}
