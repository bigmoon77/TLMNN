package com.bigmoon77.maidmind.commander;

import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * Standalone self-test for adaptive candidate-cell refinement ON/OFF
 * invariants. Run after compiling:
 * java -cp build/classes/java/main;build/classes/java/test
 *   com.bigmoon77.maidmind.commander.AdaptiveCellRefinementSelfTest
 */
public final class AdaptiveCellRefinementSelfTest {
    private static void check(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }

    public static void main(String[] args) {
        // OFF is always identical to the legacy coarse-only candidate list.
        check(AdaptiveCellRefinement.refinementOffsets(
                false, true, 9, 0).isEmpty(), "OFF must not add refined cells");
        check(AdaptiveCellRefinement.refinementOffsets(
                false, true, 1, 0).isEmpty(), "OFF must not add refined cells");
        // Uniform / flat cells on a boundary flag false stay coarse.
        check(AdaptiveCellRefinement.refinementOffsets(
                true, false, 9, 0).isEmpty(), "uniform cells must stay coarse");
        // Boundary cells on ON add the 8 interior sub-cells.
        List<int[]> eight = AdaptiveCellRefinement.refinementOffsets(
                true, true, 9, 0);
        check(eight.size() == 8, "boundary cell should add 8 sub-cells");
        Set<String> keys = new HashSet<>();
        for (int[] offset : eight) {
            check(Math.abs(offset[0]) <= 1 && Math.abs(offset[1]) <= 1,
                    "offset outside sub-cell range");
            check(offset[0] != 0 || offset[1] != 0, "center must not be duplicated");
            check(keys.add(offset[0] + "," + offset[1]), "duplicate offset");
        }
        // Cap of 25 total candidates is enforced.
        check(AdaptiveCellRefinement.refinementOffsets(
                true, true, 9, 12).size() == 4, "cap must leave 4 slots at 21/25");
        check(AdaptiveCellRefinement.refinementOffsets(
                true, true, 9, 16).isEmpty(), "no slots remain at 25/25");
        check(AdaptiveCellRefinement.refinementOffsets(
                true, true, 25, 0).isEmpty(), "base at cap adds nothing");
        // Boundary threshold behaviour.
        check(AdaptiveCellRefinement.exposureDiffers(1.0, 0.5, 0.5, 0.5),
                "exposure difference at 0.5 must be boundary");
        check(AdaptiveCellRefinement.exposureDiffers(1.0, 0.5, 1.0, 0.0),
                "rangedExposure difference at 0.5 must be boundary");
        check(!AdaptiveCellRefinement.exposureDiffers(0.5, 0.5, 0.505, 0.505),
                "tiny below-threshold difference is not a boundary");
        System.out.println("AdaptiveCellRefinementSelfTest OK");
    }
}
