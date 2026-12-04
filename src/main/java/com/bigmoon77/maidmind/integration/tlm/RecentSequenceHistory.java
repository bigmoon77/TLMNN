package com.bigmoon77.maidmind.integration.tlm;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;

/**
 * Keeps compact summaries of the ten most recently completed policy sequences per maid.
 *
 * Feature layout: six normalized action counts, scaled reward, terminal flag,
 * normalized action count, and the first seven normalized maid observation features.
 */
public final class RecentSequenceHistory {
    public static final int HISTORY_SIZE = 10;
    public static final int FEATURE_SIZE = 16;

    private static final Map<UUID, Deque<List<Double>>> HISTORY = new HashMap<>();

    private RecentSequenceHistory() {
    }

    public static synchronized void record(
            CombatSequenceExperience experience,
            CombatObservationEncoder.EncodedCombatObservation observation
    ) {
        double[] summary = new double[FEATURE_SIZE];
        for (CombatActionSequence.ActionStep action : experience.actions()) {
            int actionIndex = switch (action.actionType()) {
                case MOVE_TO_CELL -> 0;
                case ATTACK_TARGET -> 1;
                case WAIT -> 2;
                case END_SEQUENCE -> 3;
                case RAISE_SHIELD -> 4;
                case LOWER_SHIELD -> 5;
            };
            summary[actionIndex] += 1.0;
        }

        double actionCount = Math.max(1, experience.actions().size());
        for (int index = 0; index < 6; index++) {
            summary[index] /= actionCount;
        }
        summary[6] = Math.tanh(experience.reward() / 5.0);
        summary[7] = experience.terminal() ? 1.0 : 0.0;
        summary[8] = experience.actions().size() / (double) CombatActionSequence.MAX_STEPS;

        double[] values = observation.values();
        for (int index = 0; index < 7 && index < values.length; index++) {
            summary[9 + index] = values[index];
        }

        List<Double> immutableSummary = new ArrayList<>(FEATURE_SIZE);
        for (double value : summary) {
            immutableSummary.add(value);
        }

        Deque<List<Double>> maidHistory = HISTORY.computeIfAbsent(
                experience.maidUuid(),
                ignored -> new ArrayDeque<>()
        );
        maidHistory.addLast(List.copyOf(immutableSummary));
        while (maidHistory.size() > HISTORY_SIZE) {
            maidHistory.removeFirst();
        }
    }

    /** Returns oldest-to-newest history, ready for left-padding by the worker. */
    public static synchronized List<List<Double>> get(UUID maidUuid) {
        Deque<List<Double>> maidHistory = HISTORY.get(maidUuid);
        return maidHistory == null ? List.of() : List.copyOf(maidHistory);
    }

    public static synchronized void clear() {
        HISTORY.clear();
    }
}
