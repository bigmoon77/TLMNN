package com.bigmoon77.maidmind.integration.tlm;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.UUID;

/**
 * Bounded per-maid replay storage for immutable combat transitions.
 *
 * The server thread may append samples while a training worker drains batches.
 * Every public method is synchronized so the buffer can safely cross that
 * thread boundary without exposing its mutable queues.
 */
public final class CombatExperienceBuffer {
    public static final CombatExperienceBuffer INSTANCE = new CombatExperienceBuffer();

    public static final int DEFAULT_CAPACITY_PER_MAID = 2048;

    private final int capacityPerMaid;
    private final Map<UUID, ArrayDeque<CombatExperience>> experiences = new LinkedHashMap<>();

    public CombatExperienceBuffer() {
        this(DEFAULT_CAPACITY_PER_MAID);
    }

    public CombatExperienceBuffer(int capacityPerMaid) {
        if (capacityPerMaid < 1) {
            throw new IllegalArgumentException("capacityPerMaid must be positive");
        }
        this.capacityPerMaid = capacityPerMaid;
    }

    /**
     * Appends one transition, discarding the oldest sample when the maid's
     * queue reaches its configured capacity.
     */
    public synchronized void add(CombatExperience experience) {
        Objects.requireNonNull(experience, "experience");

        ArrayDeque<CombatExperience> queue = experiences.computeIfAbsent(
                experience.maidUuid(),
                ignored -> new ArrayDeque<>()
        );

        while (queue.size() >= capacityPerMaid) {
            queue.removeFirst();
        }

        queue.addLast(experience);
    }

    /**
     * Returns and removes up to maxCount oldest transitions for one maid.
     */
    public synchronized List<CombatExperience> drain(UUID maidUuid, int maxCount) {
        Objects.requireNonNull(maidUuid, "maidUuid");

        if (maxCount < 1) {
            throw new IllegalArgumentException("maxCount must be positive");
        }

        ArrayDeque<CombatExperience> queue = experiences.get(maidUuid);
        if (queue == null || queue.isEmpty()) {
            return List.of();
        }

        List<CombatExperience> result = new ArrayList<>(
                Math.min(maxCount, queue.size())
        );
        while (result.size() < maxCount && !queue.isEmpty()) {
            result.add(queue.removeFirst());
        }

        if (queue.isEmpty()) {
            experiences.remove(maidUuid);
        }

        return List.copyOf(result);
    }

    /**
     * Returns an immutable copy of all queued samples without consuming them.
     */
    public synchronized Map<UUID, List<CombatExperience>> snapshot() {
        Map<UUID, List<CombatExperience>> result = new LinkedHashMap<>();
        for (Map.Entry<UUID, ArrayDeque<CombatExperience>> entry : experiences.entrySet()) {
            result.put(entry.getKey(), List.copyOf(entry.getValue()));
        }
        return Collections.unmodifiableMap(result);
    }

    public synchronized int size(UUID maidUuid) {
        Objects.requireNonNull(maidUuid, "maidUuid");

        ArrayDeque<CombatExperience> queue = experiences.get(maidUuid);
        return queue == null ? 0 : queue.size();
    }

    public synchronized int size() {
        int total = 0;
        for (ArrayDeque<CombatExperience> queue : experiences.values()) {
            total += queue.size();
        }
        return total;
    }

    public synchronized void clear(UUID maidUuid) {
        Objects.requireNonNull(maidUuid, "maidUuid");
        experiences.remove(maidUuid);
    }

    public synchronized void clear() {
        experiences.clear();
    }
}
