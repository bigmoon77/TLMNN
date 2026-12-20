package com.bigmoon77.maidmind.commander;

import com.bigmoon77.maidmind.MaidMind;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Bounded, observation-only movement-arena statistics. One aggregate per
 * terrain keeps arrival rate, arrival time, stuck events, falls, damage and
 * path exposure (always 0 while no ranged dummy is present). The snapshot is
 * overwritten at {@code commander_move_stats.json} on every episode end and
 * on arena stop. Failures are logged and never propagate into gameplay.
 */
public final class MovementArenaStats {
    public static final MovementArenaStats INSTANCE = new MovementArenaStats();
    private static final Path STATS_FILE = Path.of("commander_move_stats.json");

    public static final class TerrainTotals {
        long episodesCompleted;
        long episodesTimedOut;
        long legsIssued;
        long legsArrived;
        long arrivalTicksSum;
        long stuckEvents;
        long falls;
        long damageEvents;
        double damageTaken;
        long pathExposureSamples;
        double pathExposureSum;
        int lastEpisode;
        int lastLegsIssued;
        int lastLegsArrived;
        long lastStuckEvents;
        long lastDurationTicks;

        synchronized void addEpisode(int episode, int legsIssued, int legsArrived,
                                     long arrivalTicksSum, long stuckEvents, long falls,
                                     long damageEvents, double damageTaken,
                                     double pathExposureSum, long pathExposureSamples,
                                     long durationTicks, boolean completed) {
            this.episodesCompleted++;
            if (!completed) this.episodesTimedOut++;
            this.legsIssued += legsIssued;
            this.legsArrived += legsArrived;
            this.arrivalTicksSum += arrivalTicksSum;
            this.stuckEvents += stuckEvents;
            this.falls += falls;
            this.damageEvents += damageEvents;
            this.damageTaken += damageTaken;
            this.pathExposureSamples += pathExposureSamples;
            this.pathExposureSum += pathExposureSum;
            this.lastEpisode = episode;
            this.lastLegsIssued = legsIssued;
            this.lastLegsArrived = legsArrived;
            this.lastStuckEvents = stuckEvents;
            this.lastDurationTicks = durationTicks;
        }

        synchronized String toJson(long now) {
            double arrivalRate = legsIssued == 0 ? 0.0 : (double) legsArrived / legsIssued;
            double meanTicks = legsArrived == 0 ? 0.0 : (double) arrivalTicksSum / legsArrived;
            double meanExposure = pathExposureSamples == 0
                    ? 0.0 : pathExposureSum / pathExposureSamples;
            return "{\"episodesCompleted\":" + episodesCompleted
                    + ",\"episodesTimedOut\":" + episodesTimedOut
                    + ",\"legsIssued\":" + legsIssued
                    + ",\"legsArrived\":" + legsArrived
                    + ",\"arrivalRate\":" + arrivalRate
                    + ",\"arrivalTicksSum\":" + arrivalTicksSum
                    + ",\"meanArrivalTicks\":" + meanTicks
                    + ",\"meanArrivalSeconds\":" + (meanTicks / 20.0)
                    + ",\"stuckEvents\":" + stuckEvents
                    + ",\"falls\":" + falls
                    + ",\"damageEvents\":" + damageEvents
                    + ",\"damageTaken\":" + damageTaken
                    + ",\"pathExposureSamples\":" + pathExposureSamples
                    + ",\"meanPathExposure\":" + meanExposure
                    + ",\"rangedDummyPresent\":false"
                    + ",\"lastEpisode\":" + lastEpisode
                    + ",\"lastLegsIssued\":" + lastLegsIssued
                    + ",\"lastLegsArrived\":" + lastLegsArrived
                    + ",\"lastStuckEvents\":" + lastStuckEvents
                    + ",\"lastDurationTicks\":" + lastDurationTicks
                    + ",\"generatedAtTick\":" + now
                    + "}";
        }
    }

    private final Map<String, TerrainTotals> byTerrain = new LinkedHashMap<>();
    private long lastTick;

    private MovementArenaStats() {}

    private synchronized TerrainTotals totals(String terrain) {
        String key = terrain == null || terrain.isEmpty() ? "unknown" : terrain;
        return byTerrain.computeIfAbsent(key, ignored -> new TerrainTotals());
    }

    public void onEpisodeEnd(String arenaId, String terrain, int episode,
                             int legsIssued, int legsArrived, long arrivalTicksSum,
                             long stuckEvents, long falls, long damageEvents,
                             double damageTaken, double pathExposureSum,
                             long pathExposureSamples, long durationTicks,
                             boolean completed, long tick) {
        try {
            lastTick = tick;
            totals(terrain).addEpisode(episode, legsIssued, legsArrived, arrivalTicksSum,
                    stuckEvents, falls, damageEvents, damageTaken, pathExposureSum,
                    pathExposureSamples, durationTicks, completed);
            writeSnapshot();
            MaidMind.LOGGER.info(
                    "[MoveArena {}] episode {} terrain={} completed={} legs={}/{} stuck={} falls={} damage={} durationTicks={}",
                    arenaId, episode, terrain, completed, legsArrived, legsIssued,
                    stuckEvents, falls, damageEvents, durationTicks);
        } catch (RuntimeException e) {
            reportFailure("onEpisodeEnd", e);
        }
    }

    public void onArenasStopped(long tick) {
        try {
            lastTick = tick;
            writeSnapshot();
        } catch (RuntimeException e) {
            reportFailure("onArenasStopped", e);
        }
    }

    public void clear(long tick) {
        try {
            lastTick = tick;
            writeSnapshot();
            synchronized (this) {
                byTerrain.clear();
            }
        } catch (RuntimeException e) {
            reportFailure("clear", e);
        }
    }

    public synchronized void writeSnapshot() {
        try {
            StringBuilder json = new StringBuilder();
            json.append("{\"schemaVersion\":1")
                    .append(",\"generatedAtTick\":").append(lastTick)
                    .append(",\"scope\":\"movement-arenas-registeredMaidsOnly\"")
                    .append(",\"terrains\":{");
            boolean first = true;
            for (Map.Entry<String, TerrainTotals> entry : byTerrain.entrySet()) {
                if (!first) json.append(',');
                first = false;
                json.append('"').append(safeJson(entry.getKey())).append("\":")
                        .append(entry.getValue().toJson(lastTick));
            }
            json.append("}}");
            Path path = STATS_FILE;
            Files.writeString(path, json.toString(), StandardCharsets.UTF_8,
                    StandardOpenOption.CREATE, StandardOpenOption.TRUNCATE_EXISTING,
                    StandardOpenOption.WRITE);
        } catch (IOException | RuntimeException e) {
            reportFailure("writeSnapshot", e);
        }
    }

    private static String safeJson(String value) {
        if (value == null) return "unknown";
        return value.replace("\\", "\\\\").replace("\"", "\\\"");
    }

    /** Stats are observation-only and must never crash gameplay. */
    private static void reportFailure(String operation, Throwable throwable) {
        MaidMind.LOGGER.warn("[MoveArenaStats] {} failed, ignoring stats update: {}",
                operation, throwable.toString());
    }
}
