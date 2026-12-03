package com.bigmoon77.maidmind.integration.tlm;

import com.bigmoon77.maidmind.MaidMind;
import net.minecraft.server.MinecraftServer;

/**
 * Measures wall-clock server tick intervals and the time spent inside each tick.
 */
public final class ServerTickPerformanceMonitor {
    public static final ServerTickPerformanceMonitor INSTANCE = new ServerTickPerformanceMonitor();

    private static final int REPORT_INTERVAL_TICKS = 100;
    private static final long SLOW_TICK_NANOS = 50_000_000L;
    private static final long LONG_TICK_NANOS = 1_000_000_000L;

    /** Server instance whose logical-server tick events are being measured. */
    private MinecraftServer server;
    /** START timestamp of the preceding server tick, used for wall-clock interval measurement. */
    private long previousTickStartNanos;
    /** Measured START-to-END duration of the preceding tick. */
    private long previousTickWorkNanos;
    /** START timestamp of the current tick, awaiting its END event. */
    private long currentTickStartNanos;
    /** Start timestamp of the current aggregation window. */
    private long windowStartedNanos;
    /** Number of completed tick-work samples in the current window. */
    private long tickCount;
    /** Number of start-to-start interval samples in the current window. */
    private long intervalSampleCount;
    /** Sum of start-to-start wall-clock intervals in the current window. */
    private long totalIntervalNanos;
    /** Sum of START-to-END tick-work durations in the current window. */
    private long totalWorkNanos;
    /** Longest start-to-start interval in the current window. */
    private long maxIntervalNanos;
    /** Longest START-to-END tick-work duration in the current window. */
    private long maxWorkNanos;
    /** Count of start-to-start intervals exceeding the 50 ms target. */
    private long slowIntervalCount;
    /** Count of measured tick-work durations exceeding the 50 ms target. */
    private long slowWorkCount;
    /** Count of tick-work samples overlapping a background training run. */
    private long trainingOverlapTickCount;

    private ServerTickPerformanceMonitor() {
    }

    public synchronized void initialize(MinecraftServer minecraftServer) {
        server = minecraftServer;
        previousTickStartNanos = 0L;
        previousTickWorkNanos = 0L;
        currentTickStartNanos = 0L;
        resetMetrics();
    }

    public synchronized void clear() {
        server = null;
        previousTickStartNanos = 0L;
        previousTickWorkNanos = 0L;
        currentTickStartNanos = 0L;
        resetMetrics();
    }

    public synchronized void onTickStart(MinecraftServer minecraftServer) {
        if (minecraftServer != server || server == null) {
            return;
        }

        long now = System.nanoTime();
        if (previousTickStartNanos > 0L) {
            long intervalNanos = now - previousTickStartNanos;
            totalIntervalNanos += intervalNanos;
            intervalSampleCount++;
            maxIntervalNanos = Math.max(maxIntervalNanos, intervalNanos);
            if (intervalNanos > SLOW_TICK_NANOS) {
                slowIntervalCount++;
            }

            boolean trainingOverlap = LearningTrainingManager.INSTANCE.wasTrainingActiveBetween(
                    previousTickStartNanos,
                    now
            );
            if (intervalNanos >= LONG_TICK_NANOS) {
                MaidMind.LOGGER.warn(
                        "[ServerPerformance][LongTickInterval] intervalMs={} previousTickWorkMs={} "
                                + "trainingOverlapped={} trainingActiveNow={} trainingPhase={}",
                        nanosToMillis(intervalNanos),
                        nanosToMillis(previousTickWorkNanos),
                        trainingOverlap,
                        LearningTrainingManager.INSTANCE.isTrainingActive(),
                        LearningTrainingManager.INSTANCE.getCurrentPhase()
                );
            }
        }

        currentTickStartNanos = now;
        previousTickStartNanos = now;
        if (windowStartedNanos == 0L) {
            windowStartedNanos = now;
        }
    }

    public synchronized void onTickEnd(MinecraftServer minecraftServer) {
        if (minecraftServer != server || server == null || currentTickStartNanos == 0L) {
            return;
        }

        long now = System.nanoTime();
        long workNanos = now - currentTickStartNanos;
        previousTickWorkNanos = workNanos;
        totalWorkNanos += workNanos;
        maxWorkNanos = Math.max(maxWorkNanos, workNanos);
        if (workNanos > SLOW_TICK_NANOS) {
            slowWorkCount++;
        }

        boolean trainingOverlap = LearningTrainingManager.INSTANCE.wasTrainingActiveBetween(
                currentTickStartNanos,
                now
        );
        if (trainingOverlap) {
            trainingOverlapTickCount++;
        }
        if (workNanos >= LONG_TICK_NANOS) {
            MaidMind.LOGGER.warn(
                    "[ServerPerformance][LongTickWork] tickWorkMs={} trainingOverlapped={} "
                            + "trainingActiveNow={} trainingPhase={}",
                    nanosToMillis(workNanos),
                    trainingOverlap,
                    LearningTrainingManager.INSTANCE.isTrainingActive(),
                    LearningTrainingManager.INSTANCE.getCurrentPhase()
            );
        }

        tickCount++;
        currentTickStartNanos = 0L;
        if (tickCount >= REPORT_INTERVAL_TICKS) {
            reportMetrics(now);
        }
    }

    private void reportMetrics(long nowNanos) {
        double averageIntervalMs = intervalSampleCount > 0L
                ? nanosToMillis(totalIntervalNanos) / intervalSampleCount
                : 0.0;
        double averageWorkMs = tickCount > 0L
                ? nanosToMillis(totalWorkNanos) / tickCount
                : 0.0;
        double windowSeconds = Math.max(0L, nowNanos - windowStartedNanos) / 1_000_000_000.0;
        double observedTickRate = windowSeconds > 0.0 ? tickCount / windowSeconds : 0.0;

        MaidMind.LOGGER.info(
                "[ServerPerformance] ticks={} windowSeconds={} observedTickRate={} "
                        + "avgTickIntervalMs={} maxTickIntervalMs={} avgTickWorkMs={} maxTickWorkMs={} "
                        + "slowIntervals={} slowWorkTicks={} trainingOverlapTicks={} "
                        + "trainingActiveNow={} trainingPhase={}",
                tickCount,
                windowSeconds,
                observedTickRate,
                averageIntervalMs,
                nanosToMillis(maxIntervalNanos),
                averageWorkMs,
                nanosToMillis(maxWorkNanos),
                slowIntervalCount,
                slowWorkCount,
                trainingOverlapTickCount,
                LearningTrainingManager.INSTANCE.isTrainingActive(),
                LearningTrainingManager.INSTANCE.getCurrentPhase()
        );
        resetMetrics();
    }

    private void resetMetrics() {
        windowStartedNanos = System.nanoTime();
        tickCount = 0L;
        intervalSampleCount = 0L;
        totalIntervalNanos = 0L;
        totalWorkNanos = 0L;
        maxIntervalNanos = 0L;
        maxWorkNanos = 0L;
        slowIntervalCount = 0L;
        slowWorkCount = 0L;
        trainingOverlapTickCount = 0L;
    }

    private static double nanosToMillis(long nanos) {
        return nanos / 1_000_000.0;
    }
}
