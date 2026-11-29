package com.bigmoon77.maidmind.integration.tlm;

import com.bigmoon77.maidmind.MaidMind;
import com.bigmoon77.maidmind.config.MaidMindConfig;
import com.github.tartaricacid.touhoulittlemaid.api.task.IAttackTask;
import com.github.tartaricacid.touhoulittlemaid.entity.passive.EntityMaid;
import net.minecraft.server.MinecraftServer;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashSet;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.CompletionException;

/**
 * Owns the unified policy process and schedules non-blocking per-maid inference.
 *
 * Generated sequences are diagnostic-only at this stage. They are deliberately
 * not handed to TLM navigation or the legacy single-action controller.
 */
public final class UnifiedCombatInferenceRuntime {
    public static final UnifiedCombatInferenceRuntime INSTANCE = new UnifiedCombatInferenceRuntime();

    private static final int METRICS_INTERVAL_TICKS = 100;

    private final Set<UUID> inFlightMaids = new HashSet<>();
    private UnifiedPolicyProcess policyProcess;
    private MinecraftServer server;
    private volatile boolean workerReady;
    private int tickCounter;
    private int metricsTickCounter;
    private long inferenceCount;
    private long captureEncodeNanos;
    private long roundTripNanos;
    private double workerInferenceMillis;

    private UnifiedCombatInferenceRuntime() {
    }

    public void start(MinecraftServer minecraftServer) {
        stop();
        server = minecraftServer;
        workerReady = false;
        tickCounter = 0;
        resetMetrics();

        if (!MaidMindConfig.ENABLE_UNIFIED_COMBAT_POLICY.get()) {
            MaidMind.LOGGER.info("[UnifiedPolicy] Runtime disabled by server config");
            return;
        }

        String workerValue = MaidMindConfig.UNIFIED_POLICY_WORKER_SCRIPT.get().trim();
        String checkpointValue = MaidMindConfig.UNIFIED_POLICY_CHECKPOINT.get().trim();
        if (workerValue.isEmpty() || checkpointValue.isEmpty()) {
            MaidMind.LOGGER.error(
                    "[UnifiedPolicy] Worker script and checkpoint paths must be configured"
            );
            return;
        }

        Path workerPath = Path.of(workerValue).toAbsolutePath().normalize();
        Path checkpointPath = Path.of(checkpointValue).toAbsolutePath().normalize();
        if (!Files.isRegularFile(workerPath) || !Files.isRegularFile(checkpointPath)) {
            MaidMind.LOGGER.error(
                    "[UnifiedPolicy] Worker or checkpoint file does not exist: worker={} checkpoint={}",
                    workerPath,
                    checkpointPath
            );
            return;
        }

        try {
            policyProcess = new UnifiedPolicyProcess(
                    MaidMindConfig.UNIFIED_POLICY_PYTHON.get(),
                    workerPath,
                    checkpointPath,
                    MaidMindConfig.UNIFIED_POLICY_DEVICE.get().trim().toLowerCase()
            );
            policyProcess.start().whenComplete((status, exception) -> {
                if (exception != null) {
                    workerReady = false;
                    MaidMind.LOGGER.error(
                            "[UnifiedPolicy] Worker startup failed",
                            unwrap(exception)
                    );
                    return;
                }
                workerReady = true;
                MaidMind.LOGGER.info(
                        "[UnifiedPolicy] Worker ready: schemaVersion={} fingerprint={} device={}",
                        status.schemaVersion(),
                        status.schemaFingerprint(),
                        status.device()
                );
            });
            int intervalTicks = MaidMindConfig.UNIFIED_POLICY_INFERENCE_INTERVAL_TICKS.get();
            MaidMind.LOGGER.info(
                    "[UnifiedPolicy] Starting worker: python={} script={} checkpoint={} intervalTicks={} targetHz={}",
                    MaidMindConfig.UNIFIED_POLICY_PYTHON.get(),
                    workerPath,
                    checkpointPath,
                    intervalTicks,
                    20.0 / intervalTicks
            );
        } catch (RuntimeException exception) {
            policyProcess = null;
            MaidMind.LOGGER.error("[UnifiedPolicy] Could not configure inference worker", exception);
        }
    }

    public void tick(MinecraftServer minecraftServer) {
        if (policyProcess == null || !workerReady || minecraftServer != server
                || !MaidMindConfig.ENABLE_UNIFIED_COMBAT_POLICY.get()) {
            return;
        }
        for (EntityMaid activeMaid : MaidObservationManager.INSTANCE.getTrackedMaids()) {
            if (UnifiedCombatSequenceExecutor.INSTANCE.isExecuting(activeMaid.getUUID())) {
                UnifiedCombatSequenceExecutor.INSTANCE.tick(activeMaid);
            }
        }
        reportMetricsIfDue();
        int intervalTicks = MaidMindConfig.UNIFIED_POLICY_INFERENCE_INTERVAL_TICKS.get();
        if (++tickCounter < intervalTicks) {
            return;
        }
        tickCounter = 0;

        for (EntityMaid maid : MaidObservationManager.INSTANCE.getTrackedMaids()) {
            UUID maidUuid = maid.getUUID();
            if (UnifiedCombatSequenceExecutor.INSTANCE.isExecuting(maidUuid)) {
                continue;
            }
            if (!maid.isAlive() || maid.isRemoved()
                    || !(maid.getTask() instanceof IAttackTask)
                    || inFlightMaids.contains(maidUuid)) {
                continue;
            }

            try {
                long captureStartedNanos = System.nanoTime();
                CombatObservation observation = CombatObservation.capture(maid);
                CombatObservationEncoder.EncodedCombatObservation encoded =
                        CombatObservationEncoder.defaultEncoder().encode(observation);
                long captureEncodeElapsedNanos = System.nanoTime() - captureStartedNanos;
                long submittedNanos = System.nanoTime();
                inFlightMaids.add(maidUuid);
                policyProcess.submit(encoded).whenComplete((inferenceResult, exception) -> {
                    try {
                        minecraftServer.execute(() -> completeInference(
                                maid,
                                observation,
                                maidUuid,
                                observation.gameTime(),
                                inferenceResult,
                                exception,
                                captureEncodeElapsedNanos,
                                System.nanoTime() - submittedNanos
                        ));
                    } catch (RuntimeException rejected) {
                        // Server shutdown owns cleanup; never mutate server-thread state here.
                    }
                });
            } catch (RuntimeException exception) {
                inFlightMaids.remove(maidUuid);
                MaidMind.LOGGER.warn(
                        "[UnifiedPolicy] Failed to submit observation: maid={}",
                        maidUuid,
                        exception
                );
            }
        }
    }

    private void completeInference(
            EntityMaid maid,
            CombatObservation observation,
            UUID maidUuid,
            long observationGameTime,
            UnifiedPolicyProcess.InferenceResult inferenceResult,
            Throwable exception,
            long captureEncodeElapsedNanos,
            long roundTripElapsedNanos
    ) {
        inFlightMaids.remove(maidUuid);
        if (server == null) {
            return;
        }
        if (exception != null) {
            MaidMind.LOGGER.warn(
                    "[UnifiedPolicy] Inference failed: maid={} gameTime={}",
                    maidUuid,
                    observationGameTime,
                    unwrap(exception)
            );
            return;
        }

        CombatActionSequence sequence = inferenceResult.sequence();
        if (!maid.isRemoved() && maid.isAlive()
                && !UnifiedCombatSequenceExecutor.INSTANCE.start(maid, observation, sequence)) {
            MaidMind.LOGGER.warn(
                    "[UnifiedPolicy] Generated sequence rejected by live executor: maid={} gameTime={}",
                    maidUuid, observationGameTime
            );
        }
        inferenceCount++;
        captureEncodeNanos += captureEncodeElapsedNanos;
        roundTripNanos += roundTripElapsedNanos;
        workerInferenceMillis += inferenceResult.inferenceTimeMs();
        MaidMind.LOGGER.debug(
                "[UnifiedPolicy] Inference completed: maid={} gameTime={} tokens={} captureEncodeMs={} workerInferenceMs={} roundTripMs={}",
                maidUuid,
                observationGameTime,
                sequence.steps().size(),
                nanosToMillis(captureEncodeElapsedNanos),
                inferenceResult.inferenceTimeMs(),
                nanosToMillis(roundTripElapsedNanos)
        );
    }

    public void onMaidUnloaded(UUID maidUuid) {
        inFlightMaids.remove(maidUuid);
        UnifiedCombatSequenceExecutor.INSTANCE.onMaidUnloaded(maidUuid);
    }

    public void stop() {
        UnifiedPolicyProcess currentProcess = policyProcess;
        policyProcess = null;
        server = null;
        workerReady = false;
        tickCounter = 0;
        resetMetrics();
        inFlightMaids.clear();
        UnifiedCombatSequenceExecutor.INSTANCE.clear();
        if (currentProcess != null) {
            currentProcess.close();
        }
    }


    private void reportMetricsIfDue() {
        if (++metricsTickCounter < METRICS_INTERVAL_TICKS) {
            return;
        }
        metricsTickCounter = 0;
        if (inferenceCount == 0) {
            return;
        }

        MaidMind.LOGGER.info(
                "[UnifiedPolicy][Performance] samples={} avgCaptureEncodeMs={} avgWorkerInferenceMs={} avgRoundTripMs={}",
                inferenceCount,
                nanosToMillis(captureEncodeNanos) / inferenceCount,
                workerInferenceMillis / inferenceCount,
                nanosToMillis(roundTripNanos) / inferenceCount
        );
        resetMetrics();
    }

    private void resetMetrics() {
        metricsTickCounter = 0;
        inferenceCount = 0;
        captureEncodeNanos = 0L;
        roundTripNanos = 0L;
        workerInferenceMillis = 0.0;
    }

    private static double nanosToMillis(long nanos) {
        return nanos / 1_000_000.0;
    }

    private static Throwable unwrap(Throwable exception) {
        if (exception instanceof CompletionException && exception.getCause() != null) {
            return exception.getCause();
        }
        return exception;
    }
}
