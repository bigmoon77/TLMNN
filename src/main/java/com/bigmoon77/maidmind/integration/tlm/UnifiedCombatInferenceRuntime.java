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

    private static final int INFERENCE_INTERVAL_TICKS = 20;

    private final Set<UUID> inFlightMaids = new HashSet<>();
    private UnifiedPolicyProcess policyProcess;
    private MinecraftServer server;
    private volatile boolean workerReady;
    private int tickCounter;

    private UnifiedCombatInferenceRuntime() {
    }

    public void start(MinecraftServer minecraftServer) {
        stop();
        server = minecraftServer;
        workerReady = false;
        tickCounter = 0;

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
            MaidMind.LOGGER.info(
                    "[UnifiedPolicy] Starting worker: python={} script={} checkpoint={}",
                    MaidMindConfig.UNIFIED_POLICY_PYTHON.get(),
                    workerPath,
                    checkpointPath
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
        if (++tickCounter < INFERENCE_INTERVAL_TICKS) {
            return;
        }
        tickCounter = 0;

        for (EntityMaid maid : MaidObservationManager.INSTANCE.getTrackedMaids()) {
            UUID maidUuid = maid.getUUID();
            if (!maid.isAlive() || maid.isRemoved()
                    || !(maid.getTask() instanceof IAttackTask)
                    || inFlightMaids.contains(maidUuid)) {
                continue;
            }

            try {
                CombatObservation observation = CombatObservation.capture(maid);
                CombatObservationEncoder.EncodedCombatObservation encoded =
                        CombatObservationEncoder.defaultEncoder().encode(observation);
                inFlightMaids.add(maidUuid);
                policyProcess.submit(encoded).whenComplete((sequence, exception) -> {
                    try {
                        minecraftServer.execute(() -> completeInference(maidUuid, observation.gameTime(), sequence, exception));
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
            UUID maidUuid,
            long observationGameTime,
            CombatActionSequence sequence,
            Throwable exception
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

        long tokenCounts = sequence.steps().size();
        MaidMind.LOGGER.info(
                "[UnifiedPolicy] Inference completed: maid={} gameTime={} tokens={} actions={}",
                maidUuid,
                observationGameTime,
                tokenCounts,
                sequence.steps()
        );
    }

    public void onMaidUnloaded(UUID maidUuid) {
        inFlightMaids.remove(maidUuid);
    }

    public void stop() {
        UnifiedPolicyProcess currentProcess = policyProcess;
        policyProcess = null;
        server = null;
        workerReady = false;
        tickCounter = 0;
        inFlightMaids.clear();
        if (currentProcess != null) {
            currentProcess.close();
        }
    }

    private static Throwable unwrap(Throwable exception) {
        if (exception instanceof CompletionException && exception.getCause() != null) {
            return exception.getCause();
        }
        return exception;
    }
}
