package com.bigmoon77.maidmind.integration.tlm;

import com.bigmoon77.maidmind.MaidMind;
import com.bigmoon77.maidmind.config.MaidMindConfig;
import com.github.tartaricacid.touhoulittlemaid.entity.passive.EntityMaid;
import net.minecraft.server.MinecraftServer;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.monster.Enemy;

import java.nio.file.Files;
import java.nio.file.InvalidPathException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CompletionException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.Consumer;

/**
 * Owns the unified policy process and schedules non-blocking inference only for
 * maids assigned to the dedicated reinforcement-combat task.
 *
 * Inference runs asynchronously; accepted sequences are executed by the
 * server-thread unified sequence executor.
 */
public final class UnifiedCombatInferenceRuntime {
    public static final UnifiedCombatInferenceRuntime INSTANCE = new UnifiedCombatInferenceRuntime();

    private static final int METRICS_INTERVAL_TICKS = 100;
    // No real ranged-preferred teacher examples exist in the current 39,568-record source.
    // Keep this command fail-closed until the model is retrained with observed ranged equipment.
    private static final boolean RANGED_PREFERRED_TEACHER_DATA_AVAILABLE = false;

    private final Set<UUID> inFlightMaids = new HashSet<>();
    private final Map<UUID, ActiveCommand> activeCommands = new ConcurrentHashMap<>();
    private final AtomicBoolean firstInferenceAnnounced = new AtomicBoolean(false);
    private volatile UnifiedPolicyProcess policyProcess;
    private volatile UnifiedPolicyProcess candidateProcess;
    private volatile Path pendingCheckpointPath;
    private volatile Runnable pendingCheckpointPromotion;
    private volatile Consumer<Boolean> pendingCheckpointCompletion;
    private volatile boolean checkpointSwapStarting;
    private volatile MinecraftServer server;
    private volatile boolean workerReady;
    private volatile UnifiedPolicyProcess.WorkerStatus workerStatus;
    private volatile Path resolvedWorkerScriptPath;
    private volatile Path episodicQueryCheckpointPath;
    private volatile Path episodicMemoryPath;

    // Runtime-only identity and absolute goal are kept outside the model schema.
    // The model receives a freshly resolved observation slot and maid-relative goal each capture.
    private record ActiveCommand(
            CommandFollowingCommand command,
            long issuedGameTime,
            UUID targetUuid,
            double goalX,
            double goalZ
    ) {
    }
    private int tickCounter;
    private int metricsTickCounter;
    private long metricsWindowStartedNanos;
    private long inferenceCount;
    private long captureObservationNanos;
    private long encodeNanos;
    private long serverDispatchNanos;
    private long sequenceApplyNanos;
    private long roundTripNanos;
    private double workerPreparationMillis;
    private double workerMemoryRetrievalMillis;
    private double workerPolicyGenerateMillis;
    private double workerPredictTotalMillis;
    private double workerRequestParseMillis;
    private double requestSerializationMillis;
    private double queueWaitMillis;
    private double processWriteMillis;
    private double responseWaitMillis;
    private double responseParseMillis;

    private UnifiedCombatInferenceRuntime() {
    }

    /**
     * Assign a command using stable runtime references. Entity targets require their UUID;
     * POSITION commands require an absolute world-space goal captured at issue time.
     */
    public void setCommand(
            EntityMaid maid,
            CommandFollowingCommand command,
            UUID targetUuid,
            double goalX,
            double goalZ
    ) {
        if (maid == null || command == null) {
            throw new IllegalArgumentException("maid and command are required");
        }
        boolean entityTarget = command.targetKind() == CommandFollowingCommand.TargetKind.HOSTILE
                || command.targetKind() == CommandFollowingCommand.TargetKind.ALLY;
        if (entityTarget && targetUuid == null) {
            throw new IllegalArgumentException("entity-target commands require targetUuid");
        }
        if (!entityTarget && targetUuid != null) {
            throw new IllegalArgumentException("targetUuid is only valid for entity-target commands");
        }
        if (command.targetKind() == CommandFollowingCommand.TargetKind.POSITION
                && (!Double.isFinite(goalX) || !Double.isFinite(goalZ))) {
            throw new IllegalArgumentException("position commands require finite absolute goal coordinates");
        }
        activeCommands.put(
                maid.getUUID(),
                new ActiveCommand(command, maid.level().getGameTime(), targetUuid, goalX, goalZ)
        );
    }

    public void clearCommand(UUID maidUuid) {
        if (maidUuid != null) {
            activeCommands.remove(maidUuid);
        }
    }

    public void start(MinecraftServer minecraftServer) {
        RecentSequenceHistory.clear();
        stop();
        server = minecraftServer;
        firstInferenceAnnounced.set(false);
        workerReady = false;
        workerStatus = null;
        checkpointSwapStarting = false;
        pendingCheckpointPath = null;
        pendingCheckpointPromotion = null;
        pendingCheckpointCompletion = null;
        tickCounter = 0;
        resetMetrics();

        if (!MaidMindConfig.ENABLE_UNIFIED_COMBAT_POLICY.get()) {
            MaidMind.LOGGER.info("[UnifiedPolicy] Runtime disabled by server config");
            return;
        }

        String workerValue = MaidMindConfig.UNIFIED_POLICY_WORKER_SCRIPT.get().trim();
        String checkpointValue = MaidMindConfig.UNIFIED_POLICY_CHECKPOINT.get().trim();
        String episodicQueryValue =
                MaidMindConfig.UNIFIED_POLICY_EPISODIC_QUERY_CHECKPOINT.get().trim();
        String episodicMemoryValue = MaidMindConfig.UNIFIED_POLICY_EPISODIC_MEMORY.get().trim();
        if (episodicQueryValue.isEmpty() != episodicMemoryValue.isEmpty()) {
            MaidMind.LOGGER.error(
                    "[UnifiedPolicy] Episodic query checkpoint and memory bank must both be configured"
            );
            return;
        }

        Path workerPath;
        Path checkpointPath;
        Path episodicQueryPath = null;
        Path episodicBankPath = null;
        try {
            workerPath = UnifiedPolicyPaths.resolveWorkerScript(workerValue);
            checkpointPath = UnifiedPolicyPaths.resolveCheckpointPath(
                    checkpointValue,
                    CombatSequenceExperienceStorage.getStoragePath()
            );
            if (!episodicQueryValue.isEmpty()) {
                episodicQueryPath = Path.of(episodicQueryValue);
                episodicBankPath = Path.of(episodicMemoryValue);
            }
        } catch (InvalidPathException exception) {
            MaidMind.LOGGER.error("[UnifiedPolicy] Invalid path in server config", exception);
            return;
        }

        if (workerPath == null || checkpointPath == null) {
            MaidMind.LOGGER.error(
                    "[UnifiedPolicy] Could not resolve worker/checkpoint paths: workerConfigured='{}' workerDiscovered='{}' checkpointConfigured='{}' experiencePath={}",
                    workerValue,
                    UnifiedPolicyPaths.discoverWorkerScript(),
                    checkpointValue,
                    CombatSequenceExperienceStorage.getStoragePath()
            );
            return;
        }

        if (!workerPath.isAbsolute() || !checkpointPath.isAbsolute()
                || (episodicQueryPath != null && !episodicQueryPath.isAbsolute())
                || (episodicBankPath != null && !episodicBankPath.isAbsolute())) {
            MaidMind.LOGGER.error(
                    "[UnifiedPolicy] Worker, checkpoint, and episodic-memory paths must be absolute: worker={} checkpoint={} episodicQuery={} episodicMemory={}",
                    workerPath,
                    checkpointPath,
                    episodicQueryPath,
                    episodicBankPath
            );
            return;
        }

        workerPath = workerPath.normalize();
        resolvedWorkerScriptPath = workerPath;
        checkpointPath = checkpointPath.normalize();
        episodicQueryCheckpointPath = episodicQueryPath == null ? null : episodicQueryPath.normalize();
        episodicMemoryPath = episodicBankPath == null ? null : episodicBankPath.normalize();

        if (!Files.isRegularFile(workerPath)) {
            MaidMind.LOGGER.error(
                    "[UnifiedPolicy] Inference worker script does not exist or is not a file: {}",
                    workerPath
            );
            return;
        }
        if (Files.isDirectory(checkpointPath)) {
            MaidMind.LOGGER.error(
                    "[UnifiedPolicy] Checkpoint path points to a directory, not a file: {}",
                    checkpointPath
            );
            return;
        }
        Path checkpointDirectory = checkpointPath.getParent();
        if (checkpointDirectory == null || !Files.isDirectory(checkpointDirectory)) {
            MaidMind.LOGGER.error(
                    "[UnifiedPolicy] Checkpoint parent directory does not exist: checkpoint={} parent={}",
                    checkpointPath,
                    checkpointDirectory
            );
            return;
        }
        if (episodicQueryCheckpointPath != null
                && (!Files.isRegularFile(episodicQueryCheckpointPath)
                || !Files.isRegularFile(episodicMemoryPath))) {
            MaidMind.LOGGER.error(
                    "[UnifiedPolicy] Episodic-memory files are missing: queryCheckpoint={} memoryBank={}",
                    episodicQueryCheckpointPath,
                    episodicMemoryPath
            );
            return;
        }
        if (!Files.isRegularFile(checkpointPath)) {
            MaidMind.LOGGER.warn(
                    "[UnifiedPolicy] No initial checkpoint exists yet: {}. The learning manager will create one after enough sequence experiences are collected.",
                    checkpointPath
            );
            return;
        }
        if (episodicQueryCheckpointPath != null
                && (!Files.isRegularFile(episodicQueryCheckpointPath)
                || !Files.isRegularFile(episodicMemoryPath))) {
            MaidMind.LOGGER.error(
                    "[UnifiedPolicy] Episodic-memory files are missing: queryCheckpoint={} memoryBank={}",
                    episodicQueryCheckpointPath,
                    episodicMemoryPath
            );
            return;
        }

        try {
            policyProcess = new UnifiedPolicyProcess(
                    MaidMindConfig.UNIFIED_POLICY_PYTHON.get(),
                    workerPath,
                    checkpointPath,
                    MaidMindConfig.UNIFIED_POLICY_DEVICE.get().trim().toLowerCase(),
                    episodicQueryCheckpointPath,
                    episodicMemoryPath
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
                workerStatus = status;
                workerReady = true;
                MaidMind.LOGGER.info(
                        "[UnifiedPolicy] Worker ready: schemaVersion={} fingerprint={} device={}",
                        status.schemaVersion(),
                        status.schemaFingerprint(),
                        status.device()
                );
                MaidMind.LOGGER.info(
                        "[UnifiedPolicy] Episodic memory: enabled={} conditioningEnabled={} entries={}",
                        status.episodicMemoryEnabled(),
                        status.episodicMemoryConditioningEnabled(),
                        status.episodicMemoryEntries()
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
        if (minecraftServer != server) {
            return;
        }
        tryStartCheckpointSwap();

        // Accepted gameplay sequences must keep progressing even if inference
        // is unavailable or new inference is temporarily disabled.
        for (EntityMaid activeMaid : MaidObservationManager.INSTANCE.getTrackedMaids()) {
            if (UnifiedCombatSequenceExecutor.INSTANCE.isExecuting(activeMaid.getUUID())) {
                ActiveCommand activeCommand = activeCommands.get(activeMaid.getUUID());
                if (activeCommand != null) {
                    // Ranged-preferred commands remain unsupported until genuine teacher examples exist.
                    // Recheck while executing so future strict ranged commands cannot silently fall back to melee.
                    if (activeCommand.command().engagement() == CommandFollowingCommand.Engagement.RANGED_PREFERRED
                            && !isCommandSupportedByCurrentTrainingAndEquipment(MaidSnapshot.capture(activeMaid), activeCommand.command())) {
                        activeCommands.remove(activeMaid.getUUID(), activeCommand);
                        UnifiedCombatSequenceExecutor.INSTANCE.cancelForCommandCapabilityMismatch(activeMaid);
                        MaidMind.LOGGER.warn(
                                "[UnifiedPolicy] Ranged-preferred command cancelled because the policy has no ranged teacher data or required equipment is unavailable: maid={}",
                                activeMaid.getUUID()
                        );
                        continue;
                    }
                    long elapsedTicks = Math.max(
                            0L, activeMaid.level().getGameTime() - activeCommand.issuedGameTime()
                    );
                    if (elapsedTicks >= activeCommand.command().durationTicks()) {
                        activeCommands.remove(activeMaid.getUUID(), activeCommand);
                        UnifiedCombatSequenceExecutor.INSTANCE.cancelForCommandExpiry(activeMaid);
                        continue;
                    }
                    if (!isCommandTargetPresent(activeMaid, activeCommand)) {
                        activeCommands.remove(activeMaid.getUUID(), activeCommand);
                        UnifiedCombatSequenceExecutor.INSTANCE.cancelForCommandTargetLoss(activeMaid);
                        continue;
                    }
                }
                UnifiedCombatSequenceExecutor.INSTANCE.tick(activeMaid);
            }
        }

        if (policyProcess == null || !workerReady || checkpointSwapStarting
                || !MaidMindConfig.ENABLE_UNIFIED_COMBAT_POLICY.get()) {
            return;
        }
        reportMetricsIfDue();
        int intervalTicks = MaidMindConfig.UNIFIED_POLICY_INFERENCE_INTERVAL_TICKS.get();
        if (++tickCounter < intervalTicks) {
            return;
        }
        tickCounter = 0;

        List<EntityMaid> trackedMaids = new ArrayList<>(
                MaidObservationManager.INSTANCE.getTrackedMaids()
        );
        List<? extends net.minecraft.server.level.ServerPlayer> onlinePlayers =
                minecraftServer.getPlayerList().getPlayers();
        if (!onlinePlayers.isEmpty()) {
            trackedMaids.sort(Comparator.comparingDouble(
                    maid -> nearestPlayerDistanceSquared(maid, onlinePlayers)
            ));
        }

        record PendingRequest(
                EntityMaid maid,
                CombatObservation observation,
                CombatObservationEncoder.EncodedCombatObservation encoded,
                UUID maidUuid,
                long captureElapsedNanos,
                long encodeElapsedNanos,
                boolean stochastic,
                double noiseScale,
                List<List<Double>> recentHistory,
                CommandFollowingCommand command
        ) {
        }

        List<PendingRequest> pendingRequests = new ArrayList<>();
        for (EntityMaid maid : trackedMaids) {
            UUID maidUuid = maid.getUUID();
            if (UnifiedCombatSequenceExecutor.INSTANCE.isExecuting(maidUuid)) {
                continue;
            }
            if (!UnifiedCombatSequenceExecutor.isMaidEligibleForPolicy(maid)
                    || inFlightMaids.contains(maidUuid)) {
                continue;
            }

            try {
                long captureStartedNanos = System.nanoTime();
                CombatObservation observation = CombatObservation.capture(maid);
                ActiveCommand activeCommand = activeCommands.get(maidUuid);
                if (activeCommand != null
                        && !isCommandSupportedByCurrentTrainingAndEquipment(observation.maid(), activeCommand.command())) {
                    activeCommands.remove(maidUuid, activeCommand);
                    UnifiedCombatSequenceExecutor.INSTANCE.cancelForCommandCapabilityMismatch(maid);
                    MaidMind.LOGGER.warn(
                            "[UnifiedPolicy] Ranged-preferred command rejected because the policy has no ranged teacher data or required equipment is unavailable: maid={}",
                            maidUuid
                    );
                    continue;
                }
                long captureElapsedNanos = System.nanoTime() - captureStartedNanos;
                long encodeStartedNanos = System.nanoTime();
                CombatObservationEncoder.EncodedCombatObservation encoded =
                        CombatObservationEncoder.defaultEncoder().encode(observation);
                long encodeElapsedNanos = System.nanoTime() - encodeStartedNanos;
                UnifiedPolicyAttackTask policyTask =
                        (UnifiedPolicyAttackTask) maid.getTask();
                double noiseScale = policyTask.getExplorationNoiseScale();
                LearningMode learningMode = LearningModeController.getMode();
                boolean stochastic = (policyTask.isStochasticExploration()
                        && learningMode != LearningMode.INFERENCE_ONLY)
                        || (noiseScale == 0.0 && learningMode == LearningMode.CONTINUOUS);
                CommandFollowingCommand command = CommandFollowingCommand.none();
                if (activeCommand != null) {
                    long elapsedTicks = Math.max(0L, observation.gameTime() - activeCommand.issuedGameTime());
                    if (elapsedTicks >= activeCommand.command().durationTicks()) {
                        activeCommands.remove(maidUuid, activeCommand);
                    } else {
                        int resolvedTargetSlot = resolveCommandTargetSlot(
                                maid, observation, activeCommand
                        );
                        boolean needsEntityTarget = activeCommand.targetUuid() != null;
                        if (needsEntityTarget && resolvedTargetSlot < 0) {
                            activeCommands.remove(maidUuid, activeCommand);
                            MaidMind.LOGGER.warn(
                                    "[UnifiedPolicy] Command invalidated because target disappeared or changed kind: maid={} target={}",
                                    maidUuid, activeCommand.targetUuid()
                            );
                        } else {
                            double goalDx = 0.0;
                            double goalDz = 0.0;
                            if (activeCommand.command().targetKind()
                                    == CommandFollowingCommand.TargetKind.POSITION) {
                                goalDx = clampGoalOffset(activeCommand.goalX() - maid.getX());
                                goalDz = clampGoalOffset(activeCommand.goalZ() - maid.getZ());
                            }
                            int remainingTicks = (int) Math.max(
                                    1L, activeCommand.command().durationTicks() - elapsedTicks
                            );
                            CommandFollowingCommand original = activeCommand.command();
                            command = new CommandFollowingCommand(
                                    original.commandSchemaVersion(), original.role(), original.objective(),
                                    original.targetKind(), resolvedTargetSlot, goalDx, goalDz,
                                    original.approach(), original.engagement(), original.allowMelee(),
                                    original.retreatHealthRatio(), original.priority(), remainingTicks
                            );
                        }
                    }
                }
                inFlightMaids.add(maidUuid);
                pendingRequests.add(new PendingRequest(
                        maid,
                        observation,
                        encoded,
                        maidUuid,
                        captureElapsedNanos,
                        encodeElapsedNanos,
                        stochastic,
                        noiseScale,
                        RecentSequenceHistory.get(maidUuid),
                        command
                ));
            } catch (RuntimeException exception) {
                MaidMind.LOGGER.warn(
                        "[UnifiedPolicy] Failed to capture observation: maid={}",
                        maidUuid,
                        exception
                );
            }
        }

        // Submit only after capture is complete so the worker's short microbatch window
        // sees the full distance-sorted set instead of timing out during the next capture.
        for (PendingRequest pendingRequest : pendingRequests) {
            long submittedNanos = System.nanoTime();
            try {
                policyProcess.submit(
                        pendingRequest.encoded(),
                        pendingRequest.stochastic(),
                        pendingRequest.noiseScale(),
                        pendingRequest.recentHistory(),
                        pendingRequest.command()
                ).whenComplete((inferenceResult, exception) -> {
                    try {
                        long callbackReceivedNanos = System.nanoTime();
                        long roundTripElapsedNanos = callbackReceivedNanos - submittedNanos;
                        minecraftServer.execute(() -> completeInference(
                                pendingRequest.maid(),
                                pendingRequest.observation(),
                                pendingRequest.maidUuid(),
                                pendingRequest.observation().gameTime(),
                                inferenceResult,
                                exception,
                                pendingRequest.captureElapsedNanos(),
                                pendingRequest.encodeElapsedNanos(),
                                roundTripElapsedNanos,
                                System.nanoTime() - callbackReceivedNanos
                        ));
                    } catch (RuntimeException rejected) {
                        // Server shutdown owns cleanup; never mutate server-thread state here.
                    }
                });
            } catch (RuntimeException exception) {
                inFlightMaids.remove(pendingRequest.maidUuid());
                MaidMind.LOGGER.warn(
                        "[UnifiedPolicy] Failed to submit observation: maid={}",
                        pendingRequest.maidUuid(),
                        exception
                );
            }
        }
    }

    private static double nearestPlayerDistanceSquared(
            EntityMaid maid,
            List<? extends net.minecraft.server.level.ServerPlayer> onlinePlayers
    ) {
        double nearestDistanceSquared = Double.POSITIVE_INFINITY;
        for (net.minecraft.server.level.ServerPlayer player : onlinePlayers) {
            nearestDistanceSquared = Math.min(
                    nearestDistanceSquared,
                    maid.distanceToSqr(player)
            );
        }
        return nearestDistanceSquared;
    }

    private void completeInference(
            EntityMaid maid,
            CombatObservation observation,
            UUID maidUuid,
            long observationGameTime,
            UnifiedPolicyProcess.InferenceResult inferenceResult,
            Throwable exception,
            long captureObservationElapsedNanos,
            long encodeElapsedNanos,
            long roundTripElapsedNanos,
            long serverDispatchElapsedNanos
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

        // Announce only after a real inference response exists and a player can receive the chat message.
        MinecraftServer activeServer = server;
        if (activeServer.getPlayerList().getPlayerCount() > 0
                && firstInferenceAnnounced.compareAndSet(false, true)) {
            String device = workerStatus == null ? "unknown" : workerStatus.device();
            LearningChatNotifier.broadcast(
                    activeServer,
                    "初回推論が正常に実行されました。device=" + device
            );
            MaidMind.LOGGER.info(
                    "[UnifiedPolicy] First successful inference announced: maid={} gameTime={} device={}",
                    maidUuid,
                    observationGameTime,
                    device
            );
        }

        CombatActionSequence sequence = inferenceResult.sequence();
        long sequenceApplyStartedNanos = System.nanoTime();
        boolean sequenceStarted = UnifiedCombatSequenceExecutor.isMaidEligibleForPolicy(maid)
                && UnifiedCombatSequenceExecutor.INSTANCE.start(maid, observation, sequence);
        long sequenceApplyElapsedNanos = System.nanoTime() - sequenceApplyStartedNanos;
        if (UnifiedCombatSequenceExecutor.isMaidEligibleForPolicy(maid) && !sequenceStarted) {
            MaidMind.LOGGER.warn(
                    "[UnifiedPolicy] Generated sequence rejected by live executor: maid={} gameTime={}",
                    maidUuid, observationGameTime
            );
        }
        inferenceCount++;
        captureObservationNanos += captureObservationElapsedNanos;
        encodeNanos += encodeElapsedNanos;
        serverDispatchNanos += serverDispatchElapsedNanos;
        sequenceApplyNanos += sequenceApplyElapsedNanos;
        roundTripNanos += roundTripElapsedNanos;
        workerPreparationMillis += inferenceResult.preparationTimeMs();
        workerMemoryRetrievalMillis += inferenceResult.memoryRetrievalTimeMs();
        workerPolicyGenerateMillis += inferenceResult.policyGenerateTimeMs();
        workerPredictTotalMillis += inferenceResult.predictTotalTimeMs();
        workerRequestParseMillis += inferenceResult.requestParseTimeMs();
        requestSerializationMillis += inferenceResult.requestSerializationTimeMs();
        queueWaitMillis += inferenceResult.queueWaitTimeMs();
        processWriteMillis += inferenceResult.processWriteTimeMs();
        responseWaitMillis += inferenceResult.responseWaitTimeMs();
        responseParseMillis += inferenceResult.responseParseTimeMs();
        MaidMind.LOGGER.debug(
                "[UnifiedPolicy][InferenceBreakdown] maid={} gameTime={} tokens={} captureObservationMs={} encodeMs={} requestSerializeMs={} queueWaitMs={} processWriteMs={} workerRequestParseMs={} workerPrepareMs={} workerMemoryMs={} workerGenerateMs={} workerTotalMs={} responseWaitMs={} responseParseMs={} serverDispatchMs={} sequenceApplyMs={} endToEndMs={}",
                maidUuid,
                observationGameTime,
                sequence.steps().size(),
                nanosToMillis(captureObservationElapsedNanos),
                nanosToMillis(encodeElapsedNanos),
                inferenceResult.requestSerializationTimeMs(),
                inferenceResult.queueWaitTimeMs(),
                inferenceResult.processWriteTimeMs(),
                inferenceResult.requestParseTimeMs(),
                inferenceResult.preparationTimeMs(),
                inferenceResult.memoryRetrievalTimeMs(),
                inferenceResult.policyGenerateTimeMs(),
                inferenceResult.predictTotalTimeMs(),
                inferenceResult.responseWaitTimeMs(),
                inferenceResult.responseParseTimeMs(),
                nanosToMillis(serverDispatchElapsedNanos),
                nanosToMillis(sequenceApplyElapsedNanos),
                nanosToMillis(roundTripElapsedNanos + serverDispatchElapsedNanos)
        );
        if (!inferenceResult.memories().isEmpty()) {
            MaidMind.LOGGER.debug(
                    "[UnifiedPolicy][EpisodicMemory] Retrieved experiences: maid={} memories={}",
                    maidUuid,
                    inferenceResult.memories()
            );
        }
    }

    public synchronized boolean requestCheckpointSwap(
            Path checkpointPath,
            Runnable promotion,
            Consumer<Boolean> completion
    ) {
        if (checkpointPath == null || !Files.isRegularFile(checkpointPath)
                || server == null || (policyProcess != null && !workerReady)
                || pendingCheckpointPath != null || checkpointSwapStarting) {
            return false;
        }
        pendingCheckpointPath = checkpointPath.toAbsolutePath().normalize();
        pendingCheckpointPromotion = promotion;
        pendingCheckpointCompletion = completion;
        MaidMind.LOGGER.info(
                "[UnifiedPolicy] Candidate checkpoint queued for safe activation: {}",
                pendingCheckpointPath
        );
        return true;
    }

    private void tryStartCheckpointSwap() {
        Path candidatePath = pendingCheckpointPath;
        if (candidatePath == null || checkpointSwapStarting || !inFlightMaids.isEmpty()
                || UnifiedCombatSequenceExecutor.INSTANCE.getActiveExecutionCount() != 0) {
            return;
        }

        pendingCheckpointPath = null;
        Runnable promotion = pendingCheckpointPromotion;
        pendingCheckpointPromotion = null;
        Consumer<Boolean> completion = pendingCheckpointCompletion;
        pendingCheckpointCompletion = null;
        checkpointSwapStarting = true;
        workerReady = false;

        UnifiedPolicyProcess candidate;
        try {
            if (resolvedWorkerScriptPath == null || !Files.isRegularFile(resolvedWorkerScriptPath)) {
                throw new IllegalStateException(
                        "Resolved inference worker script is unavailable: " + resolvedWorkerScriptPath
                );
            }
            candidate = new UnifiedPolicyProcess(
                    MaidMindConfig.UNIFIED_POLICY_PYTHON.get(),
                    resolvedWorkerScriptPath,
                    candidatePath,
                    MaidMindConfig.UNIFIED_POLICY_DEVICE.get().trim().toLowerCase(),
                    episodicQueryCheckpointPath,
                    episodicMemoryPath
            );
            candidateProcess = candidate;
        } catch (RuntimeException exception) {
            checkpointSwapStarting = false;
            workerReady = policyProcess != null;
            MaidMind.LOGGER.error("[UnifiedPolicy] Could not configure candidate worker", exception);
            finishCheckpointSwap(candidatePath, completion, false);
            return;
        }

        candidate.start().whenComplete((status, exception) -> {
            synchronized (UnifiedCombatInferenceRuntime.this) {
            if (server == null || candidateProcess != candidate) {
                candidate.close();
                finishCheckpointSwap(candidatePath, completion, false);
                return;
            }
            if (exception != null) {
                candidate.close();
                candidateProcess = null;
                checkpointSwapStarting = false;
                workerReady = policyProcess != null;
                MaidMind.LOGGER.error(
                        "[UnifiedPolicy] Candidate checkpoint rejected; keeping current model",
                        unwrap(exception)
                );
                finishCheckpointSwap(candidatePath, completion, false);
                return;
            }

            UnifiedPolicyProcess.WorkerStatus currentStatus = workerStatus;
            if (currentStatus != null
                    && (status.schemaVersion() != currentStatus.schemaVersion()
                    || !status.schemaFingerprint().equals(currentStatus.schemaFingerprint()))) {
                candidate.close();
                candidateProcess = null;
                checkpointSwapStarting = false;
                workerReady = policyProcess != null;
                MaidMind.LOGGER.error(
                        "[UnifiedPolicy] Candidate schema mismatch; keeping current model"
                );
                finishCheckpointSwap(candidatePath, completion, false);
                return;
            }

            try {
                if (promotion != null) {
                    promotion.run();
                }
            } catch (RuntimeException promotionException) {
                MaidMind.LOGGER.error(
                        "[UnifiedPolicy] Candidate activation persistence failed",
                        promotionException
                );
            }

            UnifiedPolicyProcess previousProcess = policyProcess;
            policyProcess = candidate;
            candidateProcess = null;
            workerStatus = status;
            checkpointSwapStarting = false;
            workerReady = true;
            if (previousProcess != null) {
                previousProcess.close();
            }
            MaidMind.LOGGER.info(
                    "[UnifiedPolicy] Candidate model activated: schemaVersion={} fingerprint={} device={}",
                    status.schemaVersion(),
                    status.schemaFingerprint(),
                    status.device()
            );
            finishCheckpointSwap(candidatePath, completion, true);
            }
        });
    }

    private void finishCheckpointSwap(
            Path candidatePath,
            Consumer<Boolean> completion,
            boolean activated
    ) {
        try {
            Files.deleteIfExists(candidatePath);
        } catch (Exception exception) {
            MaidMind.LOGGER.warn(
                    "[UnifiedPolicy] Could not remove candidate checkpoint: {}",
                    candidatePath,
                    exception
            );
        }
        if (completion != null) {
            try {
                completion.accept(activated);
            } catch (RuntimeException exception) {
                MaidMind.LOGGER.error(
                        "[UnifiedPolicy] Candidate checkpoint completion callback failed",
                        exception
                );
            }
        }
    }

    /**
     * Ranged-preferred remains disabled until the training split contains genuine
     * ranged teacher examples. Once enabled, strict ranged commands also require
     * both a ranged weapon and ammunition; missing evidence fails closed.
     */
    private boolean isCommandSupportedByCurrentTrainingAndEquipment(
            MaidSnapshot maidSnapshot,
            CommandFollowingCommand command
    ) {
        if (command.engagement() != CommandFollowingCommand.Engagement.RANGED_PREFERRED) {
            return true;
        }
        if (!RANGED_PREFERRED_TEACHER_DATA_AVAILABLE) {
            return false;
        }
        return command.allowMelee()
                || (maidSnapshot.holdingRangedWeapon() && maidSnapshot.rangedAmmoCount() > 0);
    }

    private int resolveCommandTargetSlot(
            EntityMaid maid,
            CombatObservation observation,
            ActiveCommand activeCommand
    ) {
        if (activeCommand.targetUuid() == null) {
            return -1;
        }
        for (int index = 0; index < observation.nearbyEntities().size(); index++) {
            CombatObservation.EntityObservation entity = observation.nearbyEntities().get(index);
            if (!activeCommand.targetUuid().equals(entity.uuid())) {
                continue;
            }
            if (activeCommand.command().targetKind() == CommandFollowingCommand.TargetKind.HOSTILE
                    && entity.hostile() && !entity.allied()) {
                return index;
            }
            if (activeCommand.command().targetKind() == CommandFollowingCommand.TargetKind.ALLY
                    && entity.allied()) {
                return index;
            }
            return -1;
        }
        return -1;
    }

    private boolean isCommandTargetPresent(EntityMaid maid, ActiveCommand activeCommand) {
        if (activeCommand.targetUuid() == null) {
            return true;
        }
        List<LivingEntity> candidates = maid.level().getEntitiesOfClass(
                LivingEntity.class,
                maid.getBoundingBox().inflate(CombatObservation.DEFAULT_ENTITY_RADIUS),
                entity -> activeCommand.targetUuid().equals(entity.getUUID())
                        && entity.isAlive() && !entity.isRemoved()
        );
        if (candidates.isEmpty()) {
            return false;
        }
        LivingEntity target = candidates.get(0);
        if (activeCommand.command().targetKind() == CommandFollowingCommand.TargetKind.HOSTILE) {
            return target instanceof Enemy && !maid.isAlliedTo(target);
        }
        return target instanceof EntityMaid || maid.isAlliedTo(target) || target == maid.getOwner();
    }

    private double clampGoalOffset(double value) {
        return Math.max(-CommandFollowingCommand.MAX_GOAL_OFFSET,
                Math.min(CommandFollowingCommand.MAX_GOAL_OFFSET, value));
    }

    public void onMaidUnloaded(UUID maidUuid) {
        inFlightMaids.remove(maidUuid);
        activeCommands.remove(maidUuid);
        UnifiedCombatSequenceExecutor.INSTANCE.onMaidUnloaded(maidUuid);
    }

    public synchronized void stop() {
        RecentSequenceHistory.clear();
        UnifiedPolicyProcess currentProcess = policyProcess;
        UnifiedPolicyProcess pendingProcess = candidateProcess;
        policyProcess = null;
        candidateProcess = null;
        Path queuedCheckpoint = pendingCheckpointPath;
        Consumer<Boolean> queuedCompletion = pendingCheckpointCompletion;
        pendingCheckpointPath = null;
        pendingCheckpointPromotion = null;
        pendingCheckpointCompletion = null;
        checkpointSwapStarting = false;
        server = null;
        workerReady = false;
        workerStatus = null;
        resolvedWorkerScriptPath = null;
        episodicQueryCheckpointPath = null;
        episodicMemoryPath = null;
        tickCounter = 0;
        resetMetrics();
        inFlightMaids.clear();
        activeCommands.clear();
        UnifiedCombatSequenceExecutor.INSTANCE.clear();
        if (currentProcess != null) {
            currentProcess.close();
        }
        if (pendingProcess != null) {
            pendingProcess.close();
        }
        if (queuedCheckpoint != null) {
            finishCheckpointSwap(queuedCheckpoint, queuedCompletion, false);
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

        long windowElapsedNanos = System.nanoTime() - metricsWindowStartedNanos;
        double windowSeconds = windowElapsedNanos / 1_000_000_000.0;
        double observedInferenceHz = windowSeconds > 0.0
                ? inferenceCount / windowSeconds : 0.0;
        MaidMind.LOGGER.info(
                "[UnifiedPolicy][Performance] samples={} windowSeconds={} observedHz={} avgCaptureMs={} avgEncodeMs={} avgRequestSerializeMs={} avgQueueWaitMs={} avgProcessWriteMs={} avgWorkerRequestParseMs={} avgWorkerPrepareMs={} avgWorkerMemoryMs={} avgWorkerGenerateMs={} avgWorkerTotalMs={} avgResponseWaitMs={} avgResponseParseMs={} avgServerDispatchMs={} avgSequenceApplyMs={} avgEndToEndMs={}",
                inferenceCount,
                windowSeconds,
                observedInferenceHz,
                nanosToMillis(captureObservationNanos) / inferenceCount,
                nanosToMillis(encodeNanos) / inferenceCount,
                requestSerializationMillis / inferenceCount,
                queueWaitMillis / inferenceCount,
                processWriteMillis / inferenceCount,
                workerRequestParseMillis / inferenceCount,
                workerPreparationMillis / inferenceCount,
                workerMemoryRetrievalMillis / inferenceCount,
                workerPolicyGenerateMillis / inferenceCount,
                workerPredictTotalMillis / inferenceCount,
                responseWaitMillis / inferenceCount,
                responseParseMillis / inferenceCount,
                nanosToMillis(serverDispatchNanos) / inferenceCount,
                nanosToMillis(sequenceApplyNanos) / inferenceCount,
                nanosToMillis(roundTripNanos + serverDispatchNanos) / inferenceCount
        );
        resetMetrics();
    }

    private void resetMetrics() {
        metricsTickCounter = 0;
        metricsWindowStartedNanos = System.nanoTime();
        inferenceCount = 0;
        captureObservationNanos = 0L;
        encodeNanos = 0L;
        serverDispatchNanos = 0L;
        sequenceApplyNanos = 0L;
        roundTripNanos = 0L;
        workerPreparationMillis = 0.0;
        workerMemoryRetrievalMillis = 0.0;
        workerPolicyGenerateMillis = 0.0;
        workerPredictTotalMillis = 0.0;
        workerRequestParseMillis = 0.0;
        requestSerializationMillis = 0.0;
        queueWaitMillis = 0.0;
        processWriteMillis = 0.0;
        responseWaitMillis = 0.0;
        responseParseMillis = 0.0;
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
