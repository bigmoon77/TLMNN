package com.bigmoon77.maidmind.integration.tlm;

import com.bigmoon77.maidmind.MaidMind;
import com.bigmoon77.maidmind.config.MaidMindConfig;
import net.minecraft.server.MinecraftServer;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.lang.management.ManagementFactory;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.InvalidPathException;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.time.Duration;
import java.util.UUID;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.ScheduledFuture;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Runs dataset conversion and reward-driven training outside the server thread.
 */
public final class LearningTrainingManager {
    public static final LearningTrainingManager INSTANCE = new LearningTrainingManager();

    private static final int CHECK_INTERVAL_TICKS = 20;
    private static final long RESOURCE_SAMPLE_INTERVAL_SECONDS = 5L;

    /** Samples process and host resource usage without blocking the training output reader. */
    private static final ScheduledExecutorService RESOURCE_MONITOR = Executors.newSingleThreadScheduledExecutor(
            runnable -> {
                Thread thread = new Thread(runnable, "MaidMind-TrainingResourceMonitor");
                thread.setDaemon(true);
                return thread;
            }
    );

    private final ExecutorService trainingExecutor = Executors.newSingleThreadExecutor(runnable -> {
        Thread thread = new Thread(runnable, "MaidMind-BackgroundTraining");
        thread.setDaemon(true);
        return thread;
    });
    private final AtomicBoolean training = new AtomicBoolean(false);

    private volatile MinecraftServer server;
    private Path experiencePath;
    private Path schemaPath;
    private Path datasetPath;
    private Path converterScript;
    private Path trainerScript;
    private Path policyTrainerScript;
    private Path episodicMemoryTrainerScript;
    private Path episodicMemoryEvaluatorScript;
    private Path episodicBackgroundStatePath;
    private Path episodicCandidateDirectory;
    private EpisodicBackgroundState episodicBackgroundState;
    private Path workerScriptPath;
    private Path activeCheckpointPath;
    private long lastTrainingSampleCount;
    private long lastAttemptedSampleCount;
    private int tickCounter;
    private volatile Process trainingProcess;
    private volatile String lastResult = "未実行";
    private volatile String lastEpisodicMemoryResult = "未実行";
    private volatile String phase = "待機中";
    private volatile boolean stopping;
    /** Monotonic start timestamp of the latest complete training pipeline. */
    private volatile long lastTrainingStartedNanos;
    /** Monotonic finish timestamp used to correlate training with long server tick intervals. */
    private volatile long lastTrainingFinishedNanos;

    private LearningTrainingManager() {
    }

    public void initialize(MinecraftServer minecraftServer) {
        server = minecraftServer;
        stopping = false;
        phase = "待機中";
        lastResult = "未実行";
        lastEpisodicMemoryResult = "未実行";
        experiencePath = null;
        schemaPath = null;
        datasetPath = null;
        converterScript = null;
        trainerScript = null;
        policyTrainerScript = null;
        episodicMemoryTrainerScript = null;
        episodicMemoryEvaluatorScript = null;
           episodicBackgroundStatePath = null;
        episodicCandidateDirectory = null;
        episodicBackgroundState = null;
        workerScriptPath = null;
        activeCheckpointPath = null;
        lastTrainingSampleCount = 0L;
        lastAttemptedSampleCount = 0L;
        tickCounter = 0;
        lastTrainingStartedNanos = 0L;
        lastTrainingFinishedNanos = 0L;
        if (!MaidMindConfig.ENABLE_UNIFIED_COMBAT_POLICY.get()) {
            lastResult = "統合方策は無効";
            MaidMind.LOGGER.info("[Learning] Unified combat policy is disabled; path validation and training setup are skipped");
            return;
        }

        String workerValue = MaidMindConfig.UNIFIED_POLICY_WORKER_SCRIPT.get().trim();
        String checkpointValue = MaidMindConfig.UNIFIED_POLICY_CHECKPOINT.get().trim();
        experiencePath = CombatSequenceExperienceStorage.getStoragePath();

        Path workerScript;
        Path checkpoint;
        try {
            workerScript = UnifiedPolicyPaths.resolveWorkerScript(workerValue);
            checkpoint = UnifiedPolicyPaths.resolveCheckpointPath(checkpointValue, experiencePath);
        } catch (InvalidPathException exception) {
            lastResult = "推論WorkerまたはCheckpointのパス形式が不正";
            MaidMind.LOGGER.error("[Learning] Invalid worker/checkpoint path in server config", exception);
            return;
        }

        if (workerScript == null || checkpoint == null) {
            lastResult = "推論WorkerまたはCheckpointの自動解決に失敗";
            MaidMind.LOGGER.error(
                    "[Learning] Could not resolve policy paths: workerConfigured='{}' workerDiscovered='{}' checkpointConfigured='{}' experiencePath={}",
                    workerValue,
                    UnifiedPolicyPaths.discoverWorkerScript(),
                    checkpointValue,
                    experiencePath
            );
            return;
        }

        if (!workerScript.isAbsolute() || !checkpoint.isAbsolute()) {
            lastResult = "推論WorkerとCheckpointには絶対パスが必要";
            MaidMind.LOGGER.error(
                    "[Learning] Worker and checkpoint paths must be absolute: worker={} checkpoint={}",
                    workerScript,
                    checkpoint
            );
            return;
        }

        workerScriptPath = workerScript.normalize();
        activeCheckpointPath = checkpoint.normalize();
        if (!Files.isRegularFile(workerScriptPath)) {
            lastResult = "推論Workerスクリプトが見つからない";
            MaidMind.LOGGER.error(
                    "[Learning] Inference worker script does not exist or is not a file: {}",
                    workerScriptPath
            );
            return;
        }
        if (Files.isDirectory(activeCheckpointPath)) {
            lastResult = "Checkpointの指定先がディレクトリ";
            MaidMind.LOGGER.error(
                    "[Learning] Checkpoint path points to a directory, not a file: {}",
                    activeCheckpointPath
            );
            return;
        }
        Path checkpointDirectory = activeCheckpointPath.getParent();
        if (checkpointDirectory == null) {
            lastResult = "Checkpointの保存先ディレクトリを解決できない";
            MaidMind.LOGGER.error(
                    "[Learning] Could not resolve checkpoint parent directory: {}",
                    activeCheckpointPath
            );
            return;
        }
        try {
            Files.createDirectories(checkpointDirectory);
        } catch (IOException exception) {
            lastResult = "Checkpointの保存先ディレクトリを作成できない";
            MaidMind.LOGGER.error(
                    "[Learning] Could not create checkpoint parent directory: {}",
                    checkpointDirectory,
                    exception
            );
            return;
        }
        if (!Files.isDirectory(checkpointDirectory) || !Files.isWritable(checkpointDirectory)) {
            lastResult = "Checkpointの保存先ディレクトリに書き込めない";
            MaidMind.LOGGER.error(
                    "[Learning] Checkpoint parent directory is not writable: {}",
                    checkpointDirectory
            );
            return;
        }

        Path trainingDirectory = workerScriptPath.getParent();
        Path toolsDirectory = trainingDirectory == null ? null : trainingDirectory.getParent();
        if (toolsDirectory == null) {
            lastResult = "Worker Scriptからtoolsディレクトリを解決できない";
            MaidMind.LOGGER.error(
                    "[Learning] Cannot resolve tools directory from worker script: {}",
                    workerScriptPath
            );
            return;
        }

        if (experiencePath == null) {
            lastResult = "経験データの保存先が初期化されていない";
            MaidMind.LOGGER.error("[Learning] Combat sequence storage has not been initialized");
            return;
        }

        String schemaVersionSuffix = "_v" + CombatFeatureSchema.defaultSchema().version();
        schemaPath = experiencePath.resolveSibling(
                "combat_feature_schema" + schemaVersionSuffix + ".json"
        );
        datasetPath = experiencePath.resolveSibling(
                "combat_sequence_dataset" + schemaVersionSuffix + ".npz"
        );
        converterScript = toolsDirectory.resolve("dataset").resolve("prepare_sequence_dataset.py");
        trainerScript = trainingDirectory.resolve("reinforcement_trainer.py");
        policyTrainerScript = trainingDirectory.resolve("unified_combat_policy.py");
        episodicMemoryTrainerScript = trainingDirectory.resolve("train_observation_query_encoder.py");
        episodicMemoryEvaluatorScript = trainingDirectory.resolve("evaluate_observation_query_encoder.py");
        episodicBackgroundStatePath = experiencePath.resolveSibling("episodic_background_state.properties");
        episodicCandidateDirectory = experiencePath.resolveSibling("episodic_memory_candidates");
        cleanupPendingEpisodicGenerations();
        episodicBackgroundState = new EpisodicBackgroundState(episodicBackgroundStatePath);
        try {
            episodicBackgroundState.load();
            if (!Files.exists(episodicBackgroundStatePath)) {
                episodicBackgroundState.initializeBaseline(countExperiences());
            }
        } catch (IOException exception) {
            MaidMind.LOGGER.error("[Learning][EpisodicMemory] Could not load or initialize persisted background state: {}",
                    episodicBackgroundStatePath, exception);
        }
        lastTrainingSampleCount = 0L;
        lastAttemptedSampleCount = 0L;
        tickCounter = 0;

        java.util.List<Path> requiredScripts = java.util.List.of(
                converterScript,
                trainerScript,
                policyTrainerScript
        );
        java.util.List<Path> missingScripts = requiredScripts.stream()
                .filter(path -> !Files.isRegularFile(path))
                .toList();
        if (!missingScripts.isEmpty()) {
            lastResult = "学習スクリプトが見つからない";
            MaidMind.LOGGER.error(
                    "[Learning] Required training scripts are missing. Check the configured worker path and repository layout: worker={} missing={}",
                    workerScriptPath,
                    missingScripts
            );
            return;
        }

        if (!MaidMindConfig.LEARNING_EPISODIC_BACKGROUND_ENABLED.get()
                && (!MaidMindConfig.UNIFIED_POLICY_EPISODIC_QUERY_CHECKPOINT.get().isBlank()
                || !MaidMindConfig.UNIFIED_POLICY_EPISODIC_MEMORY.get().isBlank())) {
            MaidMind.LOGGER.warn("[Learning][EpisodicMemory] Automatic background refresh is disabled; the configured memory-conditioned query checkpoint and bank remain active and unchanged");
        }
        MaidMind.LOGGER.info(
                "[Learning] Training manager initialized: experiences={} worker={} converter={} reinforcementTrainer={} policyTrainer={} checkpoint={} checkpointAutoResolved={}",
                experiencePath,
                workerScriptPath,
                converterScript,
                trainerScript,
                policyTrainerScript,
                activeCheckpointPath,
                checkpointValue.isEmpty()
        );
        if (!Files.isRegularFile(episodicMemoryTrainerScript)
                || !Files.isRegularFile(episodicMemoryEvaluatorScript)) {
            MaidMind.LOGGER.warn(
                    "[Learning][EpisodicMemory] Optional episodic-memory scripts are unavailable: trainer={} evaluator={}",
                    episodicMemoryTrainerScript,
                    episodicMemoryEvaluatorScript
            );
        } else {
            MaidMind.LOGGER.info(
                    "[Learning][EpisodicMemory] Background trainer configured: trainer={} evaluator={} managedDirectory={} state={}",
                    episodicMemoryTrainerScript,
                    episodicMemoryEvaluatorScript,
                    episodicCandidateDirectory,
                    episodicBackgroundStatePath
            );
        }
    }

    public void tick(MinecraftServer minecraftServer) {
        if (minecraftServer != server || server == null
                || !MaidMindConfig.ENABLE_UNIFIED_COMBAT_POLICY.get()
                || LearningModeController.getMode() != LearningMode.CONTINUOUS
                || training.get()) {
            return;
        }
        if (++tickCounter < CHECK_INTERVAL_TICKS) {
            return;
        }
        tickCounter = 0;

        long sampleCount = countExperiences();
        int threshold = MaidMindConfig.LEARNING_CONTINUOUS_SAMPLE_THRESHOLD.get();
        if (sampleCount - lastAttemptedSampleCount < threshold) {
            return;
        }
        lastAttemptedSampleCount = sampleCount;
        startTraining(sampleCount);
    }

    public boolean requestBatchTraining() {
        if (server == null || !MaidMindConfig.ENABLE_UNIFIED_COMBAT_POLICY.get()
                || LearningModeController.getMode() != LearningMode.BATCH) {
            return false;
        }
        if (training.get()) {
            return false;
        }
        long sampleCount = countExperiences();
        if (sampleCount < 2) {
            lastResult = "経験データが2件未満";
            return false;
        }
        lastAttemptedSampleCount = sampleCount;
        return startTraining(sampleCount, false);
    }

    public boolean requestBatchTrainingWithEpisodic() {
        if (server == null || !MaidMindConfig.ENABLE_UNIFIED_COMBAT_POLICY.get()
                || LearningModeController.getMode() != LearningMode.BATCH || training.get()) {
            return false;
        }
        long sampleCount = countExperiences();
        if (sampleCount < 2) {
            lastResult = "経験データが2件未満";
            return false;
        }
        lastAttemptedSampleCount = sampleCount;
        return startTraining(sampleCount, true);
    }

    private boolean startTraining(long sampleCount) {
        return startTraining(sampleCount, false);
    }

    private boolean startTraining(long sampleCount, boolean forceEpisodic) {
        if (!training.compareAndSet(false, true)) {
            return false;
        }
        if (!validatePaths()) {
            training.set(false);
            return false;
        }

        long boundaryStartedNanos = System.nanoTime();
        CombatSequenceExperienceStorage.TrainingBoundary boundary;
        try {
            boundary = CombatSequenceExperienceStorage.captureTrainingBoundary();
        } catch (IOException exception) {
            lastResult = "学習入力の確定に失敗: " + exception.getMessage();
            phase = "失敗";
            training.set(false);
            MaidMind.LOGGER.error("[Learning] Could not capture append-only input boundary", exception);
            return false;
        }
        long capturedSampleCount = boundary.sampleCount();
        if (capturedSampleCount < 2 || boundary.byteSize() <= 0L) {
            lastResult = "経験データが2件未満";
            phase = "待機中";
            training.set(false);
            return false;
        }
        lastAttemptedSampleCount = capturedSampleCount;
        lastResult = "学習中";
        phase = "学習入力境界取得";
        lastTrainingStartedNanos = System.nanoTime();
        lastTrainingFinishedNanos = 0L;
        MaidMind.LOGGER.info(
                "[Learning][Stage] stage=input_boundary_capture elapsedMs={}",
                elapsedMillis(boundaryStartedNanos)
        );
        MaidMind.LOGGER.info(
                "[Learning] Training input fixed: samples={} bytes={} source={}",
                capturedSampleCount,
                boundary.byteSize(),
                experiencePath
        );
        LearningChatNotifier.broadcast(
                server,
                "学習を開始しました。mode=" + LearningModeController.getMode().id()
                        + " experiences=" + capturedSampleCount
        );
        trainingExecutor.submit(() -> runTraining(capturedSampleCount, boundary.byteSize(), forceEpisodic));
        MaidMind.LOGGER.info(
                "[Learning] Reinforcement training started: mode={} samples={}",
                LearningModeController.getMode().id(),
                capturedSampleCount
        );
        return true;
    }

    private void runTraining(long sampleCount, long inputBytes, boolean forceEpisodic) {
        Path candidatePath = activeCheckpointPath.resolveSibling(
                activeCheckpointPath.getFileName() + "." + UUID.randomUUID() + ".candidate.pt"
        );
        long startedNanos = System.nanoTime();
        boolean trainingSucceeded = false;
        AtomicBoolean activationQueued = new AtomicBoolean(false);
        AtomicLong activationQueuedNanos = new AtomicLong();
        AtomicBoolean activationCompleted = new AtomicBoolean(false);
        AtomicBoolean trainingFinalized = new AtomicBoolean(false);
        boolean explicitEpisodicAttemptRecorded = false;
        try {
            if (forceEpisodic) {
                if (episodicBackgroundState == null) {
                    throw new IOException("Episodic background state is not initialized");
                }
                episodicBackgroundState.recordAttempt(sampleCount);
                explicitEpisodicAttemptRecorded = true;
            }
            phase = "データセット変換";
            runCommand(
                    "dataset_conversion",
                    MaidMindConfig.UNIFIED_POLICY_PYTHON.get(),
                    converterScript.toString(),
                    "--input", experiencePath.toString(),
                    "--input-bytes", Long.toString(inputBytes),
                    "--schema", schemaPath.toString(),
                    "--output", datasetPath.toString(),
                    "--profile", "normal",
                    "--strict"
            );
            MaidMind.LOGGER.info(
                    "[Learning] Dataset ready: size={} bytes",
                    fileSize(datasetPath)
            );

            runEpisodicMemoryTraining(sampleCount, forceEpisodic);
            if (server == null || stopping) {
                throw new IOException("Minecraft server stopped during episodic-memory training");
            }

            Files.deleteIfExists(candidatePath);
            boolean hasActiveCheckpoint = Files.isRegularFile(activeCheckpointPath)
                    && Files.size(activeCheckpointPath) > 0L;
            if (!hasActiveCheckpoint) {
                phase = "初期方策学習";
                MaidMind.LOGGER.info(
                        "[Learning] Initializing unified policy from recorded sequences: samples={} epochs={}",
                        sampleCount,
                        MaidMindConfig.LEARNING_INITIALIZATION_EPOCHS.get()
                );
                runCommand(
                        "initial_policy_training",
                        MaidMindConfig.UNIFIED_POLICY_PYTHON.get(),
                        policyTrainerScript.toString(),
                        "--dataset", datasetPath.toString(),
                        "--output", candidatePath.toString(),
                        "--epochs", Integer.toString(MaidMindConfig.LEARNING_INITIALIZATION_EPOCHS.get()),
                        "--batch-size", Integer.toString(MaidMindConfig.LEARNING_TRAINING_BATCH_SIZE.get()),
                        "--device", MaidMindConfig.UNIFIED_POLICY_DEVICE.get()
                );
            } else {
                phase = "REINFORCE学習";
                java.util.List<String> reinforcementArguments = new java.util.ArrayList<>(
                        java.util.List.of(
                                trainerScript.toString(),
                                "--dataset", datasetPath.toString(),
                                "--checkpoint", activeCheckpointPath.toString(),
                                "--output", candidatePath.toString(),
                                "--epochs", Integer.toString(MaidMindConfig.LEARNING_TRAINING_EPOCHS.get()),
                                "--batch-size", Integer.toString(MaidMindConfig.LEARNING_TRAINING_BATCH_SIZE.get()),
                                "--device", MaidMindConfig.UNIFIED_POLICY_DEVICE.get()
                        )
                );
                String episodicQueryPath =
                        MaidMindConfig.UNIFIED_POLICY_EPISODIC_QUERY_CHECKPOINT.get().trim();
                String episodicMemoryPath =
                        MaidMindConfig.UNIFIED_POLICY_EPISODIC_MEMORY.get().trim();
                if (episodicQueryPath.isEmpty() != episodicMemoryPath.isEmpty()) {
                    throw new IOException(
                            "Episodic query checkpoint and memory bank must be configured together"
                    );
                }
                if (!episodicQueryPath.isEmpty()) {
                    reinforcementArguments.add("--episodic-query-checkpoint");
                    reinforcementArguments.add(episodicQueryPath);
                    reinforcementArguments.add("--episodic-memory");
                    reinforcementArguments.add(episodicMemoryPath);
                }
                runCommand(
                        "reinforcement_training",
                        MaidMindConfig.UNIFIED_POLICY_PYTHON.get(),
                        reinforcementArguments.toArray(String[]::new)
                );
            }
            if (!Files.isRegularFile(candidatePath) || Files.size(candidatePath) == 0L) {
                throw new IOException("Training completed without producing a candidate checkpoint");
            }
            if (server == null || stopping) {
                throw new IOException("Minecraft server stopped before candidate promotion");
            }
            phase = "モデル切り替え待ち";
            activationQueued.set(true);
            activationQueuedNanos.set(System.nanoTime());
            boolean swapQueued = UnifiedCombatInferenceRuntime.INSTANCE.requestCheckpointSwap(
                    candidatePath,
                    () -> promoteCandidate(candidatePath),
                    activated -> {
                        long activationStartedNanos = activationQueuedNanos.get();
                        if (activationStartedNanos > 0L) {
                            MaidMind.LOGGER.info(
                                    "[Learning][Stage] stage=checkpoint_activation activated={} elapsedMs={}",
                                    activated,
                                    elapsedMillis(activationStartedNanos)
                            );
                        }
                        if (!activated) {
                            lastResult = "候補モデルの有効化に失敗";
                            phase = "失敗";
                            MaidMind.LOGGER.error(
                                    "[Learning] Candidate checkpoint activation failed: {}",
                                    candidatePath
                            );
                        }
                        activationCompleted.set(true);
                        if (trainingFinalized.get()) {
                            training.set(false);
                        }
                    }
            );
            if (!swapQueued) {
                activationQueued.set(false);
                throw new IOException("Inference runtime rejected the candidate checkpoint swap");
            }
            trainingSucceeded = true;
            lastTrainingSampleCount = sampleCount;
            lastResult = hasActiveCheckpoint
                    ? "候補モデルの切り替え待ち"
                    : "初期モデルの起動待ち";
            MaidMind.LOGGER.info(
                    "[Learning] Candidate ready: type={} samples={} size={} bytes elapsedMs={}",
                    hasActiveCheckpoint ? "reinforcement_update" : "initialization",
                    sampleCount, fileSize(candidatePath), elapsedMillis(startedNanos)
            );
        } catch (Exception exception) {
            if (!trainingSucceeded) {
                activationQueued.set(false);
            }
            if (forceEpisodic && explicitEpisodicAttemptRecorded
                    && episodicBackgroundState != null
                    && "実行中".equals(episodicBackgroundState.lastStatus())) {
                try {
                    episodicBackgroundState.recordFailure();
                } catch (IOException stateException) {
                    exception.addSuppressed(stateException);
                }
            }
            if (stopping || server == null) {
                lastResult = "サーバー終了により中断";
                phase = "中断";
                MaidMind.LOGGER.info(
                        "[Learning] Training cancelled during server shutdown: samples={}",
                        sampleCount
                );
            } else {
                lastResult = "失敗: " + exception.getMessage();
                phase = "失敗";
                MaidMind.LOGGER.error("[Learning] Reinforcement training failed", exception);
            }
        } finally {
            try {
                if (trainingSucceeded && datasetPath != null) {
                    Files.deleteIfExists(datasetPath);
                }
                if (!trainingSucceeded) {
                    Files.deleteIfExists(candidatePath);
                }
            } catch (IOException exception) {
                MaidMind.LOGGER.warn("[Learning] Could not remove temporary training files", exception);
            }
            lastTrainingFinishedNanos = System.nanoTime();
            trainingProcess = null;
            trainingFinalized.set(true);
            if (!activationQueued.get() || activationCompleted.get()) {
                training.set(false);
            }
            if (!stopping && server != null) {
                String completionMessage = trainingSucceeded
                        ? "学習が完了しました。候補モデルを生成し、切り替え待ちです。"
                        : "学習に失敗しました。詳細はサーバーログを確認してください。";
                LearningChatNotifier.broadcast(
                        server,
                        completionMessage + " elapsedMs=" + elapsedMillis(startedNanos)
                );
            }
            MaidMind.LOGGER.info(
                    "[Learning] Training worker finished: phase={} samples={} elapsedMs={} experienceBytes={}",
                    phase, sampleCount, elapsedMillis(startedNanos), fileSize(experiencePath)
            );
        }
    }

    private void runEpisodicMemoryTraining(long sampleCount, boolean forceRun) {
        boolean enabled = MaidMindConfig.LEARNING_EPISODIC_BACKGROUND_ENABLED.get();
        int intervalSamples = MaidMindConfig.LEARNING_EPISODIC_BACKGROUND_INTERVAL_SAMPLES.get();
        if (!forceRun && !enabled) {
            lastEpisodicMemoryResult = "自動背景学習は無効";
            MaidMind.LOGGER.info("[Learning][EpisodicMemory] Skipped: automatic background processing is disabled");
            return;
        }
        if (!forceRun && episodicBackgroundState != null
                && !episodicBackgroundState.isDue(sampleCount, intervalSamples)) {
            lastEpisodicMemoryResult = "次回実行まで経験データ待ち";
            MaidMind.LOGGER.info(
                    "[Learning][EpisodicMemory] Skipped by interval: samples={} lastAttempt={} interval={}",
                    sampleCount, episodicBackgroundState.lastAttemptSampleCount(), intervalSamples
            );
            return;
        }

        long startedNanos = System.nanoTime();
        String generationId = System.currentTimeMillis() + "_" + UUID.randomUUID();
        Path pendingDirectory = episodicCandidateDirectory.resolve(".pending-" + generationId);
        Path generationDirectory = episodicCandidateDirectory.resolve("generation-" + generationId);
        Path queryCheckpoint = pendingDirectory.resolve("query_encoder.pt");
        Path memoryBank = pendingDirectory.resolve("memory_bank.npz");
        Path evaluationCsv = pendingDirectory.resolve("reranking.csv");
        boolean promoted = false;
        try {
            if (episodicBackgroundState == null) {
                throw new IOException("Episodic background state is not initialized");
            }
            if (!forceRun) {
                episodicBackgroundState.recordAttempt(sampleCount);
            }
            if (!Files.isRegularFile(episodicMemoryTrainerScript)
                    || !Files.isRegularFile(episodicMemoryEvaluatorScript)) {
                throw new IOException("Episodic trainer or evaluator script is unavailable");
            }
            Files.createDirectories(pendingDirectory);

            phase = "経験検索モデル学習";
            runCommand(
                    "episodic_memory_training",
                    MaidMindConfig.UNIFIED_POLICY_PYTHON.get(),
                    episodicMemoryTrainerScript.toString(),
                    "--dataset", datasetPath.toString(),
                    "--output", queryCheckpoint.toString(),
                    "--memory-output", memoryBank.toString(),
                    "--epochs", Integer.toString(MaidMindConfig.LEARNING_EPISODIC_MEMORY_EPOCHS.get()),
                    "--state-similarity-weight", "1.0",
                    "--device", MaidMindConfig.UNIFIED_POLICY_DEVICE.get()
            );
            if (!Files.isRegularFile(queryCheckpoint) || Files.size(queryCheckpoint) == 0L
                    || !Files.isRegularFile(memoryBank) || Files.size(memoryBank) == 0L) {
                throw new IOException("Episodic-memory training did not produce both checkpoint and bank");
            }

            phase = "経験検索モデル評価";
            runCommand(
                    "episodic_memory_evaluation",
                    MaidMindConfig.UNIFIED_POLICY_PYTHON.get(),
                    episodicMemoryEvaluatorScript.toString(),
                    "--dataset", datasetPath.toString(),
                    "--query-checkpoint", queryCheckpoint.toString(),
                    "--memory", memoryBank.toString(),
                    "--top-k", "5",
                    "--reranking-csv", evaluationCsv.toString(),
                    "--reranking-candidate-sizes", "100", "250", "500", "1000",
                    "--reranking-reward-weights", "0.0", "0.5", "1.0", "1.5", "2.0",
                    "--device", MaidMindConfig.UNIFIED_POLICY_DEVICE.get()
            );
            if (!Files.isRegularFile(evaluationCsv) || Files.size(evaluationCsv) == 0L) {
                throw new IOException("Episodic-memory evaluation did not produce its reranking report");
            }

            Files.writeString(pendingDirectory.resolve("generation.properties"),
                    "managed_by=maidmind-episodic-background-v1" + System.lineSeparator()
                            + "generation_id=" + generationId + System.lineSeparator()
                            + "sample_count=" + sampleCount + System.lineSeparator()
                            + "created_at_epoch_ms=" + System.currentTimeMillis() + System.lineSeparator(),
                    StandardCharsets.UTF_8);
            try {
                Files.move(pendingDirectory, generationDirectory, StandardCopyOption.ATOMIC_MOVE);
            } catch (IOException atomicMoveException) {
                Files.move(pendingDirectory, generationDirectory);
            }
            promoted = true;
            episodicBackgroundState.recordSuccess(sampleCount);
            lastEpisodicMemoryResult = "評価完了: samples=" + sampleCount
                    + ", generation=" + generationDirectory.getFileName();
            pruneEpisodicGenerations();
            MaidMind.LOGGER.info(
                    "[Learning][EpisodicMemory] Candidate generation completed: samples={} generation={} checkpointBytes={} bankBytes={} reportBytes={} elapsedMs={}",
                    sampleCount, generationDirectory.getFileName(),
                    fileSize(generationDirectory.resolve("query_encoder.pt")),
                    fileSize(generationDirectory.resolve("memory_bank.npz")),
                    fileSize(generationDirectory.resolve("reranking.csv")),
                    elapsedMillis(startedNanos)
            );
        } catch (Exception exception) {
            lastEpisodicMemoryResult = "失敗: " + exception.getMessage();
            try {
                if (episodicBackgroundState != null) {
                    episodicBackgroundState.recordFailure();
                }
            } catch (IOException stateException) {
                exception.addSuppressed(stateException);
            }
            MaidMind.LOGGER.warn(
                    "[Learning][EpisodicMemory] Background training/evaluation failed; policy training will continue",
                    exception
            );
        } finally {
            if (!promoted) {
                deleteGeneratedDirectory(pendingDirectory);
            }
        }
    }

    private void cleanupPendingEpisodicGenerations() {
        if (episodicCandidateDirectory == null || !Files.isDirectory(episodicCandidateDirectory)) {
            return;
        }
        try (java.util.stream.Stream<Path> paths = Files.list(episodicCandidateDirectory)) {
            paths.filter(Files::isDirectory)
                    .filter(path -> path.getFileName().toString().startsWith(".pending-"))
                    .forEach(LearningTrainingManager::deleteGeneratedDirectory);
        } catch (IOException exception) {
            MaidMind.LOGGER.warn("[Learning][EpisodicMemory] Could not clean abandoned pending generations", exception);
        }
    }

    private void pruneEpisodicGenerations() {
        if (episodicCandidateDirectory == null || !Files.isDirectory(episodicCandidateDirectory)) {
            return;
        }
        try (java.util.stream.Stream<Path> paths = Files.list(episodicCandidateDirectory)) {
            java.util.List<Path> generations = paths
                    .filter(Files::isDirectory)
                    .filter(path -> path.getFileName().toString().startsWith("generation-"))
                    .filter(LearningTrainingManager::isManagedEpisodicGeneration)
                    .sorted(java.util.Comparator.comparing(path -> path.getFileName().toString()))
                    .toList();
            int excess = generations.size() - 5;
            if (excess <= 0) {
                return;
            }
            Path configuredQuery = configuredPath(MaidMindConfig.UNIFIED_POLICY_EPISODIC_QUERY_CHECKPOINT.get());
            Path configuredBank = configuredPath(MaidMindConfig.UNIFIED_POLICY_EPISODIC_MEMORY.get());
            for (Path generation : generations) {
                if (excess <= 0) {
                    break;
                }
                Path normalized = generation.toAbsolutePath().normalize();
                if ((configuredQuery != null && configuredQuery.startsWith(normalized))
                        || (configuredBank != null && configuredBank.startsWith(normalized))) {
                    MaidMind.LOGGER.info("[Learning][EpisodicMemory] Retaining configured active generation: {}", generation);
                    continue;
                }
                deleteGeneratedDirectory(generation);
                if (!Files.exists(generation)) {
                    excess--;
                }
            }
            if (excess > 0) {
                MaidMind.LOGGER.warn("[Learning][EpisodicMemory] Retained {} generations above the limit because they contain configured active artifacts", excess);
            }
        } catch (IOException exception) {
            MaidMind.LOGGER.warn("[Learning][EpisodicMemory] Could not enforce candidate generation retention", exception);
        }
    }

    private static Path configuredPath(String configuredValue) {
        if (configuredValue == null || configuredValue.isBlank()) {
            return null;
        }
        try {
            return Path.of(configuredValue).toAbsolutePath().normalize();
        } catch (InvalidPathException exception) {
            return null;
        }
    }

    private static boolean isManagedEpisodicGeneration(Path directory) {
        Path manifest = directory.resolve("generation.properties");
        if (!Files.isRegularFile(manifest)) {
            return false;
        }
        try {
            return Files.readString(manifest, StandardCharsets.UTF_8)
                    .contains("managed_by=maidmind-episodic-background-v1");
        } catch (IOException exception) {
            return false;
        }
    }

    private static void deleteGeneratedDirectory(Path directory) {
        if (directory == null || !Files.isDirectory(directory)) {
            return;
        }
        boolean completedGeneration = isManagedEpisodicGeneration(directory);
        boolean pendingGeneration = directory.getFileName().toString().startsWith(".pending-");
        if (!completedGeneration && !pendingGeneration) {
            return;
        }
        try (java.util.stream.Stream<Path> paths = Files.walk(directory)) {
            paths.sorted(java.util.Comparator.reverseOrder()).forEach(path -> {
                try {
                    Files.deleteIfExists(path);
                } catch (IOException exception) {
                    MaidMind.LOGGER.warn("[Learning][EpisodicMemory] Could not delete managed generation path: {}", path, exception);
                }
            });
        } catch (IOException exception) {
            MaidMind.LOGGER.warn("[Learning][EpisodicMemory] Could not enumerate managed generation: {}", directory, exception);
        }
    }

    private void promoteCandidate(Path candidatePath) {
        try {
            try {
                Files.move(
                        candidatePath,
                        activeCheckpointPath,
                        StandardCopyOption.REPLACE_EXISTING,
                        StandardCopyOption.ATOMIC_MOVE
                );
            } catch (IOException atomicMoveException) {
                Files.move(
                        candidatePath,
                        activeCheckpointPath,
                        StandardCopyOption.REPLACE_EXISTING
                );
            }
            lastResult = "学習済みモデルを有効化";
            phase = "完了";
            MaidMind.LOGGER.info(
                    "[Learning] Candidate checkpoint promoted: {}",
                    activeCheckpointPath
            );
        } catch (IOException exception) {
            lastResult = "モデル保存に失敗: " + exception.getMessage();
            MaidMind.LOGGER.error(
                    "[Learning] Candidate is active in memory, but could not replace the configured checkpoint",
                    exception
            );
        }
    }

    private void runCommand(String stage, String executable, String... arguments) throws IOException, InterruptedException {
        long startedNanos = System.nanoTime();
        java.util.List<String> command = new java.util.ArrayList<>();
        command.add(executable);
        command.addAll(java.util.List.of(arguments));
        Process process = new ProcessBuilder(command)
                .redirectErrorStream(true)
                .start();
        trainingProcess = process;
        MaidMind.LOGGER.info(
                "[Learning] Python stage started: stage={} pid={} command={}",
                stage, process.pid(), command
        );

        AtomicLong previousCpuNanos = new AtomicLong(readProcessCpuNanos(process));
        AtomicLong previousSampleNanos = new AtomicLong(System.nanoTime());
        ScheduledFuture<?> resourceMonitor = RESOURCE_MONITOR.scheduleAtFixedRate(
                () -> logResourceSample(
                        stage,
                        process,
                        startedNanos,
                        previousCpuNanos,
                        previousSampleNanos
                ),
                RESOURCE_SAMPLE_INTERVAL_SECONDS,
                RESOURCE_SAMPLE_INTERVAL_SECONDS,
                TimeUnit.SECONDS
        );
        try (BufferedReader reader = new BufferedReader(new InputStreamReader(
                process.getInputStream(), StandardCharsets.UTF_8
        ))) {
            String line;
            while ((line = reader.readLine()) != null) {
                MaidMind.LOGGER.info("[Learning][Python] {}", line);
            }
        } finally {
            resourceMonitor.cancel(false);
        }
        int exitCode = process.waitFor();
        if (exitCode != 0) {
            throw new IOException("Stage " + stage + " failed with exit code " + exitCode + ": " + command);
        }
        MaidMind.LOGGER.info(
                "[Learning] Python stage completed: stage={} elapsedMs={}",
                stage, elapsedMillis(startedNanos)
        );
    }

    private static void logResourceSample(
            String stage,
            Process process,
            long stageStartedNanos,
            AtomicLong previousCpuNanos,
            AtomicLong previousSampleNanos
    ) {
        long now = System.nanoTime();
        long cpuNanos = readProcessCpuNanos(process);
        long previousCpu = previousCpuNanos.getAndSet(cpuNanos);
        long previousSample = previousSampleNanos.getAndSet(now);
        long elapsedNanos = Math.max(1L, now - previousSample);
        long cpuDeltaNanos = Math.max(0L, cpuNanos - previousCpu);
        int processorCount = Math.max(1, Runtime.getRuntime().availableProcessors());
        double processCpuPercent = cpuNanos >= 0L && previousCpu >= 0L
                ? cpuDeltaNanos * 100.0 / elapsedNanos / processorCount
                : -1.0;

        double systemCpuPercent = -1.0;
        long totalSystemMemoryBytes = -1L;
        long freeSystemMemoryBytes = -1L;
        java.lang.management.OperatingSystemMXBean operatingSystem =
                ManagementFactory.getOperatingSystemMXBean();
        if (operatingSystem instanceof com.sun.management.OperatingSystemMXBean extended) {
            double cpuLoad = extended.getCpuLoad();
            if (Double.isFinite(cpuLoad) && cpuLoad >= 0.0) {
                systemCpuPercent = cpuLoad * 100.0;
            }
            totalSystemMemoryBytes = extended.getTotalMemorySize();
            freeSystemMemoryBytes = extended.getFreeMemorySize();
        }

        Runtime runtime = Runtime.getRuntime();
        long jvmHeapUsedBytes = runtime.totalMemory() - runtime.freeMemory();
        MaidMind.LOGGER.info(
                "[Learning][Resource] stage={} pid={} elapsedMs={} processCpuPercent={} "
                        + "systemCpuPercent={} systemMemoryUsedMb={} systemMemoryTotalMb={} "
                        + "jvmHeapUsedMb={} jvmHeapCommittedMb={}",
                stage,
                process.pid(),
                elapsedMillis(stageStartedNanos),
                processCpuPercent,
                systemCpuPercent,
                bytesToMegabytes(totalSystemMemoryBytes >= 0L && freeSystemMemoryBytes >= 0L
                        ? totalSystemMemoryBytes - freeSystemMemoryBytes : -1L),
                bytesToMegabytes(totalSystemMemoryBytes),
                bytesToMegabytes(jvmHeapUsedBytes),
                bytesToMegabytes(runtime.totalMemory())
        );
    }

    private static long readProcessCpuNanos(Process process) {
        long processCpuNanos = process.toHandle().info().totalCpuDuration()
                .map(Duration::toNanos)
                .orElse(-1L);
        long descendantCpuNanos = process.toHandle().descendants()
                .mapToLong(handle -> handle.info().totalCpuDuration()
                        .map(Duration::toNanos)
                        .orElse(0L))
                .sum();
        if (processCpuNanos < 0L && descendantCpuNanos == 0L) {
            return -1L;
        }
        return Math.max(0L, processCpuNanos) + descendantCpuNanos;
    }

    private static double bytesToMegabytes(long bytes) {
        return bytes < 0L ? -1.0 : bytes / (1024.0 * 1024.0);
    }

    public boolean isTrainingActive() {
        return training.get();
    }

    public String getCurrentPhase() {
        return phase;
    }

    /** Returns whether the latest training pipeline overlaps a monotonic time interval. */
    public boolean wasTrainingActiveBetween(long startNanos, long endNanos) {
        long startedNanos = lastTrainingStartedNanos;
        long finishedNanos = lastTrainingFinishedNanos;
        return startedNanos > 0L
                && startedNanos <= endNanos
                && (finishedNanos == 0L || finishedNanos >= startNanos);
    }

    private boolean validatePaths() {
        boolean checkpointExists = activeCheckpointPath != null
                && Files.isRegularFile(activeCheckpointPath)
                && fileSize(activeCheckpointPath) > 0L;
        boolean commonPathsAvailable = MaidMindConfig.ENABLE_UNIFIED_COMBAT_POLICY.get()
                && experiencePath != null && Files.isRegularFile(experiencePath)
                && schemaPath != null && Files.isRegularFile(schemaPath)
                && workerScriptPath != null && workerScriptPath.isAbsolute()
                && Files.isRegularFile(workerScriptPath)
                && converterScript != null && Files.isRegularFile(converterScript)
                && trainerScript != null && Files.isRegularFile(trainerScript)
                && policyTrainerScript != null && Files.isRegularFile(policyTrainerScript)
                && activeCheckpointPath != null && activeCheckpointPath.isAbsolute()
                && !Files.isDirectory(activeCheckpointPath)
                && activeCheckpointPath.getParent() != null
                && Files.isDirectory(activeCheckpointPath.getParent());
        if (!commonPathsAvailable) {
            MaidMind.LOGGER.error(
                    "[Learning] Training paths are unavailable: experiences={} schema={} worker={} converter={} reinforcementTrainer={} policyTrainer={} checkpoint={} checkpointParentExists={}",
                    experiencePath, schemaPath, workerScriptPath, converterScript, trainerScript,
                    policyTrainerScript, activeCheckpointPath,
                    activeCheckpointPath != null && activeCheckpointPath.getParent() != null
                            && Files.isDirectory(activeCheckpointPath.getParent())
            );
            lastResult = "学習ファイルが見つからない";
            return false;
        }
        if (!checkpointExists) {
            MaidMind.LOGGER.info(
                    "[Learning] No deployable policy checkpoint found; the next training run will initialize one from sequence demonstrations: {}",
                    activeCheckpointPath
            );
        }
        return true;
    }

    private long countExperiences() {
        return CombatSequenceExperienceStorage.getRecordCount();
    }

    public String getStatus() {
        return "training=" + training.get()
                + ", phase=" + phase
                + ", samples=" + countExperiences()
                + ", experienceBytes=" + fileSize(experiencePath)
                + ", lastResult=" + lastResult
                + ", episodicMemory=" + lastEpisodicMemoryResult
                + ", episodicBackgroundEnabled=" + MaidMindConfig.LEARNING_EPISODIC_BACKGROUND_ENABLED.get()
                + ", episodicBackgroundLastAttempt=" + (episodicBackgroundState == null ? -1L : episodicBackgroundState.lastAttemptSampleCount())
                + ", episodicBackgroundLastSuccess=" + (episodicBackgroundState == null ? -1L : episodicBackgroundState.lastSuccessSampleCount())
                + ", episodicBackgroundStatus=" + (episodicBackgroundState == null ? "未初期化" : episodicBackgroundState.lastStatus());
    }

    private static long fileSize(Path path) {
        if (path == null) {
            return 0L;
        }
        try {
            return Files.isRegularFile(path) ? Files.size(path) : 0L;
        } catch (IOException exception) {
            return -1L;
        }
    }

    private static long elapsedMillis(long startedNanos) {
        return (System.nanoTime() - startedNanos) / 1_000_000L;
    }

    public void stop() {
        stopping = true;
        server = null;
        Process process = trainingProcess;
        trainingProcess = null;
        if (process != null && process.isAlive()) {
            phase = "サーバー終了により中断";
            process.destroyForcibly();
            MaidMind.LOGGER.info("[Learning] Stopping active Python training process with the server");
        }
    }
}
