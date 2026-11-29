package com.bigmoon77.maidmind.integration.tlm;

import com.bigmoon77.maidmind.MaidMind;
import com.bigmoon77.maidmind.config.MaidMindConfig;
import net.minecraft.server.MinecraftServer;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Runs dataset conversion and reward-driven training outside the server thread.
 */
public final class LearningTrainingManager {
    public static final LearningTrainingManager INSTANCE = new LearningTrainingManager();

    private static final int CHECK_INTERVAL_TICKS = 20;

    private final ExecutorService trainingExecutor = Executors.newSingleThreadExecutor(runnable -> {
        Thread thread = new Thread(runnable, "MaidMind-ReinforcementTraining");
        thread.setDaemon(true);
        return thread;
    });
    private final AtomicBoolean training = new AtomicBoolean(false);

    private volatile MinecraftServer server;
    private Path experiencePath;
    private Path trainingSnapshotPath;
    private Path schemaPath;
    private Path datasetPath;
    private Path converterScript;
    private Path trainerScript;
    private Path activeCheckpointPath;
    private long lastTrainingSampleCount;
    private long lastAttemptedSampleCount;
    private int tickCounter;
    private volatile Process trainingProcess;
    private volatile String lastResult = "未実行";
    private volatile String phase = "待機中";
    private volatile boolean stopping;

    private LearningTrainingManager() {
    }

    public void initialize(MinecraftServer minecraftServer) {
        server = minecraftServer;
        stopping = false;
        phase = "待機中";
        Path workerScript = Path.of(
                MaidMindConfig.UNIFIED_POLICY_WORKER_SCRIPT.get().trim()
        ).toAbsolutePath().normalize();
        Path checkpoint = Path.of(
                MaidMindConfig.UNIFIED_POLICY_CHECKPOINT.get().trim()
        ).toAbsolutePath().normalize();

        Path trainingDirectory = workerScript.getParent();
        Path toolsDirectory = trainingDirectory == null ? null : trainingDirectory.getParent();
        if (toolsDirectory == null) {
            MaidMind.LOGGER.error("[Learning] Cannot resolve tools directory from worker script: {}", workerScript);
            return;
        }

        experiencePath = CombatSequenceExperienceStorage.getStoragePath();
        trainingSnapshotPath = experiencePath.resolveSibling("combat_action_sequences.training.jsonl");
        schemaPath = experiencePath.resolveSibling("combat_feature_schema.json");
        datasetPath = experiencePath.resolveSibling("combat_sequence_dataset.npz");
        converterScript = toolsDirectory.resolve("dataset").resolve("prepare_sequence_dataset.py");
        trainerScript = trainingDirectory.resolve("reinforcement_trainer.py");
        activeCheckpointPath = checkpoint;
        lastTrainingSampleCount = 0L;
        lastAttemptedSampleCount = 0L;
        tickCounter = 0;

        MaidMind.LOGGER.info(
                "[Learning] Training manager initialized: experiences={} converter={} trainer={} checkpoint={}",
                experiencePath, converterScript, trainerScript, activeCheckpointPath
        );
    }

    public void tick(MinecraftServer minecraftServer) {
        if (minecraftServer != server || server == null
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
        if (server == null || LearningModeController.getMode() != LearningMode.BATCH) {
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
        return startTraining(sampleCount);
    }

    private boolean startTraining(long sampleCount) {
        if (!training.compareAndSet(false, true)) {
            return false;
        }
        if (!validatePaths()) {
            training.set(false);
            return false;
        }

        lastResult = "学習中";
        phase = "スナップショット作成";
        trainingExecutor.submit(() -> runTraining(sampleCount));
        MaidMind.LOGGER.info(
                "[Learning] Reinforcement training started: mode={} samples={}",
                LearningModeController.getMode().id(),
                sampleCount
        );
        return true;
    }

    private void runTraining(long sampleCount) {
        Path candidatePath = activeCheckpointPath.resolveSibling(
                activeCheckpointPath.getFileName() + ".candidate.pt"
        );
        long startedNanos = System.nanoTime();
        boolean trainingSucceeded = false;
        try {
            phase = "スナップショット作成";
            CombatSequenceExperienceStorage.createTrainingSnapshot(trainingSnapshotPath);
            MaidMind.LOGGER.info(
                    "[Learning] Snapshot ready: samples={} size={} bytes",
                    sampleCount, fileSize(trainingSnapshotPath)
            );

            phase = "データセット変換";
            runCommand(
                    "dataset_conversion",
                    MaidMindConfig.UNIFIED_POLICY_PYTHON.get(),
                    converterScript.toString(),
                    "--input", trainingSnapshotPath.toString(),
                    "--schema", schemaPath.toString(),
                    "--output", datasetPath.toString(),
                    "--strict"
            );
            MaidMind.LOGGER.info(
                    "[Learning] Dataset ready: size={} bytes",
                    fileSize(datasetPath)
            );

            phase = "REINFORCE学習";
            Files.deleteIfExists(candidatePath);
            runCommand(
                    "reinforcement_training",
                    MaidMindConfig.UNIFIED_POLICY_PYTHON.get(),
                    trainerScript.toString(),
                    "--dataset", datasetPath.toString(),
                    "--checkpoint", activeCheckpointPath.toString(),
                    "--output", candidatePath.toString(),
                    "--epochs", Integer.toString(MaidMindConfig.LEARNING_TRAINING_EPOCHS.get()),
                    "--batch-size", Integer.toString(MaidMindConfig.LEARNING_TRAINING_BATCH_SIZE.get()),
                    "--device", MaidMindConfig.UNIFIED_POLICY_DEVICE.get()
            );
            if (!Files.isRegularFile(candidatePath) || Files.size(candidatePath) == 0L) {
                throw new IOException("Training completed without producing a candidate checkpoint");
            }
            trainingSucceeded = true;

            if (server == null || stopping) {
                throw new IOException("Minecraft server stopped before candidate promotion");
            }
            phase = "モデル切り替え待ち";
            boolean swapQueued = UnifiedCombatInferenceRuntime.INSTANCE.requestCheckpointSwap(
                    candidatePath,
                    () -> promoteCandidate(candidatePath)
            );
            if (!swapQueued) {
                throw new IOException("Inference runtime rejected the candidate checkpoint swap");
            }
            lastTrainingSampleCount = sampleCount;
            lastResult = "候補モデルの切り替え待ち";
            MaidMind.LOGGER.info(
                    "[Learning] Candidate ready: samples={} size={} bytes elapsedMs={}",
                    sampleCount, fileSize(candidatePath), elapsedMillis(startedNanos)
            );
        } catch (Exception exception) {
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
                if (trainingSnapshotPath != null) {
                    Files.deleteIfExists(trainingSnapshotPath);
                }
                if (trainingSucceeded && datasetPath != null) {
                    Files.deleteIfExists(datasetPath);
                }
                if (!trainingSucceeded) {
                    Files.deleteIfExists(candidatePath);
                }
            } catch (IOException exception) {
                MaidMind.LOGGER.warn("[Learning] Could not remove temporary training files", exception);
            }
            trainingProcess = null;
            training.set(false);
            MaidMind.LOGGER.info(
                    "[Learning] Training worker finished: phase={} samples={} elapsedMs={} experienceBytes={}",
                    phase, sampleCount, elapsedMillis(startedNanos), fileSize(experiencePath)
            );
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
                "[Learning] Python stage started: stage={} command={}",
                stage, command
        );
        try (BufferedReader reader = new BufferedReader(new InputStreamReader(
                process.getInputStream(), StandardCharsets.UTF_8
        ))) {
            String line;
            while ((line = reader.readLine()) != null) {
                MaidMind.LOGGER.info("[Learning][Python] {}", line);
            }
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

    private boolean validatePaths() {
        if (!MaidMindConfig.ENABLE_UNIFIED_COMBAT_POLICY.get()
                || experiencePath == null || !Files.isRegularFile(experiencePath)
                || !Files.isRegularFile(schemaPath)
                || !Files.isRegularFile(converterScript)
                || !Files.isRegularFile(trainerScript)
                || !Files.isRegularFile(activeCheckpointPath)) {
            MaidMind.LOGGER.error(
                    "[Learning] Training paths are unavailable: experiences={} schema={} converter={} trainer={} checkpoint={}",
                    experiencePath, schemaPath, converterScript, trainerScript, activeCheckpointPath
            );
            lastResult = "学習ファイルが見つからない";
            return false;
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
                + ", lastResult=" + lastResult;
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
