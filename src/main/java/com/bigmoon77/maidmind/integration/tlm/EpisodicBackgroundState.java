package com.bigmoon77.maidmind.integration.tlm;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.Properties;

/** Small world-local checkpoint for episodic background scheduling. */
final class EpisodicBackgroundState {
    private final Path statePath;
    private volatile long lastAttemptSampleCount = -1L;
    private volatile long lastSuccessSampleCount = -1L;
    private volatile String lastStatus = "未実行";

    EpisodicBackgroundState(Path statePath) {
        this.statePath = statePath;
    }

    void load() throws IOException {
        if (!Files.isRegularFile(statePath)) {
            return;
        }
        Properties properties = new Properties();
        try (InputStream input = Files.newInputStream(statePath)) {
            properties.load(input);
        }
        lastAttemptSampleCount = parseLong(properties.getProperty("last_attempt_sample_count"), -1L);
        lastSuccessSampleCount = parseLong(properties.getProperty("last_success_sample_count"), -1L);
        lastStatus = properties.getProperty("last_status", "未実行");
    }

    void initializeBaseline(long sampleCount) throws IOException {
        if (lastAttemptSampleCount >= 0L) {
            return;
        }
        lastAttemptSampleCount = sampleCount;
        lastStatus = "初期化";
        save();
    }

    boolean isDue(long sampleCount, int intervalSamples) {
        return lastAttemptSampleCount < 0L
                || sampleCount - lastAttemptSampleCount >= intervalSamples;
    }

    void recordAttempt(long sampleCount) throws IOException {
        lastAttemptSampleCount = sampleCount;
        lastStatus = "実行中";
        save();
    }

    void recordSuccess(long sampleCount) throws IOException {
        lastSuccessSampleCount = sampleCount;
        lastStatus = "成功";
        save();
    }

    void recordFailure() throws IOException {
        lastStatus = "失敗";
        save();
    }

    long lastAttemptSampleCount() {
        return lastAttemptSampleCount;
    }

    long lastSuccessSampleCount() {
        return lastSuccessSampleCount;
    }

    String lastStatus() {
        return lastStatus;
    }

    private void save() throws IOException {
        Path parent = statePath.getParent();
        if (parent != null) {
            Files.createDirectories(parent);
        }
        Properties properties = new Properties();
        properties.setProperty("last_attempt_sample_count", Long.toString(lastAttemptSampleCount));
        properties.setProperty("last_success_sample_count", Long.toString(lastSuccessSampleCount));
        properties.setProperty("last_status", lastStatus);
        Path temporaryPath = statePath.resolveSibling(statePath.getFileName() + ".tmp");
        try (OutputStream output = Files.newOutputStream(temporaryPath)) {
            properties.store(output, "MaidMind episodic background state");
        }
        try {
            Files.move(temporaryPath, statePath, StandardCopyOption.REPLACE_EXISTING,
                    StandardCopyOption.ATOMIC_MOVE);
        } catch (IOException atomicMoveException) {
            Files.move(temporaryPath, statePath, StandardCopyOption.REPLACE_EXISTING);
        }
    }

    private static long parseLong(String value, long fallback) {
        if (value == null) {
            return fallback;
        }
        try {
            return Long.parseLong(value);
        } catch (NumberFormatException exception) {
            return fallback;
        }
    }
}
