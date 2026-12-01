package com.bigmoon77.maidmind.integration.tlm;

import java.nio.file.Files;
import java.nio.file.InvalidPathException;
import java.nio.file.Path;

/**
 * Resolves repository tools and world-scoped policy artifacts.
 *
 * The worker lives with the mod development repository, while each world's
 * checkpoint lives beside that world's sequence experience file.
 */
public final class UnifiedPolicyPaths {
    private static final String WORKER_RELATIVE_PATH = "tools/training/inference_worker.py";
    private static final String DEFAULT_CHECKPOINT_FILE_NAME =
            "unified_combat_policy_v" + CombatFeatureSchema.defaultSchema().version() + ".pt";
    private static final int MAX_PARENT_SEARCH_DEPTH = 8;

    private UnifiedPolicyPaths() {
    }

    /**
     * Finds the worker by walking upward from the process working directory.
     * This supports Forge's normal run/ working directory and direct launches
     * from the repository root without embedding a machine-specific path.
     */
    public static String discoverWorkerScript() {
        String workingDirectory = System.getProperty("user.dir", ".");
        Path current;
        try {
            current = Path.of(workingDirectory).toAbsolutePath().normalize();
        } catch (InvalidPathException exception) {
            return "";
        }

        for (int depth = 0; current != null && depth < MAX_PARENT_SEARCH_DEPTH; depth++) {
            Path candidate = current.resolve(WORKER_RELATIVE_PATH).normalize();
            if (Files.isRegularFile(candidate)) {
                return candidate.toString();
            }
            current = current.getParent();
        }
        return "";
    }

    /**
     * Uses an explicitly configured worker path, or discovers the repository
     * worker when the generated server config leaves the field empty.
     */
    public static Path resolveWorkerScript(String configuredPath) {
        String pathValue = configuredPath == null ? "" : configuredPath.trim();
        if (pathValue.isEmpty()) {
            pathValue = discoverWorkerScript();
        }
        return pathValue.isEmpty() ? null : Path.of(pathValue).normalize();
    }

    /**
     * Resolves a blank checkpoint setting to the current world's maidmind
     * data directory. An explicit configured path always takes precedence.
     */
    public static Path resolveCheckpointPath(String configuredPath, Path experiencePath) {
        String pathValue = configuredPath == null ? "" : configuredPath.trim();
        if (!pathValue.isEmpty()) {
            return Path.of(pathValue).normalize();
        }
        if (experiencePath == null) {
            return null;
        }
        return experiencePath.resolveSibling(DEFAULT_CHECKPOINT_FILE_NAME)
                .toAbsolutePath()
                .normalize();
    }

    /**
     * Reports whether a deployable checkpoint already exists at the resolved
     * world-specific location.
     */
    public static boolean hasCheckpoint(String configuredPath, Path experiencePath) {
        try {
            Path checkpointPath = resolveCheckpointPath(configuredPath, experiencePath);
            return checkpointPath != null
                    && Files.isRegularFile(checkpointPath)
                    && Files.size(checkpointPath) > 0L;
        } catch (Exception exception) {
            return false;
        }
    }
}
