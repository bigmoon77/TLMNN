package com.bigmoon77.maidmind.integration.tlm;

import java.util.Locale;

/**
 * Runtime learning mode selected by the server operator.
 *
 * Continuous and batch training are selectable now; their training backends
 * are introduced in later implementation steps. Until then, inference remains
 * the only active neural operation.
 */
public enum LearningMode {
    INFERENCE_ONLY("inference_only"),
    CONTINUOUS("continuous"),
    BATCH("batch");

    private final String id;

    LearningMode(String id) {
        this.id = id;
    }

    public String id() {
        return id;
    }

    public String getDisplayName() {
        return switch (this) {
            case INFERENCE_ONLY -> "推論専用";
            case CONTINUOUS -> "常時学習";
            case BATCH -> "バッチ学習";
        };
    }

    public static LearningMode fromId(String id) {
        String normalized = id.trim().toLowerCase(Locale.ROOT);
        for (LearningMode mode : values()) {
            if (mode.id.equals(normalized)) {
                return mode;
            }
        }
        throw new IllegalArgumentException("Unknown learning mode: " + id);
    }
}
