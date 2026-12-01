package com.bigmoon77.maidmind.integration.tlm;

import java.util.Locale;

/**
 * Controls automatic maid respawning independently from neural learning.
 */
public enum MaidRespawnMode {
    DISABLED("disabled"),
    AUTOMATIC("automatic");

    private final String id;

    MaidRespawnMode(String id) {
        this.id = id;
    }

    public String id() {
        return id;
    }

    public String getDisplayName() {
        return switch (this) {
            case DISABLED -> "無効";
            case AUTOMATIC -> "自動復活";
        };
    }

    public static MaidRespawnMode fromId(String id) {
        String normalized = id.trim().toLowerCase(Locale.ROOT);
        for (MaidRespawnMode mode : values()) {
            if (mode.id.equals(normalized)) {
                return mode;
            }
        }
        throw new IllegalArgumentException("Unknown maid respawn mode: " + id);
    }
}
