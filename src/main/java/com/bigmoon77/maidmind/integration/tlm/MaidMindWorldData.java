package com.bigmoon77.maidmind.integration.tlm;

import net.minecraft.nbt.CompoundTag;
import net.minecraft.server.MinecraftServer;
import net.minecraft.world.level.saveddata.SavedData;

/**
 * Stores MaidMind's world-level command settings in the overworld data storage.
 */
public final class MaidMindWorldData extends SavedData {
    private static final String DATA_NAME = "maidmind_settings";
    private static final String LEARNING_MODE_KEY = "learning_mode";
    private static final String RESPAWN_MODE_KEY = "respawn_mode";

    private LearningMode learningMode = LearningMode.INFERENCE_ONLY;
    private MaidRespawnMode respawnMode = MaidRespawnMode.DISABLED;

    public MaidMindWorldData() {
    }

    public static MaidMindWorldData get(MinecraftServer server) {
        return server.overworld().getDataStorage().computeIfAbsent(
                MaidMindWorldData::load,
                MaidMindWorldData::new,
                DATA_NAME
        );
    }

    private static MaidMindWorldData load(CompoundTag tag) {
        MaidMindWorldData data = new MaidMindWorldData();
        data.learningMode = readLearningMode(tag.getString(LEARNING_MODE_KEY));
        data.respawnMode = readRespawnMode(tag.getString(RESPAWN_MODE_KEY));
        return data;
    }

    private static LearningMode readLearningMode(String id) {
        if (id.isBlank()) {
            return LearningMode.INFERENCE_ONLY;
        }
        try {
            return LearningMode.fromId(id);
        } catch (IllegalArgumentException exception) {
            return LearningMode.INFERENCE_ONLY;
        }
    }

    private static MaidRespawnMode readRespawnMode(String id) {
        if (id.isBlank()) {
            return MaidRespawnMode.DISABLED;
        }
        try {
            return MaidRespawnMode.fromId(id);
        } catch (IllegalArgumentException exception) {
            return MaidRespawnMode.DISABLED;
        }
    }

    public LearningMode getLearningMode() {
        return learningMode;
    }

    public void setLearningMode(LearningMode mode) {
        if (mode != learningMode) {
            learningMode = mode;
            setDirty();
        }
    }

    public MaidRespawnMode getRespawnMode() {
        return respawnMode;
    }

    public void setRespawnMode(MaidRespawnMode mode) {
        if (mode != respawnMode) {
            respawnMode = mode;
            setDirty();
        }
    }

    @Override
    public CompoundTag save(CompoundTag tag) {
        tag.putString(LEARNING_MODE_KEY, learningMode.id());
        tag.putString(RESPAWN_MODE_KEY, respawnMode.id());
        return tag;
    }
}
