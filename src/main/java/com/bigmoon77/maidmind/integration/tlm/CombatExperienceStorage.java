package com.bigmoon77.maidmind.integration.tlm;

import com.bigmoon77.maidmind.MaidMind;
import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonDeserializationContext;
import com.google.gson.JsonDeserializer;
import com.google.gson.JsonElement;
import com.google.gson.JsonParseException;
import com.google.gson.JsonSerializationContext;
import com.google.gson.JsonSerializer;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.server.MinecraftServer;
import net.minecraft.world.level.storage.LevelResource;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.lang.reflect.Type;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;

/**
 * Persists immutable combat transitions as newline-delimited JSON in the world save.
 *
 * The append-only file is the durable source. The in-memory replay buffer is
 * reconstructed from it on server startup and remains bounded per maid.
 */
public final class CombatExperienceStorage {
    private static final String DIRECTORY_NAME = "maidmind";
    private static final String FILE_NAME = "combat_experience.jsonl";
    private static final int SCHEMA_VERSION = 1;

    private static final Gson GSON = new GsonBuilder()
            .registerTypeAdapter(ResourceLocation.class, new ResourceLocationAdapter())
            .disableHtmlEscaping()
            .create();

    private static Path storagePath;

    private CombatExperienceStorage() {
    }

    /**
     * Loads the most recent bounded replay window for every maid in this world.
     */
    public static void load(MinecraftServer server) {
        storagePath = server.getWorldPath(LevelResource.ROOT)
                .resolve(DIRECTORY_NAME)
                .resolve(FILE_NAME);

        CombatExperienceBuffer.INSTANCE.clear();

        if (!Files.exists(storagePath)) {
            MaidMind.LOGGER.info("[CombatExperienceStorage] No existing dataset at {}", storagePath);
            return;
        }

        int loadedCount = 0;
        int skippedCount = 0;

        try (BufferedReader reader = Files.newBufferedReader(storagePath, StandardCharsets.UTF_8)) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.isBlank()) {
                    continue;
                }

                try {
                    StoredExperience stored = GSON.fromJson(line, StoredExperience.class);
                    if (stored == null || stored.experience() == null
                            || stored.schemaVersion() != SCHEMA_VERSION) {
                        skippedCount++;
                        continue;
                    }

                    CombatExperienceBuffer.INSTANCE.add(stored.experience());
                    loadedCount++;
                } catch (RuntimeException exception) {
                    skippedCount++;
                    MaidMind.LOGGER.warn(
                            "[CombatExperienceStorage] Skipping invalid experience record: {}",
                            exception.getMessage()
                    );
                }
            }
        } catch (IOException exception) {
            MaidMind.LOGGER.error(
                    "[CombatExperienceStorage] Failed to load dataset from {}",
                    storagePath,
                    exception
            );
            return;
        }

        MaidMind.LOGGER.info(
                "[CombatExperienceStorage] Loaded {} records into replay buffer ({} invalid records skipped, {} retained)",
                loadedCount,
                skippedCount,
                CombatExperienceBuffer.INSTANCE.size()
        );
    }

    /**
     * Appends one completed transition to the active world's durable dataset.
     */
    public static void append(CombatExperience experience) {
        if (storagePath == null) {
            MaidMind.LOGGER.warn(
                    "[CombatExperienceStorage] Storage is not initialized; experience was not persisted"
            );
            return;
        }

        try {
            Files.createDirectories(storagePath.getParent());
            try (BufferedWriter writer = Files.newBufferedWriter(
                    storagePath,
                    StandardCharsets.UTF_8,
                    StandardOpenOption.CREATE,
                    StandardOpenOption.WRITE,
                    StandardOpenOption.APPEND
            )) {
                writer.write(GSON.toJson(new StoredExperience(SCHEMA_VERSION, experience)));
                writer.newLine();
            }
        } catch (IOException exception) {
            MaidMind.LOGGER.error(
                    "[CombatExperienceStorage] Failed to append experience for maid {}",
                    experience.maidUuid(),
                    exception
            );
        }
    }

    public static void close() {
        storagePath = null;
    }

    private record StoredExperience(int schemaVersion, CombatExperience experience) {
    }

    private static final class ResourceLocationAdapter
            implements JsonSerializer<ResourceLocation>, JsonDeserializer<ResourceLocation> {
        @Override
        public JsonElement serialize(
                ResourceLocation source,
                Type typeOfSource,
                JsonSerializationContext context
        ) {
            return context.serialize(source.toString());
        }

        @Override
        public ResourceLocation deserialize(
                JsonElement json,
                Type typeOfT,
                JsonDeserializationContext context
        ) throws JsonParseException {
            return new ResourceLocation(json.getAsString());
        }
    }
}
