package com.bigmoon77.maidmind.integration.tlm;

import com.bigmoon77.maidmind.MaidMind;
import com.bigmoon77.maidmind.integration.tlm.CombatObservationEncoder.EncodedCombatObservation;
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
import java.util.List;

/**
 * Persists raw combat transitions and their fixed-schema numeric vectors as JSONL.
 *
 * The append-only file is the durable training source. Older raw-only records
 * remain readable and can be re-encoded with the current feature schema.
 */
public final class CombatExperienceStorage {
    private static final String DIRECTORY_NAME = "maidmind";
    private static final String FILE_NAME = "combat_experience.jsonl";
    private static final String FEATURE_SCHEMA_FILE_NAME = "combat_feature_schema.json";
    private static final int LEGACY_RECORD_VERSION = 1;
    private static final int RECORD_VERSION = 2;

    private static final Gson GSON = new GsonBuilder()
            .registerTypeAdapter(ResourceLocation.class, new ResourceLocationAdapter())
            .disableHtmlEscaping()
            .create();

    private static final Gson PRETTY_GSON = new GsonBuilder()
            .disableHtmlEscaping()
            .setPrettyPrinting()
            .create();

    private static final CombatObservationEncoder ENCODER =
            CombatObservationEncoder.defaultEncoder();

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
        CombatSequenceExperienceStorage.initialize(server);

        CombatExperienceBuffer.INSTANCE.clear();
        writeFeatureSchema();

        if (!Files.exists(storagePath)) {
            MaidMind.LOGGER.info("[CombatExperienceStorage] No existing dataset at {}", storagePath);
            return;
        }

        int loadedCount = 0;
        int skippedCount = 0;
        int legacyCount = 0;

        try (BufferedReader reader = Files.newBufferedReader(storagePath, StandardCharsets.UTF_8)) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.isBlank()) {
                    continue;
                }

                try {
                    StoredExperience stored = GSON.fromJson(line, StoredExperience.class);
                    if (stored == null || stored.experience() == null
                            || (stored.schemaVersion() != LEGACY_RECORD_VERSION
                            && stored.schemaVersion() != RECORD_VERSION)) {
                        skippedCount++;
                        continue;
                    }

                    CombatExperience experience = stored.experience();
                    if (stored.schemaVersion() == LEGACY_RECORD_VERSION
                            || stored.observation() == null
                            || (!experience.terminal() && stored.nextObservation() == null)) {
                        legacyCount++;
                    }

                    CombatExperienceBuffer.INSTANCE.add(experience);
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
                "[CombatExperienceStorage] Loaded {} records into replay buffer ({} legacy raw-only, {} invalid records skipped, {} retained)",
                loadedCount,
                legacyCount,
                skippedCount,
                CombatExperienceBuffer.INSTANCE.size()
        );
    }

    /**
     * Appends one transition with both raw observations and NN-ready vectors.
     */
    public static void append(CombatExperience experience) {
        EncodedCombatObservation observation = ENCODER.encode(experience.observation());
        EncodedCombatObservation nextObservation = experience.nextObservation() == null
                ? null : ENCODER.encode(experience.nextObservation());
        append(experience, observation, nextObservation);
    }

    public static void append(
            CombatExperience experience,
            EncodedCombatObservation observation,
            EncodedCombatObservation nextObservation
    ) {
        if (storagePath == null) {
            MaidMind.LOGGER.warn(
                    "[CombatExperienceStorage] Storage is not initialized; experience was not persisted"
            );
            return;
        }

        try {
            Files.createDirectories(storagePath.getParent());
            StoredExperience stored = new StoredExperience(
                    RECORD_VERSION,
                    experience,
                    observation,
                    nextObservation
            );

            try (BufferedWriter writer = Files.newBufferedWriter(
                    storagePath,
                    StandardCharsets.UTF_8,
                    StandardOpenOption.CREATE,
                    StandardOpenOption.WRITE,
                    StandardOpenOption.APPEND
            )) {
                writer.write(GSON.toJson(stored));
                writer.newLine();
            }
        } catch (IOException | RuntimeException exception) {
            MaidMind.LOGGER.error(
                    "[CombatExperienceStorage] Failed to append experience for maid {}",
                    experience.maidUuid(),
                    exception
            );
        }
    }

    private static void writeFeatureSchema() {
        if (storagePath == null) {
            return;
        }

        CombatFeatureSchema schema = CombatFeatureSchema.defaultSchema();
        Path schemaDirectory = storagePath.getParent();
        Path schemaPath = schemaDirectory.resolve(
                "combat_feature_schema_v" + schema.version() + ".json"
        );
        Path currentSchemaPath = schemaDirectory.resolve(FEATURE_SCHEMA_FILE_NAME);
        FeatureSchemaMetadata metadata = new FeatureSchemaMetadata(
                schema.version(),
                2,
                schema.fingerprint(),
                schema.inputSize(),
                schema.featureNames()
        );

        preservePreviousFeatureSchema(currentSchemaPath, schemaDirectory);
        writeFeatureSchemaFile(schemaPath, metadata);
        writeFeatureSchemaFile(currentSchemaPath, metadata);
    }

    /**
     * Preserves the previous generic schema sidecar under its own version before
     * the generic compatibility alias is updated to the current schema.
     */
    private static void preservePreviousFeatureSchema(Path currentSchemaPath, Path schemaDirectory) {
        if (!Files.isRegularFile(currentSchemaPath)) {
            return;
        }
        try {
            FeatureSchemaMetadata previous = PRETTY_GSON.fromJson(
                    Files.readString(currentSchemaPath, StandardCharsets.UTF_8),
                    FeatureSchemaMetadata.class
            );
            if (previous == null || previous.schemaVersion() < 1) {
                return;
            }
            Path previousVersionPath = schemaDirectory.resolve(
                    "combat_feature_schema_v" + previous.schemaVersion() + ".json"
            );
            if (!Files.exists(previousVersionPath)) {
                Files.copy(currentSchemaPath, previousVersionPath);
                MaidMind.LOGGER.info(
                        "[CombatExperienceStorage] Preserved previous schema v{} at {}",
                        previous.schemaVersion(),
                        previousVersionPath
                );
            }
        } catch (IOException | RuntimeException exception) {
            MaidMind.LOGGER.warn(
                    "[CombatExperienceStorage] Could not preserve the previous feature schema at {}",
                    currentSchemaPath,
                    exception
            );
        }
    }

    private static void writeFeatureSchemaFile(
            Path schemaPath,
            FeatureSchemaMetadata metadata
    ) {
        try {
            Files.createDirectories(schemaPath.getParent());
            Files.writeString(
                    schemaPath,
                    PRETTY_GSON.toJson(metadata),
                    StandardCharsets.UTF_8,
                    StandardOpenOption.CREATE,
                    StandardOpenOption.TRUNCATE_EXISTING,
                    StandardOpenOption.WRITE
            );
        } catch (IOException exception) {
            MaidMind.LOGGER.error(
                    "[CombatExperienceStorage] Failed to write feature schema to {}",
                    schemaPath,
                    exception
            );
        }
    }

    public static void close() {
        storagePath = null;
        CombatSequenceExperienceStorage.close();
    }

    private record StoredExperience(
            int schemaVersion,
            CombatExperience experience,
            EncodedCombatObservation observation,
            EncodedCombatObservation nextObservation
    ) {
    }

    private record FeatureSchemaMetadata(
            int schemaVersion,
            int categoricalSchemaVersion,
            String fingerprint,
            int inputSize,
            List<String> featureNames
    ) {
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
