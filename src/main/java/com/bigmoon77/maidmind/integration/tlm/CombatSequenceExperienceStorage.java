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

import java.io.BufferedWriter;
import java.io.IOException;
import java.lang.reflect.Type;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.Base64;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.stream.Stream;

/**
 * Append-only persistence for complete unified-policy action sequences.
 *
 * This dataset is deliberately separate from the legacy single-action replay
 * file so old samples cannot be mistaken for sequence supervision.
 */
public final class CombatSequenceExperienceStorage {
    private static final String DIRECTORY_NAME = "maidmind";
    private static final String FILE_NAME = "combat_action_sequences_v" + CombatFeatureSchema.defaultSchema().version() + ".jsonl";
    private static final int RECORD_VERSION = 2;

    private static final Gson GSON = new GsonBuilder()
            .registerTypeAdapter(ResourceLocation.class, new ResourceLocationAdapter())
            .disableHtmlEscaping()
            .create();

    private static Path storagePath;
    private static long recordCount;

    private CombatSequenceExperienceStorage() {
    }

    public static synchronized void initialize(MinecraftServer server) {
        storagePath = server.getWorldPath(LevelResource.ROOT)
                .resolve(DIRECTORY_NAME)
                .resolve(FILE_NAME);
        recordCount = 0L;
        if (Files.isRegularFile(storagePath)) {
            try (Stream<String> lines = Files.lines(storagePath, StandardCharsets.UTF_8)) {
                recordCount = lines.filter(line -> !line.isBlank()).count();
            } catch (IOException exception) {
                MaidMind.LOGGER.error(
                        "[CombatSequenceStorage] Failed to count existing experiences",
                        exception
                );
            }
        }
        MaidMind.LOGGER.info(
                "[CombatSequenceStorage] Sequence dataset path: {}",
                storagePath
        );
    }

    public static synchronized void append(
            CombatSequenceExperience experience,
            EncodedCombatObservation observation,
            EncodedCombatObservation nextObservation
    ) {
        if (storagePath == null) {
            MaidMind.LOGGER.warn(
                    "[CombatSequenceStorage] Storage is not initialized; sequence was not persisted"
            );
            return;
        }

        try {
            Files.createDirectories(storagePath.getParent());
            StoredSequence stored = new StoredSequence(
                    RECORD_VERSION,
                    StoredExperience.from(experience),
                    StoredObservation.from(observation),
                    nextObservation == null ? null : StoredObservation.from(nextObservation)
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
            recordCount++;
        } catch (IOException | RuntimeException exception) {
            MaidMind.LOGGER.error(
                    "[CombatSequenceStorage] Failed to append sequence for maid {}",
                    experience.maidUuid(),
                    exception
            );
        }
    }

    public static Path getStoragePath() {
        return storagePath;
    }

    public static long getRecordCount() {
        return recordCount;
    }

    public static void createTrainingSnapshot(Path destination) throws IOException {
        Path source;
        long snapshotSize;
        synchronized (CombatSequenceExperienceStorage.class) {
            source = storagePath;
            if (source == null || !Files.isRegularFile(source)) {
                throw new IOException("Sequence experience storage is not available");
            }
            snapshotSize = Files.size(source);
        }

        Path destinationParent = destination.getParent();
        if (destinationParent != null) {
            Files.createDirectories(destinationParent);
        }

        try (
                FileChannel sourceChannel = FileChannel.open(
                        source,
                        StandardOpenOption.READ
                );
                FileChannel destinationChannel = FileChannel.open(
                        destination,
                        StandardOpenOption.CREATE,
                        StandardOpenOption.WRITE,
                        StandardOpenOption.TRUNCATE_EXISTING
                )
        ) {
            long copiedBytes = 0L;
            while (copiedBytes < snapshotSize) {
                long transferredBytes = sourceChannel.transferTo(
                        copiedBytes,
                        snapshotSize - copiedBytes,
                        destinationChannel
                );
                if (transferredBytes <= 0L) {
                    throw new IOException(
                            "Could not complete sequence training snapshot: copied="
                                    + copiedBytes + " expected=" + snapshotSize
                    );
                }
                copiedBytes += transferredBytes;
            }
        }
    }

    public static synchronized void close() {
        storagePath = null;
        recordCount = 0L;
    }

    private record StoredSequence(
            int schemaVersion,
            StoredExperience experience,
            StoredObservation observation,
            StoredObservation nextObservation
    ) {
    }

    private record StoredExperience(
            java.util.UUID maidUuid,
            long gameTime,
            java.util.List<CombatActionSequence.ActionStep> actions,
            double reward,
            boolean terminal
    ) {
        private static StoredExperience from(CombatSequenceExperience experience) {
            return new StoredExperience(
                    experience.maidUuid(),
                    experience.gameTime(),
                    experience.actions(),
                    experience.reward(),
                    experience.terminal()
            );
        }
    }

    private record StoredObservation(
            int schemaVersion,
            int categoricalSchemaVersion,
            String schemaFingerprint,
            String values,
            java.util.List<String> entityTypeIds,
            java.util.List<String> terrainGroundBlockIds,
            java.util.List<String> terrainFeetBlockIds,
            java.util.List<String> terrainHeadBlockIds,
            java.util.List<Integer> inventorySlots,
            java.util.List<String> inventoryItemIds,
            java.util.List<Integer> inventoryCounts
    ) {
        private static StoredObservation from(EncodedCombatObservation observation) {
            return new StoredObservation(
                    observation.schemaVersion(),
                    observation.categoricalSchemaVersion(),
                    observation.schemaFingerprint(),
                    encodeFloat32(observation.values()),
                    observation.entityTypeIds(),
                    observation.terrainGroundBlockIds(),
                    observation.terrainFeetBlockIds(),
                    observation.terrainHeadBlockIds(),
                    observation.inventorySlots(),
                    observation.inventoryItemIds(),
                    observation.inventoryCounts()
            );
        }
    }

    private static String encodeFloat32(double[] values) {
        ByteBuffer buffer = ByteBuffer.allocate(values.length * Float.BYTES)
                .order(ByteOrder.LITTLE_ENDIAN);
        for (double value : values) {
            buffer.putFloat((float) value);
        }
        return Base64.getEncoder().encodeToString(buffer.array());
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
