package com.bigmoon77.maidmind.integration.tlm;

import com.bigmoon77.maidmind.MaidMind;
import com.google.gson.Gson;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Owns one persistent Python inference worker.
 *
 * All process I/O is performed on a dedicated daemon thread. Callers may
 * submit immutable observations from the server thread and consume the
 * returned future without blocking a Minecraft tick.
 */
public final class UnifiedPolicyProcess implements AutoCloseable {
    private static final Gson GSON = new Gson();
    private static final int MAX_INFERENCE_BATCH_SIZE = 8;
    private static final long BATCH_COLLECTION_WAIT_NANOS = 3_000_000L;
    private static final Request STOP_REQUEST = new Request(null, 0, null, null, 0L, 0.0);

    private final String pythonExecutable;
    private final Path workerScript;
    private final Path checkpoint;
    private final Path episodicQueryCheckpoint;
    private final Path episodicMemory;
    private final String device;
    private final LinkedBlockingQueue<Request> requests = new LinkedBlockingQueue<>();
    private final AtomicBoolean started = new AtomicBoolean(false);
    private final AtomicBoolean closed = new AtomicBoolean(false);
    private final CompletableFuture<WorkerStatus> ready = new CompletableFuture<>();

    private volatile Process process;
    private Thread workerThread;

    public UnifiedPolicyProcess(
            String pythonExecutable,
            Path workerScript,
            Path checkpoint,
            String device,
            Path episodicQueryCheckpoint,
            Path episodicMemory
    ) {
        this.pythonExecutable = requireText(pythonExecutable, "pythonExecutable");
        this.workerScript = Objects.requireNonNull(workerScript, "workerScript")
                .toAbsolutePath().normalize();
        this.checkpoint = Objects.requireNonNull(checkpoint, "checkpoint")
                .toAbsolutePath().normalize();
        this.device = requireText(device, "device");
        if ((episodicQueryCheckpoint == null) != (episodicMemory == null)) {
            throw new IllegalArgumentException(
                    "episodic query checkpoint and memory bank must be configured together"
            );
        }
        this.episodicQueryCheckpoint = episodicQueryCheckpoint == null
                ? null : episodicQueryCheckpoint.toAbsolutePath().normalize();
        this.episodicMemory = episodicMemory == null
                ? null : episodicMemory.toAbsolutePath().normalize();
        if (!device.equals("auto") && !device.equals("cpu") && !device.equals("cuda")) {
            throw new IllegalArgumentException("device must be auto, cpu, or cuda");
        }
    }

    public synchronized CompletableFuture<WorkerStatus> start() {
        if (closed.get()) {
            throw new IllegalStateException("Inference process is closed");
        }
        if (started.compareAndSet(false, true)) {
            workerThread = new Thread(this::runWorker, "MaidMind-UnifiedPolicy");
            workerThread.setDaemon(true);
            workerThread.start();
        }
        return ready;
    }

    public CompletableFuture<InferenceResult> submit(
            CombatObservationEncoder.EncodedCombatObservation observation
    ) {
        return submit(observation, false, 0.0);
    }

    public CompletableFuture<InferenceResult> submit(
            CombatObservationEncoder.EncodedCombatObservation observation,
            boolean stochastic
    ) {
        return submit(observation, stochastic, 0.0);
    }

    public CompletableFuture<InferenceResult> submit(
            CombatObservationEncoder.EncodedCombatObservation observation,
            boolean stochastic,
            double noiseScale
    ) {
        return submit(observation, stochastic, noiseScale, List.of());
    }

    public CompletableFuture<InferenceResult> submit(
            CombatObservationEncoder.EncodedCombatObservation observation,
            boolean stochastic,
            double noiseScale,
            List<List<Double>> recentHistory
    ) {
        return submit(observation, stochastic, noiseScale, recentHistory, CommandFollowingCommand.none());
    }

    public CompletableFuture<InferenceResult> submit(
            CombatObservationEncoder.EncodedCombatObservation observation,
            boolean stochastic,
            double noiseScale,
            List<List<Double>> recentHistory,
            CommandFollowingCommand command
    ) {
        Objects.requireNonNull(observation, "observation");
        if (!Double.isFinite(noiseScale) || noiseScale < 0.0) {
            throw new IllegalArgumentException("noiseScale must be finite and non-negative");
        }
        if (!started.get()) {
            throw new IllegalStateException("Inference process has not been started");
        }
        if (closed.get()) {
            throw new IllegalStateException("Inference process is closed");
        }
        long serializationStartedNanos = System.nanoTime();
        JsonObject request = JsonParser.parseString(GSON.toJson(observation)).getAsJsonObject();
        request.addProperty("stochastic", stochastic);
        request.addProperty("noiseScale", noiseScale);
        request.add("recentSequenceHistory", GSON.toJsonTree(recentHistory));
        request.add("command", GSON.toJsonTree(Objects.requireNonNull(command, "command")));
        String requestJson = GSON.toJson(request);
        double requestSerializationMillis = nanosToMillis(
                System.nanoTime() - serializationStartedNanos
        );
        CompletableFuture<InferenceResult> result = new CompletableFuture<>();
        requests.add(new Request(
                requestJson,
                observation.schemaVersion(),
                observation.schemaFingerprint(),
                result,
                System.nanoTime(),
                requestSerializationMillis
        ));
        return result;
    }

    private void runWorker() {
        List<Request> pending = new ArrayList<>();
        try {
            ProcessBuilder processBuilder = new ProcessBuilder(
                    pythonExecutable,
                    workerScript.toString(),
                    "--checkpoint",
                    checkpoint.toString(),
                    "--device",
                    device
            );
            if (episodicQueryCheckpoint != null && episodicMemory != null) {
                processBuilder.command().add("--episodic-query-checkpoint");
                processBuilder.command().add(episodicQueryCheckpoint.toString());
                processBuilder.command().add("--episodic-memory");
                processBuilder.command().add(episodicMemory.toString());
            }
            process = processBuilder.start();
            Process runningProcess = process;
            Thread errorThread = new Thread(
                    () -> forwardErrorStream(runningProcess),
                    "MaidMind-UnifiedPolicy-Stderr"
            );
            errorThread.setDaemon(true);
            errorThread.start();

            try (
                    BufferedWriter writer = new BufferedWriter(new OutputStreamWriter(
                            process.getOutputStream(), StandardCharsets.UTF_8
                    ));
                    BufferedReader reader = new BufferedReader(new InputStreamReader(
                            process.getInputStream(), StandardCharsets.UTF_8
                    ))
            ) {
                String readyLine = reader.readLine();
                if (readyLine == null) {
                    throw new IOException("Inference worker exited before sending its ready response");
                }
                JsonObject readyObject = JsonParser.parseString(readyLine).getAsJsonObject();
                if (!readyObject.has("ready") || !readyObject.get("ready").getAsBoolean()) {
                    throw new IOException("Inference worker startup failed: " + readyLine);
                }
                ready.complete(new WorkerStatus(
                        readyObject.get("schemaVersion").getAsInt(),
                        readyObject.get("schemaFingerprint").getAsString(),
                        readyObject.get("device").getAsString(),
                        readyObject.has("episodicMemoryEnabled")
                                && readyObject.get("episodicMemoryEnabled").getAsBoolean(),
                        readyObject.has("episodicMemoryEntries")
                                ? readyObject.get("episodicMemoryEntries").getAsInt() : 0,
                        readyObject.has("episodicMemoryConditioningEnabled")
                                && readyObject.get("episodicMemoryConditioningEnabled").getAsBoolean()
                ));

                while (!closed.get()) {
                    Request first = requests.take();
                    if (first == STOP_REQUEST) {
                        break;
                    }
                    List<Request> batch = new ArrayList<>(MAX_INFERENCE_BATCH_SIZE);
                    batch.add(first);
                    pending.add(first);
                    long batchCollectionStartedNanos = System.nanoTime();
                    long batchDeadlineNanos = batchCollectionStartedNanos + BATCH_COLLECTION_WAIT_NANOS;
                    while (batch.size() < MAX_INFERENCE_BATCH_SIZE) {
                        long remainingNanos = batchDeadlineNanos - System.nanoTime();
                        if (remainingNanos <= 0L) {
                            break;
                        }
                        Request next = requests.poll(remainingNanos, TimeUnit.NANOSECONDS);
                        if (next == null) {
                            break;
                        }
                        if (next == STOP_REQUEST) {
                            requests.offer(STOP_REQUEST);
                            break;
                        }
                        batch.add(next);
                        pending.add(next);
                    }

                    long dequeuedNanos = System.nanoTime();
                    MaidMind.LOGGER.debug(
                            "[UnifiedPolicy] Inference batch dispatched: size={} collectionWaitMs={}",
                            batch.size(),
                            nanosToMillis(dequeuedNanos - batchCollectionStartedNanos)
                    );
                    JsonArray batchRequest = new JsonArray();
                    for (Request request : batch) {
                        batchRequest.add(JsonParser.parseString(request.json()));
                    }
                    long writeStartedNanos = System.nanoTime();
                    writer.write(GSON.toJson(batchRequest));
                    writer.newLine();
                    writer.flush();
                    double writeMillis = nanosToMillis(System.nanoTime() - writeStartedNanos);

                    long responseStartedNanos = System.nanoTime();
                    String responseLine = reader.readLine();
                    double responseWaitMillis = nanosToMillis(
                            System.nanoTime() - responseStartedNanos
                    );
                    if (responseLine == null) {
                        throw new IOException("Inference worker exited while processing a batch");
                    }
                    try {
                        JsonElement responseElement = JsonParser.parseString(responseLine);
                        if (!responseElement.isJsonArray()
                                || responseElement.getAsJsonArray().size() != batch.size()) {
                            throw new IOException("Inference worker returned a batch response with an invalid size");
                        }
                        JsonArray responses = responseElement.getAsJsonArray();
                        for (int index = 0; index < batch.size(); index++) {
                            Request request = batch.get(index);
                            try {
                                long parseStartedNanos = System.nanoTime();
                                InferenceResult parsedResult = parseSequence(
                                        responses.get(index).toString(),
                                        request.schemaVersion(),
                                        request.schemaFingerprint()
                                );
                                double responseParseMillis = nanosToMillis(
                                        System.nanoTime() - parseStartedNanos
                                );
                                InferenceResult inferenceResult = parsedResult.withTransportTimings(
                                        request.requestSerializationMillis(),
                                        nanosToMillis(dequeuedNanos - request.enqueuedNanos()),
                                        writeMillis,
                                        responseWaitMillis,
                                        responseParseMillis
                                );
                                request.result().complete(inferenceResult);
                            } catch (Exception exception) {
                                request.result().completeExceptionally(exception);
                            }
                            pending.remove(request);
                        }
                    } catch (Exception exception) {
                        for (Request request : batch) {
                            request.result().completeExceptionally(exception);
                            pending.remove(request);
                        }
                    }
                }
            }
        } catch (InterruptedException exception) {
            Thread.currentThread().interrupt();
            if (!closed.get()) {
                failPending(pending, exception);
                ready.completeExceptionally(exception);
            }
        } catch (Exception exception) {
            closed.set(true);
            failPending(pending, exception);
            ready.completeExceptionally(exception);
            Request queued;
            while ((queued = requests.poll()) != null) {
                if (queued != STOP_REQUEST && queued.result() != null) {
                    queued.result().completeExceptionally(exception);
                }
            }
        } finally {
            Process runningProcess = process;
            if (runningProcess != null && runningProcess.isAlive()) {
                runningProcess.destroy();
            }
        }
    }

    private static void forwardErrorStream(Process runningProcess) {
        try (BufferedReader errorReader = new BufferedReader(new InputStreamReader(
                runningProcess.getErrorStream(), StandardCharsets.UTF_8
        ))) {
            String line;
            while ((line = errorReader.readLine()) != null) {
                MaidMind.LOGGER.warn("[UnifiedPolicy][Python] {}", line);
            }
        } catch (IOException exception) {
            MaidMind.LOGGER.debug(
                    "[UnifiedPolicy] Python stderr stream closed",
                    exception
            );
        }
    }

    private static InferenceResult parseSequence(
            String responseLine,
            int expectedSchemaVersion,
            String expectedSchemaFingerprint
    ) throws IOException {
        JsonObject response;
        try {
            response = JsonParser.parseString(responseLine).getAsJsonObject();
        } catch (RuntimeException exception) {
            throw new IOException("Inference worker returned malformed JSON", exception);
        }
        if (!response.has("ok") || !response.get("ok").getAsBoolean()) {
            String message = response.has("error")
                    ? response.get("error").getAsString()
                    : "unknown inference worker error";
            throw new IOException("Inference worker rejected observation: " + message);
        }
        if (!response.has("schemaVersion")
                || response.get("schemaVersion").getAsInt() != expectedSchemaVersion
                || !response.has("schemaFingerprint")
                || !response.get("schemaFingerprint").getAsString().equals(expectedSchemaFingerprint)) {
            throw new IOException("Inference response schema does not match the submitted observation");
        }
        JsonElement inferenceTimeElement = response.get("inferenceTimeMs");
        if (inferenceTimeElement == null || !inferenceTimeElement.isJsonPrimitive()
                || !inferenceTimeElement.getAsJsonPrimitive().isNumber()) {
            throw new IOException("Inference response does not contain a numeric inferenceTimeMs");
        }
        double inferenceTimeMs = inferenceTimeElement.getAsDouble();
        if (!Double.isFinite(inferenceTimeMs) || inferenceTimeMs < 0.0) {
            throw new IOException("Inference response contains an invalid inferenceTimeMs");
        }

        JsonElement actionsElement = response.get("actions");
        if (actionsElement == null || !actionsElement.isJsonArray()) {
            throw new IOException("Inference response does not contain an actions array");
        }

        JsonArray actions = actionsElement.getAsJsonArray();
        List<CombatActionSequence.ActionStep> steps = new ArrayList<>(actions.size());
        try {
            for (JsonElement actionElement : actions) {
                JsonObject action = actionElement.getAsJsonObject();
                CombatActionSequence.ActionType actionType =
                        CombatActionSequence.ActionType.valueOf(
                                action.get("actionType").getAsString()
                        );
                steps.add(new CombatActionSequence.ActionStep(
                        actionType,
                        action.get("gridX").getAsInt(),
                        action.get("gridZ").getAsInt(),
                        action.get("targetIndex").getAsInt(),
                        action.get("durationTicks").getAsInt()
                ));
            }
            List<RetrievedMemory> memories = new ArrayList<>();
            JsonElement memoriesElement = response.get("memories");
            if (memoriesElement != null && memoriesElement.isJsonArray()) {
                for (JsonElement memoryElement : memoriesElement.getAsJsonArray()) {
                    JsonObject memory = memoryElement.getAsJsonObject();
                    double similarity = memory.get("similarity").getAsDouble();
                    double reward = memory.get("reward").getAsDouble();
                    if (!Double.isFinite(similarity) || !Double.isFinite(reward)) {
                        throw new IOException("Inference worker returned invalid episodic memory values");
                    }
                    memories.add(new RetrievedMemory(
                            memory.get("index").getAsInt(),
                            similarity,
                            memory.get("maidUuid").getAsString(),
                            memory.get("gameTime").getAsLong(),
                            reward
                    ));
                }
            }
            return new InferenceResult(
                    new CombatActionSequence(steps),
                    inferenceTimeMs,
                    numericOrZero(response, "preparationTimeMs"),
                    numericOrZero(response, "memoryRetrievalTimeMs"),
                    numericOrZero(response, "policyGenerateTimeMs"),
                    numericOrZero(response, "predictTotalTimeMs"),
                    numericOrZero(response, "requestParseMs"),
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    List.copyOf(memories)
            );
        } catch (RuntimeException exception) {
            throw new IOException("Inference worker returned an invalid action sequence", exception);
        }
    }

    private static double numericOrZero(JsonObject object, String key) throws IOException {
        JsonElement element = object.get(key);
        if (element == null || !element.isJsonPrimitive()
                || !element.getAsJsonPrimitive().isNumber()) {
            throw new IOException("Inference worker response does not contain numeric " + key);
        }
        double value = element.getAsDouble();
        if (!Double.isFinite(value) || value < 0.0) {
            throw new IOException("Inference worker response contains invalid " + key);
        }
        return value;
    }

    private static double nanosToMillis(long nanos) {
        return nanos / 1_000_000.0;
    }

    private static void failPending(List<Request> pending, Exception exception) {
        for (Request request : pending) {
            if (request.result() != null) {
                request.result().completeExceptionally(exception);
            }
        }
        pending.clear();
    }

    private static String requireText(String value, String name) {
        if (value == null || value.isBlank()) {
            throw new IllegalArgumentException(name + " must not be blank");
        }
        return value;
    }

    @Override
    public synchronized void close() {
        if (!closed.compareAndSet(false, true)) {
            return;
        }
        requests.offer(STOP_REQUEST);
        Request queued;
        while ((queued = requests.poll()) != null) {
            if (queued != STOP_REQUEST && queued.result() != null) {
                queued.result().completeExceptionally(
                        new IllegalStateException("Inference process was closed")
                );
            }
        }
        Process runningProcess = process;
        if (runningProcess != null && runningProcess.isAlive()) {
            runningProcess.destroy();
        }
        if (workerThread != null) {
            workerThread.interrupt();
        }
    }

    public record WorkerStatus(
            int schemaVersion,
            String schemaFingerprint,
            String device,
            boolean episodicMemoryEnabled,
            int episodicMemoryEntries,
            boolean episodicMemoryConditioningEnabled
    ) {
    }

    public record RetrievedMemory(
            int index,
            double similarity,
            String maidUuid,
            long gameTime,
            double reward
    ) {
    }

    public record InferenceResult(
            CombatActionSequence sequence,
            double inferenceTimeMs,
            double preparationTimeMs,
            double memoryRetrievalTimeMs,
            double policyGenerateTimeMs,
            double predictTotalTimeMs,
            double requestParseTimeMs,
            double requestSerializationTimeMs,
            double queueWaitTimeMs,
            double processWriteTimeMs,
            double responseWaitTimeMs,
            double responseParseTimeMs,
            List<RetrievedMemory> memories
    ) {
        private InferenceResult withTransportTimings(
                double requestSerializationMillis,
                double queueWaitMillis,
                double processWriteMillis,
                double responseWaitMillis,
                double responseParseMillis
        ) {
            return new InferenceResult(
                    sequence,
                    inferenceTimeMs,
                    preparationTimeMs,
                    memoryRetrievalTimeMs,
                    policyGenerateTimeMs,
                    predictTotalTimeMs,
                    requestParseTimeMs,
                    requestSerializationMillis,
                    queueWaitMillis,
                    processWriteMillis,
                    responseWaitMillis,
                    responseParseMillis,
                    memories
            );
        }
    }

    private record Request(
            String json,
            int schemaVersion,
            String schemaFingerprint,
            CompletableFuture<InferenceResult> result,
            long enqueuedNanos,
            double requestSerializationMillis
    ) {
    }
}
