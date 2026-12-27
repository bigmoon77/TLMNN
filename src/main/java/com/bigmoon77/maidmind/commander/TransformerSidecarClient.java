package com.bigmoon77.maidmind.commander;

import com.bigmoon77.maidmind.MaidMind;
import com.bigmoon77.maidmind.config.MaidMindConfig;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import java.io.DataInputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.InvalidPathException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Localhost TCP client for {@code tools/commander/tf_sidecar.py}.
 *
 * <p>The logical server thread only enqueues immutable token tensors and polls
 * completed tickets; all socket I/O, JSON serialization/parsing, and sidecar
 * process management happen on a dedicated daemon I/O thread. Multiple arena
 * observations queued close together are sent in one length-prefixed JSON
 * request and computed as a NumPy batch. If the sidecar is down or does not
 * answer before the configured timeout the owning commander falls back to the
 * Java model or skips its decision without blocking the server tick.</p>
 */
public final class TransformerSidecarClient {
    public static final TransformerSidecarClient INSTANCE = new TransformerSidecarClient();

    private static final int HEADER_BYTES = 4;
    private static final int MAX_PAYLOAD_BYTES = 64 * 1024 * 1024;
    private static final int MAX_BATCH_OBSERVATIONS = 256;
    private static final int CONNECT_TIMEOUT_MS = 250;
    private static final int READ_TIMEOUT_MS = 3000;
    private static final String SIDECAR_RELATIVE_PATH = "tools/commander/tf_sidecar.py";

    public static final class Observation {
        public final float[][] content;
        public final float[][] pos;
        public final int[] types;
        public final boolean[] mask;

        public Observation(float[][] content, float[][] pos, int[] types, boolean[] mask) {
            this.content = content;
            this.pos = pos;
            this.types = types;
            this.mask = mask;
        }
    }

    public static final class Ticket {
        final long id;
        final long submittedNanos = System.nanoTime();
        final Observation observation;
        volatile boolean cancelled;
        volatile boolean done;
        volatile TransformerCommanderModel.Outputs output;
        volatile String error;
        volatile double computeMs;
        volatile int batchSize;
        volatile long completedNanos;

        Ticket(long id, Observation observation) {
            this.id = id;
            this.observation = observation;
        }

        public boolean isDone() { return done; }
        public TransformerCommanderModel.Outputs output() { return output; }
        public String error() { return error; }
        public double computeMs() { return computeMs; }
        public long submittedNanos() { return submittedNanos; }
        public int batchSize() { return batchSize; }
        public void cancel() { cancelled = true; }
    }

    private final LinkedBlockingQueue<Ticket> queue = new LinkedBlockingQueue<>();
    private final AtomicLong nextRequestId = new AtomicLong(1);
    private volatile String host = "127.0.0.1";
    private volatile int port = 47113;
    private boolean ioStarted;
    private Process process;
    private String processKey = "";
    private boolean shutdownHookInstalled;

    private TransformerSidecarClient() {}

    public static boolean sidecarEnabled() {
        try {
            return MaidMindConfig.COMMANDER_SIDECAR_ENABLED.get();
        } catch (RuntimeException e) {
            return false;
        }
    }

    public static String fallbackMode() {
        try {
            String value = MaidMindConfig.COMMANDER_SIDECAR_FALLBACK.get();
            return value != null && value.trim().equalsIgnoreCase("skip") ? "skip" : "java";
        } catch (RuntimeException e) {
            return "java";
        }
    }

    public static int timeoutMs() {
        try {
            return Math.max(10, MaidMindConfig.COMMANDER_SIDECAR_TIMEOUT_MS.get());
        } catch (RuntimeException e) {
            return 1000;
        }
    }

    private static int batchDelayMs() {
        try {
            return Math.max(0, MaidMindConfig.COMMANDER_SIDECAR_BATCH_DELAY_MS.get());
        } catch (RuntimeException e) {
            return 5;
        }
    }

    /**
     * Configures the shared connection target and, when enabled by config,
     * starts the Python sidecar process once. Safe to call from every arena's
     * commander enable path.
     */
    public synchronized void ensureStarted(String weightsFile) {
        String configuredHost = configString("commander_sidecar_host", "127.0.0.1");
        int configuredPort = configInt("commander_sidecar_port", 47113);
        boolean autoStart = configBoolean("commander_sidecar_auto_start", true);
        this.host = configuredHost.isBlank() ? "127.0.0.1" : configuredHost.trim();
        this.port = Math.max(1, Math.min(65535, configuredPort));
        if (!ioStarted) {
            startIoThread();
            ioStarted = true;
        }
        if (!autoStart) {
            MaidMind.LOGGER.info(
                    "[TransformerSidecar] sidecar mode enabled; auto-start disabled, expecting manual sidecar at {}:{}",
                    host, port);
            return;
        }
        String python = configString("commander_sidecar_python", "py");
        String configuredScript = configString("commander_sidecar_script", "");
        Path script = resolveScript(configuredScript);
        if (script == null || !Files.isRegularFile(script)) {
            MaidMind.LOGGER.warn(
                    "[TransformerSidecar] auto-start skipped: sidecar script not found (configured='{}')",
                    configuredScript);
            return;
        }
        Path weightsPath;
        try {
            weightsPath = Path.of(weightsFile).toAbsolutePath().normalize();
        } catch (InvalidPathException e) {
            weightsPath = Path.of(weightsFile).toAbsolutePath();
        }
        String key = python + "|" + script + "|" + weightsPath + "|" + host + "|" + port;
        if (process != null && process.isAlive() && key.equals(processKey)) {
            return;
        }
        if (process != null && process.isAlive()) {
            process.destroyForcibly();
        }
        try {
            Path workingDir = Path.of(System.getProperty("user.dir", ".")).toAbsolutePath().normalize();
            Path logFile = workingDir.resolve("commander_sidecar.log");
            List<String> command = new ArrayList<>();
            command.add(python == null || python.isBlank() ? "py" : python.trim());
            command.add("-u");
            command.add(script.toString());
            command.add("--weights");
            command.add(weightsPath.toString());
            command.add("--host");
            command.add(host);
            command.add("--port");
            command.add(Integer.toString(port));
            ProcessBuilder builder = new ProcessBuilder(command);
            builder.directory(workingDir.toFile());
            builder.redirectErrorStream(true);
            builder.redirectOutput(ProcessBuilder.Redirect.appendTo(logFile.toFile()));
            process = builder.start();
            processKey = key;
            installShutdownHook();
            MaidMind.LOGGER.info(
                    "[TransformerSidecar] auto-started pid={} command={} log={}",
                    process.pid(), command, logFile);
        } catch (Exception e) {
            process = null;
            processKey = "";
            MaidMind.LOGGER.warn("[TransformerSidecar] auto-start failed: {}", e.toString());
        }
    }

    private void installShutdownHook() {
        if (shutdownHookInstalled) return;
        shutdownHookInstalled = true;
        Runtime.getRuntime().addShutdownHook(new Thread(() -> {
            Process current = process;
            if (current != null && current.isAlive()) {
                current.destroy();
            }
        }, "TransformerSidecar-shutdown"));
    }

    public synchronized void stopAutoStartedProcess() {
        if (process != null && process.isAlive()) {
            process.destroy();
        }
        process = null;
        processKey = "";
    }

    public Ticket submit(Observation observation) {
        Ticket ticket = new Ticket(nextRequestId.getAndIncrement(), observation);
        queue.add(ticket);
        return ticket;
    }

    private void startIoThread() {
        Thread thread = new Thread(this::ioLoop, "TransformerSidecar-IO");
        thread.setDaemon(true);
        thread.start();
    }

    private void ioLoop() {
        while (true) {
            try {
                Ticket first = queue.take();
                List<Ticket> batch = new ArrayList<>();
                batch.add(first);
                long delayNanos = TimeUnit.MILLISECONDS.toNanos(batchDelayMs());
                long deadline = System.nanoTime() + delayNanos;
                while (batch.size() < MAX_BATCH_OBSERVATIONS) {
                    long remaining = deadline - System.nanoTime();
                    if (remaining <= 0L) break;
                    Ticket next = queue.poll(remaining, TimeUnit.NANOSECONDS);
                    if (next == null) break;
                    batch.add(next);
                }
                // Drop tickets the server thread already abandoned due to timeout.
                List<Ticket> active = new ArrayList<>(batch.size());
                for (Ticket ticket : batch) {
                    if (!ticket.cancelled) active.add(ticket);
                }
                if (!active.isEmpty()) processBatch(active);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                return;
            } catch (Exception e) {
                MaidMind.LOGGER.warn("[TransformerSidecar] I/O loop error: {}", e.toString());
            }
        }
    }

    private void processBatch(List<Ticket> batch) {
        Socket socket = null;
        try {
            socket = new Socket();
            socket.connect(new InetSocketAddress(host, port), CONNECT_TIMEOUT_MS);
            socket.setTcpNoDelay(true);
            socket.setSoTimeout(READ_TIMEOUT_MS);
            byte[] payload = serializeBatch(batch).getBytes(StandardCharsets.UTF_8);
            if (payload.length > MAX_PAYLOAD_BYTES) {
                throw new IOException("sidecar request payload too large: " + payload.length);
            }
            byte[] header = new byte[HEADER_BYTES];
            header[0] = (byte) ((payload.length >>> 24) & 0xFF);
            header[1] = (byte) ((payload.length >>> 16) & 0xFF);
            header[2] = (byte) ((payload.length >>> 8) & 0xFF);
            header[3] = (byte) (payload.length & 0xFF);
            OutputStream output = socket.getOutputStream();
            output.write(header);
            output.write(payload);
            output.flush();

            DataInputStream input = new DataInputStream(socket.getInputStream());
            int length;
            try {
                length = input.readInt();
            } catch (EOFException e) {
                throw new IOException("sidecar closed connection before response header", e);
            }
            if (length <= 0 || length > MAX_PAYLOAD_BYTES) {
                throw new IOException("invalid sidecar response length " + length);
            }
            byte[] body = new byte[length];
            input.readFully(body);
            parseResponse(batch, new String(body, StandardCharsets.UTF_8));
        } catch (Exception e) {
            String message = e.getClass().getSimpleName() + ": " + e.getMessage();
            long failedAt = System.nanoTime();
            for (Ticket ticket : batch) {
                if (!ticket.cancelled && !ticket.done) {
                    ticket.error = message;
                    ticket.completedNanos = failedAt;
                    ticket.done = true;
                }
            }
        } finally {
            if (socket != null) {
                try {
                    socket.close();
                } catch (IOException ignored) {
                }
            }
        }
    }

    private static String serializeBatch(List<Ticket> batch) {
        StringBuilder sb = new StringBuilder(
                64 + batch.size() * (TransformerCommanderModel.TOKEN_COUNT
                        * (TransformerCommanderModel.CONTENT_DIM * 5
                        + TransformerCommanderModel.POS_DIM * 5) + 256));
        sb.append("{\"id\":").append(batch.get(0).id).append(",\"observations\":[");
        for (int b = 0; b < batch.size(); b++) {
            if (b > 0) sb.append(',');
            Observation observation = batch.get(b).observation;
            sb.append("{\"content\":[");
            appendMatrix(sb, observation.content);
            sb.append("],\"pos\":[");
            appendMatrix(sb, observation.pos);
            sb.append("],\"types\":[");
            for (int i = 0; i < observation.types.length; i++) {
                if (i > 0) sb.append(',');
                sb.append(observation.types[i]);
            }
            sb.append("],\"mask\":[");
            for (int i = 0; i < observation.mask.length; i++) {
                if (i > 0) sb.append(',');
                sb.append(observation.mask[i] ? '1' : '0');
            }
            sb.append("]}");
        }
        sb.append("]}");
        return sb.toString();
    }

    private static void appendMatrix(StringBuilder sb, float[][] matrix) {
        for (int r = 0; r < matrix.length; r++) {
            if (r > 0) sb.append(',');
            sb.append('[');
            float[] row = matrix[r];
            for (int c = 0; c < row.length; c++) {
                if (c > 0) sb.append(',');
                float value = row[c];
                if (value == 0.0f) {
                    sb.append('0');
                } else {
                    sb.append(Float.toString(value));
                }
            }
            sb.append(']');
        }
    }

    private static void parseResponse(List<Ticket> batch, String json) {
        JsonObject root = JsonParser.parseString(json).getAsJsonObject();
        if (root.has("error") && !root.get("error").isJsonNull()) {
            throw new IllegalArgumentException("sidecar error: " + root.get("error").getAsString());
        }
        JsonArray results = root.getAsJsonArray("results");
        if (results == null || results.size() != batch.size()) {
            throw new IllegalArgumentException(
                    "sidecar result count mismatch: expected " + batch.size()
                            + " got " + (results == null ? 0 : results.size()));
        }
        double computeMs = root.has("compute_ms") ? root.get("compute_ms").getAsDouble() : 0.0;
        double perObservationMs = batch.isEmpty() ? 0.0 : computeMs / batch.size();
        long completedAt = System.nanoTime();
        for (int i = 0; i < batch.size(); i++) {
            JsonObject result = results.get(i).getAsJsonObject();
            double[][] role = matrix(result.getAsJsonArray("role_logits"));
            double[][] enemy = matrix(result.getAsJsonArray("enemy_logits"));
            double[][] candidate = matrix(result.getAsJsonArray("candidate_logits"));
            double value = result.has("value") ? result.get("value").getAsDouble() : 0.0;
            Ticket ticket = batch.get(i);
            ticket.output = new TransformerCommanderModel.Outputs(role, enemy, candidate, value);
            ticket.computeMs = perObservationMs;
            ticket.batchSize = batch.size();
            ticket.error = null;
            ticket.completedNanos = completedAt;
            ticket.done = true;
        }
    }

    private static double[][] matrix(JsonArray rows) {
        if (rows == null) throw new IllegalArgumentException("missing output matrix");
        double[][] out = new double[rows.size()][];
        for (int r = 0; r < rows.size(); r++) {
            JsonArray row = rows.get(r).getAsJsonArray();
            double[] values = new double[row.size()];
            for (int c = 0; c < values.length; c++) values[c] = row.get(c).getAsDouble();
            out[r] = values;
        }
        return out;
    }

    private static String configString(String key, String fallback) {
        try {
            String value = switch (key) {
                case "commander_sidecar_host" -> MaidMindConfig.COMMANDER_SIDECAR_HOST.get();
                case "commander_sidecar_python" -> MaidMindConfig.COMMANDER_SIDECAR_PYTHON.get();
                case "commander_sidecar_script" -> MaidMindConfig.COMMANDER_SIDECAR_SCRIPT.get();
                default -> fallback;
            };
            return value == null ? fallback : value;
        } catch (RuntimeException e) {
            return fallback;
        }
    }

    private static int configInt(String key, int fallback) {
        try {
            return switch (key) {
                case "commander_sidecar_port" -> MaidMindConfig.COMMANDER_SIDECAR_PORT.get();
                default -> fallback;
            };
        } catch (RuntimeException e) {
            return fallback;
        }
    }

    private static boolean configBoolean(String key, boolean fallback) {
        try {
            if ("commander_sidecar_auto_start".equals(key)) {
                return MaidMindConfig.COMMANDER_SIDECAR_AUTO_START.get();
            }
            return fallback;
        } catch (RuntimeException e) {
            return fallback;
        }
    }

    private static Path resolveScript(String configured) {
        String value = configured == null ? "" : configured.trim();
        if (!value.isEmpty()) {
            try {
                return Path.of(value).toAbsolutePath().normalize();
            } catch (InvalidPathException e) {
                return null;
            }
        }
        try {
            Path current = Path.of(System.getProperty("user.dir", ".")).toAbsolutePath().normalize();
            for (int depth = 0; current != null && depth < 8; depth++) {
                Path candidate = current.resolve(SIDECAR_RELATIVE_PATH).normalize();
                if (Files.isRegularFile(candidate)) return candidate;
                current = current.getParent();
            }
        } catch (InvalidPathException ignored) {
        }
        return null;
    }

    /** Diagnostic description for logs/commands; does not perform I/O. */
    public String describe() {
        return String.format(Locale.ROOT, "%s:%d", host, port);
    }
}
