package com.bigmoon77.maidmind.commander;

import com.google.gson.Gson;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import java.nio.file.Files;
import java.nio.file.Path;

/**
 * Small command-line harness for the Python/Java numeric parity test. Reads a
 * fixed-input fixture JSON plus transformer weights JSON and writes forward
 * outputs JSON.
 */
public final class TransformerCommanderParityMain {
    private TransformerCommanderParityMain() {}

    public static void main(String[] args) throws Exception {
        if (args.length < 3) {
            throw new IllegalArgumentException("usage: <weights.json> <fixture.json> <output.json>");
        }
        TransformerCommanderModel model = TransformerCommanderModel.load(Path.of(args[0]));
        JsonObject fixture = JsonParser.parseString(Files.readString(Path.of(args[1])))
                .getAsJsonObject();
        JsonArray contentJson = fixture.getAsJsonArray("content");
        JsonArray posJson = fixture.getAsJsonArray("pos");
        JsonArray typesJson = fixture.getAsJsonArray("types");
        JsonArray maskJson = fixture.getAsJsonArray("mask");
        int T = TransformerCommanderModel.TOKEN_COUNT;
        int C = TransformerCommanderModel.CONTENT_DIM;
        int P = TransformerCommanderModel.POS_DIM;
        float[][] content = new float[T][C];
        float[][] pos = new float[T][P];
        int[] types = new int[T];
        boolean[] mask = new boolean[T];
        for (int t = 0; t < T; t++) {
            JsonArray row = contentJson.get(t).getAsJsonArray();
            for (int c = 0; c < C; c++) content[t][c] = row.get(c).getAsFloat();
            JsonArray prow = posJson.get(t).getAsJsonArray();
            for (int p = 0; p < P; p++) pos[t][p] = prow.get(p).getAsFloat();
            types[t] = typesJson.get(t).getAsInt();
            mask[t] = maskJson.get(t).getAsBoolean();
        }
        TransformerCommanderModel.Outputs out = model.forward(content, pos, types, mask);
        JsonObject result = new JsonObject();
        result.add("role_logits", toJson(out.roleLogits));
        result.add("enemy_logits", toJson(out.enemyLogits));
        result.add("candidate_logits", toJson(out.candidateLogits));
        result.addProperty("value", out.value);
        Files.writeString(Path.of(args[2]), new Gson().toJson(result));
    }

    private static JsonArray toJson(double[][] values) {
        JsonArray outer = new JsonArray();
        for (double[] row : values) {
            JsonArray inner = new JsonArray();
            for (double value : row) inner.add(value);
            outer.add(inner);
        }
        return outer;
    }
}
