package com.bigmoon77.maidmind.commander;

import com.google.gson.Gson;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Pure Java inference for the Transformer commander v1. Weights are loaded once
 * as float arrays from the JSON exported by
 * {@code tools/commander/train_transformer_commander.py}; activations are
 * computed in double precision to keep Python/Java parity tight.
 *
 * <p>Token layout (76 tokens): commander 0, maid slots 1..3, enemy slots
 * 4..11, spatial summary 12..27, candidate cells 28..75. See
 * {@code tools/commander/transformer_commander_model.py} for the reference
 * NumPy implementation.</p>
 */
public final class TransformerCommanderModel {
    public static final int TOKEN_COUNT = 76;
    public static final int CONTENT_DIM = 96;
    public static final int POS_DIM = 6;
    public static final int NUM_TYPES = 5;
    public static final int TYPE_COMMANDER = 0;
    public static final int TYPE_MAID = 1;
    public static final int TYPE_ENEMY = 2;
    public static final int TYPE_SPATIAL = 3;
    public static final int TYPE_CANDIDATE = 4;
    public static final int MAX_MAIDS = 3;
    public static final int MAX_ENEMIES = 8;
    public static final int NUM_SPATIAL = 16;
    public static final int MAX_CANDIDATES = 48;
    public static final int COMMANDER_INDEX = 0;
    public static final int MAID_START = 1;
    public static final int ENEMY_START = MAID_START + MAX_MAIDS;
    public static final int SPATIAL_START = ENEMY_START + MAX_ENEMIES;
    public static final int CANDIDATE_START = SPATIAL_START + NUM_SPATIAL;
    public static final int POINTER_NONE_INDEX = MAX_ENEMIES;
    private static final double EPSILON = 1e-5;
    private static final double GELU_CONST = 0.7978845608028654;
    private static final double GELU_COEF = 0.044715;

    public static final class Outputs {
        public final double[][] roleLogits;       // [3][roleCount]
        public final double[][] enemyLogits;      // [3][9]
        public final double[][] candidateLogits;  // [3][48]
        public final double value;

        Outputs(double[][] roleLogits, double[][] enemyLogits,
                double[][] candidateLogits, double value) {
            this.roleLogits = roleLogits;
            this.enemyLogits = enemyLogits;
            this.candidateLogits = candidateLogits;
            this.value = value;
        }
    }

    private static final class Layer {
        float[] ln1g, ln1b, ln2g, ln2b;
        float[][] wqkv, wo, w1, w2;
        float[] bqkv, bo, b1, b2;
    }

    private final int dModel;
    private final int layers;
    private final int heads;
    private final int headDim;
    private final int ffn;
    private final String[] roles;
    private float[][] typeEmbedding;
    private float[][] featureProj;
    private float[] featureBias;
    private float[][] posProj;
    private float[] posBias;
    private Layer[] layerArray;
    private float[] finalLnG, finalLnB;
    private float[][] roleW;
    private float[] roleB;
    private float[][] enemyQueryW, enemyKeyW, candidateQueryW, candidateKeyW;
    private float[] enemyQueryB, enemyKeyB, candidateQueryB, candidateKeyB;
    private float[] enemyNoneW;
    private float enemyNoneB, valueB;
    private float[] valueW;
    private String schema;
    private String weightsFile;

    private TransformerCommanderModel(int dModel, int layers, int heads, int ffn,
                                      String[] roles) {
        this.dModel = dModel;
        this.layers = layers;
        this.heads = heads;
        this.headDim = dModel / heads;
        this.ffn = ffn;
        this.roles = roles;
    }

    public String[] roles() { return roles; }
    public String schema() { return schema; }
    public int dModel() { return dModel; }
    public int layers() { return layers; }
    public int heads() { return heads; }
    public int ffn() { return ffn; }
    public String weightsFile() { return weightsFile; }

    public static TransformerCommanderModel load(Path path) {
        try {
            JsonObject root = new Gson().fromJson(Files.readString(path), JsonObject.class);
            if (root == null) throw new IllegalStateException("empty weights file");
            String schema = root.has("schema") ? root.get("schema").getAsString() : "";
            if (!"commander_transformer_v1".equals(schema)) {
                throw new IllegalStateException("unsupported schema " + schema);
            }
            JsonObject arch = root.getAsJsonObject("architecture");
            int dModel = arch.get("d_model").getAsInt();
            int layers = arch.get("layers").getAsInt();
            int heads = arch.get("heads").getAsInt();
            int ffn = arch.get("ffn").getAsInt();
            int roleCount = arch.get("role_count").getAsInt();
            if (dModel % heads != 0) throw new IllegalStateException("d_model not divisible by heads");
            JsonArray rolesArray = root.getAsJsonArray("roles");
            String[] roles = new String[rolesArray.size()];
            for (int i = 0; i < roles.length; i++) roles[i] = rolesArray.get(i).getAsString();
            if (roles.length != roleCount) throw new IllegalStateException("role count mismatch");
            JsonObject weights = root.getAsJsonObject("weights");
            TransformerCommanderModel model = new TransformerCommanderModel(
                    dModel, layers, heads, ffn, roles);
            model.schema = schema;
            model.weightsFile = path.toString();
            model.typeEmbedding = matrix(weights, "type_embedding", NUM_TYPES, dModel);
            model.featureProj = matrix(weights, "feature_proj", CONTENT_DIM, dModel);
            model.featureBias = vector(weights, "feature_bias", dModel);
            model.posProj = matrix(weights, "pos_proj", POS_DIM, dModel);
            model.posBias = vector(weights, "pos_bias", dModel);
            model.layerArray = new Layer[layers];
            for (int l = 0; l < layers; l++) {
                String p = "l" + l + ".";
                Layer layer = new Layer();
                layer.ln1g = vector(weights, p + "ln1_g", dModel);
                layer.ln1b = vector(weights, p + "ln1_b", dModel);
                layer.wqkv = matrix(weights, p + "wqkv", dModel, 3 * dModel);
                layer.bqkv = vector(weights, p + "bqkv", 3 * dModel);
                layer.wo = matrix(weights, p + "wo", dModel, dModel);
                layer.bo = vector(weights, p + "bo", dModel);
                layer.ln2g = vector(weights, p + "ln2_g", dModel);
                layer.ln2b = vector(weights, p + "ln2_b", dModel);
                layer.w1 = matrix(weights, p + "w1", dModel, ffn);
                layer.b1 = vector(weights, p + "b1", ffn);
                layer.w2 = matrix(weights, p + "w2", ffn, dModel);
                layer.b2 = vector(weights, p + "b2", dModel);
                model.layerArray[l] = layer;
            }
            model.finalLnG = vector(weights, "final_ln_g", dModel);
            model.finalLnB = vector(weights, "final_ln_b", dModel);
            model.roleW = matrix(weights, "role_w", dModel, roleCount);
            model.roleB = vector(weights, "role_b", roleCount);
            model.enemyQueryW = matrix(weights, "enemy_query_w", dModel, dModel);
            model.enemyQueryB = vector(weights, "enemy_query_b", dModel);
            model.enemyKeyW = matrix(weights, "enemy_key_w", dModel, dModel);
            model.enemyKeyB = vector(weights, "enemy_key_b", dModel);
            model.enemyNoneW = vector(weights, "enemy_none_w", dModel);
            model.enemyNoneB = scalar(weights, "enemy_none_b");
            model.candidateQueryW = matrix(weights, "candidate_query_w", dModel, dModel);
            model.candidateQueryB = vector(weights, "candidate_query_b", dModel);
            model.candidateKeyW = matrix(weights, "candidate_key_w", dModel, dModel);
            model.candidateKeyB = vector(weights, "candidate_key_b", dModel);
            model.valueW = vector(weights, "value_w", dModel);
            model.valueB = scalar(weights, "value_b");
            return model;
        } catch (Exception e) {
            throw new IllegalStateException("failed to load transformer weights " + path + ": "
                    + e.getMessage(), e);
        }
    }

    private static float[][] matrix(JsonObject weights, String name, int rows, int cols) {
        JsonArray arr = weights.getAsJsonArray(name);
        if (arr == null || arr.size() != rows) {
            throw new IllegalStateException("weight " + name + " row mismatch");
        }
        float[][] out = new float[rows][cols];
        for (int i = 0; i < rows; i++) {
            JsonArray row = arr.get(i).getAsJsonArray();
            if (row.size() != cols) {
                throw new IllegalStateException("weight " + name + " col mismatch");
            }
            for (int j = 0; j < cols; j++) out[i][j] = row.get(j).getAsFloat();
        }
        return out;
    }

    private static float[] vector(JsonObject weights, String name, int size) {
        JsonArray arr = weights.getAsJsonArray(name);
        if (arr == null || arr.size() != size) {
            throw new IllegalStateException("weight " + name + " size mismatch");
        }
        float[] out = new float[size];
        for (int i = 0; i < size; i++) out[i] = arr.get(i).getAsFloat();
        return out;
    }

    private static float scalar(JsonObject weights, String name) {
        JsonArray arr = weights.getAsJsonArray(name);
        if (arr == null || arr.size() != 1) {
            throw new IllegalStateException("weight " + name + " scalar mismatch");
        }
        return arr.get(0).getAsFloat();
    }

    // ------------------------------------------------------------ forward
    public Outputs forward(float[][] content, float[][] pos, int[] tokenTypes,
                           boolean[] tokenMask) {
        int T = TOKEN_COUNT;
        int D = dModel;
        double[][] x = new double[T][D];
        for (int t = 0; t < T; t++) {
            double[] row = x[t];
            float[] c = content[t];
            for (int i = 0; i < CONTENT_DIM; i++) {
                double v = c[i];
                if (v == 0.0) continue;
                float[] prow = featureProj[i];
                for (int j = 0; j < D; j++) row[j] += v * prow[j];
            }
            float[] pr = pos[t];
            for (int i = 0; i < POS_DIM; i++) {
                double v = pr[i];
                if (v == 0.0) continue;
                float[] prow = posProj[i];
                for (int j = 0; j < D; j++) row[j] += v * prow[j];
            }
            float[] te = typeEmbedding[tokenTypes[t]];
            for (int j = 0; j < D; j++) {
                row[j] += featureBias[j] + posBias[j] + te[j];
            }
        }
        double scale = 1.0 / Math.sqrt(headDim);
        for (int l = 0; l < layers; l++) {
            Layer layer = layerArray[l];
            double[][] ln1 = new double[T][D];
            for (int t = 0; t < T; t++) ln1[t] = layerNorm(x[t], layer.ln1g, layer.ln1b);
            double[][] qkv = new double[T][3 * D];
            for (int t = 0; t < T; t++) {
                linearInto(ln1[t], layer.wqkv, layer.bqkv, qkv[t]);
            }
            double[][][] q = new double[heads][T][headDim];
            double[][][] k = new double[heads][T][headDim];
            double[][][] v = new double[heads][T][headDim];
            for (int t = 0; t < T; t++) {
                for (int h = 0; h < heads; h++) {
                    for (int d = 0; d < headDim; d++) {
                        int idx = h * headDim + d;
                        q[h][t][d] = qkv[t][idx];
                        k[h][t][d] = qkv[t][D + idx];
                        v[h][t][d] = qkv[t][2 * D + idx];
                    }
                }
            }
            double[][] ctx = new double[T][D];
            double[] scores = new double[T];
            for (int h = 0; h < heads; h++) {
                for (int t = 0; t < T; t++) {
                    double maxScore = Double.NEGATIVE_INFINITY;
                    for (int s = 0; s < T; s++) {
                        double dot = 0.0;
                        double[] qt = q[h][t];
                        double[] ks = k[h][s];
                        for (int d = 0; d < headDim; d++) dot += qt[d] * ks[d];
                        double score = tokenMask[s] ? dot * scale : -1.0e9;
                        scores[s] = score;
                        if (score > maxScore) maxScore = score;
                    }
                    double sumExp = 0.0;
                    double[] weights = new double[T];
                    for (int s = 0; s < T; s++) {
                        double e = Math.exp(scores[s] - maxScore);
                        weights[s] = e;
                        sumExp += e;
                    }
                    if (sumExp <= 0.0) sumExp = 1.0;
                    double[] out = new double[headDim];
                    for (int s = 0; s < T; s++) {
                        double w = weights[s] / sumExp;
                        if (w == 0.0) continue;
                        double[] vs = v[h][s];
                        for (int d = 0; d < headDim; d++) out[d] += w * vs[d];
                    }
                    for (int d = 0; d < headDim; d++) {
                        ctx[t][h * headDim + d] = out[d];
                    }
                }
            }
            double[][] outProj = new double[T][D];
            for (int t = 0; t < T; t++) linearInto(ctx[t], layer.wo, layer.bo, outProj[t]);
            double[][] mid = new double[T][D];
            for (int t = 0; t < T; t++) {
                for (int j = 0; j < D; j++) mid[t][j] = x[t][j] + outProj[t][j];
            }
            double[][] ln2 = new double[T][D];
            for (int t = 0; t < T; t++) ln2[t] = layerNorm(mid[t], layer.ln2g, layer.ln2b);
            double[][] ffPre = new double[T][ffn];
            for (int t = 0; t < T; t++) linearInto(ln2[t], layer.w1, layer.b1, ffPre[t]);
            double[][] ffAct = new double[T][ffn];
            for (int t = 0; t < T; t++) {
                for (int j = 0; j < ffn; j++) {
                    double value = ffPre[t][j];
                    double inner = GELU_CONST * (value + GELU_COEF * value * value * value);
                    ffAct[t][j] = 0.5 * value * (1.0 + Math.tanh(inner));
                }
            }
            double[][] ffOut = new double[T][D];
            for (int t = 0; t < T; t++) linearInto(ffAct[t], layer.w2, layer.b2, ffOut[t]);
            for (int t = 0; t < T; t++) {
                for (int j = 0; j < D; j++) x[t][j] = mid[t][j] + ffOut[t][j];
            }
        }
        double[][] h = new double[T][D];
        for (int t = 0; t < T; t++) h[t] = layerNorm(x[t], finalLnG, finalLnB);

        double[][] roleLogits = new double[MAX_MAIDS][roles.length];
        double[][] enemyLogits = new double[MAX_MAIDS][MAX_ENEMIES + 1];
        double[][] candidateLogits = new double[MAX_MAIDS][MAX_CANDIDATES];
        double[][] hm = new double[MAX_MAIDS][D];
        for (int m = 0; m < MAX_MAIDS; m++) hm[m] = h[MAID_START + m];
        double[][] eq = new double[MAX_MAIDS][D];
        double[][] ek = new double[MAX_ENEMIES][D];
        for (int m = 0; m < MAX_MAIDS; m++) {
            linearInto(hm[m], roleW, roleB, roleLogits[m]);
            linearInto(hm[m], enemyQueryW, enemyQueryB, eq[m]);
        }
        for (int j = 0; j < MAX_ENEMIES; j++) {
            linearInto(h[ENEMY_START + j], enemyKeyW, enemyKeyB, ek[j]);
        }
        double invSqrtD = 1.0 / Math.sqrt(D);
        for (int m = 0; m < MAX_MAIDS; m++) {
            for (int j = 0; j < MAX_ENEMIES; j++) {
                double dot = 0.0;
                for (int d = 0; d < D; d++) dot += eq[m][d] * ek[j][d];
                enemyLogits[m][j] = tokenMask[ENEMY_START + j] ? dot * invSqrtD : -1.0e9;
            }
            double none = enemyNoneB;
            for (int d = 0; d < D; d++) none += hm[m][d] * enemyNoneW[d];
            enemyLogits[m][MAX_ENEMIES] = none;
        }
        double[][] cq = new double[MAX_MAIDS][D];
        double[][] ck = new double[MAX_CANDIDATES][D];
        for (int m = 0; m < MAX_MAIDS; m++) {
            linearInto(hm[m], candidateQueryW, candidateQueryB, cq[m]);
        }
        for (int k = 0; k < MAX_CANDIDATES; k++) {
            linearInto(h[CANDIDATE_START + k], candidateKeyW, candidateKeyB, ck[k]);
        }
        for (int m = 0; m < MAX_MAIDS; m++) {
            for (int k = 0; k < MAX_CANDIDATES; k++) {
                double dot = 0.0;
                for (int d = 0; d < D; d++) dot += cq[m][d] * ck[k][d];
                candidateLogits[m][k] = tokenMask[CANDIDATE_START + k] ? dot * invSqrtD : -1.0e9;
            }
        }
        double value = valueB;
        for (int d = 0; d < D; d++) value += h[COMMANDER_INDEX][d] * valueW[d];
        return new Outputs(roleLogits, enemyLogits, candidateLogits, value);
    }

    private static double[] layerNorm(double[] x, float[] gamma, float[] beta) {
        int D = x.length;
        double mean = 0.0;
        for (int i = 0; i < D; i++) mean += x[i];
        mean /= D;
        double var = 0.0;
        for (int i = 0; i < D; i++) {
            double diff = x[i] - mean;
            var += diff * diff;
        }
        var /= D;
        double inv = 1.0 / Math.sqrt(var + EPSILON);
        double[] out = new double[D];
        for (int i = 0; i < D; i++) {
            out[i] = (x[i] - mean) * inv * gamma[i] + beta[i];
        }
        return out;
    }

    private static void linearInto(double[] in, float[][] weight, float[] bias, double[] out) {
        int cols = bias.length;
        for (int j = 0; j < cols; j++) out[j] = bias[j];
        int rows = in.length;
        for (int i = 0; i < rows; i++) {
            double v = in[i];
            if (v == 0.0) continue;
            float[] wrow = weight[i];
            for (int j = 0; j < cols; j++) out[j] += v * wrow[j];
        }
    }
}
