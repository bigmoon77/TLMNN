package com.bigmoon77.maidmind.config;

import net.minecraftforge.common.ForgeConfigSpec;
import net.minecraftforge.fml.ModLoadingContext;
import net.minecraftforge.fml.config.ModConfig;

/**
 * Server-side runtime and data-collection settings for combat experiments.
 */
public final class MaidMindConfig {
    private static final ForgeConfigSpec.Builder BUILDER = new ForgeConfigSpec.Builder();

    public static final ForgeConfigSpec.BooleanValue ENABLE_INITIAL_COMBAT_POLICY =
            BUILDER.comment(
                            "Enables the legacy single-action heuristic baseline.",
                            "This is retained for diagnostics and is not the unified neural policy."
                    )
                    .define("enable_initial_combat_policy", false);

    public static final ForgeConfigSpec.BooleanValue ENABLE_TLM_SEQUENCE_DEMONSTRATIONS =
            BUILDER.comment(
                            "Records optional Touhou Little Maid melee path/attack demonstrations for unified-policy training.",
                            "This only records labels; it does not replace or split the deployed neural policy."
                    )
                    .define("enable_tlm_sequence_demonstrations", false);

    public static final ForgeConfigSpec.BooleanValue ENABLE_UNIFIED_COMBAT_POLICY =
            BUILDER.comment(
                            "Starts the unified Python neural policy used by maids assigned to the dedicated reinforcement-combat task.",
                            "The unified model generates and executes complete movement-and-combat sequences."
                    )
                    .define("enable_unified_combat_policy", false);

    public static final ForgeConfigSpec.IntValue UNIFIED_POLICY_INFERENCE_INTERVAL_TICKS =
            BUILDER.comment(
                            "Ticks between inference requests per eligible maid; 5 ticks equals 4 Hz.",
                            "Lower values increase responsiveness and CPU/GPU load."
                    )
                    .defineInRange("unified_policy_inference_interval_ticks", 5, 1, 20);

    public static final ForgeConfigSpec.ConfigValue<String> UNIFIED_POLICY_PYTHON =
            BUILDER.comment("Python executable used by the unified policy worker.")
                    .define("unified_policy_python", "python");

    public static final ForgeConfigSpec.ConfigValue<String> UNIFIED_POLICY_WORKER_SCRIPT =
            BUILDER.comment("Absolute path to tools/training/inference_worker.py.")
                    .define("unified_policy_worker_script", "");

    public static final ForgeConfigSpec.ConfigValue<String> UNIFIED_POLICY_CHECKPOINT =
            BUILDER.comment("Absolute path to the trained unified combat policy checkpoint.")
                    .define("unified_policy_checkpoint", "");

    public static final ForgeConfigSpec.ConfigValue<String> UNIFIED_POLICY_EPISODIC_QUERY_CHECKPOINT =
            BUILDER.comment("Optional current-observation episodic-memory query encoder checkpoint.")
                    .define("unified_policy_episodic_query_checkpoint", "");

    public static final ForgeConfigSpec.ConfigValue<String> UNIFIED_POLICY_EPISODIC_MEMORY =
            BUILDER.comment("Optional episodic-memory latent bank paired with the query encoder checkpoint.")
                    .define("unified_policy_episodic_memory", "");

    public static final ForgeConfigSpec.ConfigValue<String> UNIFIED_POLICY_DEVICE =
            BUILDER.comment("Inference device: auto, cpu, or cuda.")
                    .define("unified_policy_device", "auto");

    public static final ForgeConfigSpec.IntValue LEARNING_CONTINUOUS_SAMPLE_THRESHOLD =
            BUILDER.comment(
                            "Number of newly recorded sequences required before continuous training starts.",
                            "Training runs in a background process and does not block the server thread."
                    )
                    .defineInRange("learning_continuous_sample_threshold", 64, 2, 4096);

    public static final ForgeConfigSpec.IntValue LEARNING_TRAINING_EPOCHS =
            BUILDER.comment("REINFORCE update epochs per training run.")
                    .defineInRange("learning_training_epochs", 4, 1, 32);

    public static final ForgeConfigSpec.IntValue LEARNING_TRAINING_BATCH_SIZE =
            BUILDER.comment(
                            "Sequence experience batch size for reinforcement updates.",
                            "A larger batch reduces optimizer steps per epoch but uses more GPU memory."
                    )
                    .defineInRange("learning_training_batch_size", 32, 1, 256);

    public static final ForgeConfigSpec.IntValue LEARNING_EPISODIC_MEMORY_EPOCHS =
            BUILDER.comment(
                            "Training epochs for the periodically rebuilt current-observation episodic-memory encoder.",
                            "The encoder is trained from the accumulated experience snapshot and evaluated before its candidate artifacts are retained."
                    )
                    .defineInRange("learning_episodic_memory_epochs", 40, 1, 100);

    public static final ForgeConfigSpec SPEC = BUILDER.build();

    private MaidMindConfig() {
    }

    public static void register() {
        ModLoadingContext.get().registerConfig(ModConfig.Type.SERVER, SPEC);
    }
}
