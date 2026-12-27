package com.bigmoon77.maidmind.config;

import com.bigmoon77.maidmind.integration.tlm.UnifiedPolicyPaths;
import net.minecraftforge.common.ForgeConfigSpec;
import net.minecraftforge.fml.ModLoadingContext;
import net.minecraftforge.fml.config.ModConfig;

/**
 * Server-side runtime, reward, and data-collection settings for combat experiments.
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
                            "This only records labels; it does not replace or split the deployed neural policy.",
                            "Demonstrations are collected automatically while the first checkpoint is being bootstrapped."
                    )
                    .define("enable_tlm_sequence_demonstrations", false);

    public static final ForgeConfigSpec.BooleanValue ENABLE_UNIFIED_COMBAT_POLICY =
            BUILDER.comment(
                            "Starts the unified Python neural policy used by maids assigned to the dedicated reinforcement-combat task.",
                            "The unified model generates and executes complete movement-and-combat sequences."
                    )
                    .define("enable_unified_combat_policy", true);

    public static final ForgeConfigSpec.IntValue UNIFIED_POLICY_INFERENCE_INTERVAL_TICKS =
            BUILDER.comment(
                            "Ticks between inference requests per eligible maid; 5 ticks equals 4 Hz.",
                            "Lower values increase responsiveness and CPU/GPU load."
                    )
                    .defineInRange("unified_policy_inference_interval_ticks", 5, 1, 20);

    public static final ForgeConfigSpec.IntValue UNIFIED_POLICY_OWNER_RANGE_SAFETY_CHUNKS =
            BUILDER.comment(
                            "Additional chunk margin subtracted from the smaller server view/simulation distance for NN movement.",
                            "The owner-centered movement leash applies in every learning mode."
                    )
                    .defineInRange("unified_policy_owner_range_safety_chunks", 3, 1, 8);

    public static final ForgeConfigSpec.DoubleValue NOISY_COMBAT_LOGIT_NOISE_SCALE =
            BUILDER.comment(
                            "Gaussian noise standard deviation added to valid policy logits for the noisy reinforcement-combat task.",
                            "Zero disables perturbation; larger values cause more aggressive action mutations."
                    )
                    .defineInRange("noisy_combat_logit_noise_scale", 1.0, 0.0, 10.0);

    public static final ForgeConfigSpec.ConfigValue<String> UNIFIED_POLICY_PYTHON =
            BUILDER.comment("Python executable used by the unified policy worker.")
                    .define("unified_policy_python", "py");

    public static final ForgeConfigSpec.ConfigValue<String> UNIFIED_POLICY_WORKER_SCRIPT =
            BUILDER.comment(
                            "Absolute path to the repository's tools/training/inference_worker.py.",
                            "The training scripts are resolved relative to this file: ../dataset/prepare_sequence_dataset.py and sibling training scripts.",
                            "This path must point to an existing file; relative paths are rejected."
                    )
                    .define("unified_policy_worker_script", UnifiedPolicyPaths.discoverWorkerScript());

    public static final ForgeConfigSpec.ConfigValue<String> UNIFIED_POLICY_CHECKPOINT =
            BUILDER.comment(
                            "World-specific unified combat policy checkpoint. Leave empty to use the current world's schema-versioned maidmind/unified_combat_policy_vN.pt automatically.",
                            "The file is created by the first successful bootstrap training run when it does not exist.",
                            "Relative paths and directory paths are rejected."
                    )
                    .define("unified_policy_checkpoint", "");

    public static final ForgeConfigSpec.ConfigValue<String> UNIFIED_POLICY_EPISODIC_QUERY_CHECKPOINT =
            BUILDER.comment("Current-observation episodic-memory query checkpoint paired with the memory bank. Required by memory-conditioned policy checkpoints.")
                    .define("unified_policy_episodic_query_checkpoint", "");

    public static final ForgeConfigSpec.ConfigValue<String> UNIFIED_POLICY_EPISODIC_MEMORY =
            BUILDER.comment("Episodic-memory latent bank paired with the query encoder checkpoint. Both memory paths must match the policy fine-tuning artifacts.")
                    .define("unified_policy_episodic_memory", "");

    public static final ForgeConfigSpec.ConfigValue<String> UNIFIED_POLICY_DEVICE =
            BUILDER.comment("Inference device: auto, cpu, or cuda.")
                    .define("unified_policy_device", "auto");

    public static final ForgeConfigSpec.DoubleValue REWARD_DAMAGE_DEALT_WEIGHT =
            BUILDER.comment("Reward multiplier for each point of damage dealt by a maid.")
                    .defineInRange("reward_damage_dealt_weight", 1.0, -1000.0, 1000.0);

    public static final ForgeConfigSpec.DoubleValue REWARD_DAMAGE_RECEIVED_WEIGHT =
            BUILDER.comment("Reward multiplier for each point of damage received by a maid. Negative values penalize damage.")
                    .defineInRange("reward_damage_received_weight", -1.0, -1000.0, 1000.0);

    public static final ForgeConfigSpec.DoubleValue REWARD_DEFEAT_BONUS =
            BUILDER.comment("One-time reward when a maid defeats a living entity.")
                    .defineInRange("reward_defeat_bonus", 5.0, -1000.0, 1000.0);

    public static final ForgeConfigSpec.DoubleValue REWARD_DEATH_PENALTY =
            BUILDER.comment("One-time reward when a maid dies. Use a negative value for a penalty.")
                    .defineInRange("reward_death_penalty", -10.0, -1000.0, 1000.0);

    public static final ForgeConfigSpec.DoubleValue REWARD_SURVIVAL_PER_SECOND =
            BUILDER.comment("Reward added for each second a maid remains alive.")
                    .defineInRange("reward_survival_per_second", 0.01, -1000.0, 1000.0);

    public static final ForgeConfigSpec.DoubleValue REWARD_OWNER_DISTANCE_START =
            BUILDER.comment(
                            "Owner distance in blocks at which the per-second follow penalty starts.",
                            "The penalty is suspended while a hostile entity is nearby."
                    )
                    .defineInRange("reward_owner_distance_start", 8.0, 0.0, 256.0);

    public static final ForgeConfigSpec.DoubleValue REWARD_OWNER_DISTANCE_WEIGHT =
            BUILDER.comment("Base weight for the exponential owner-distance penalty per second.")
                    .defineInRange("reward_owner_distance_weight", 0.05, 0.0, 1000.0);

    public static final ForgeConfigSpec.DoubleValue REWARD_OWNER_DISTANCE_EXPONENT =
            BUILDER.comment("Exponential growth rate for each block beyond the owner-distance threshold.")
                    .defineInRange("reward_owner_distance_exponent", 0.2, 0.0, 2.0);

    public static final ForgeConfigSpec.DoubleValue REWARD_OWNER_DISTANCE_MAX_PER_SECOND =
            BUILDER.comment("Maximum owner-distance penalty magnitude applied per second.")
                    .defineInRange("reward_owner_distance_max_per_second", 2.0, 0.0, 1000.0);

    public static final ForgeConfigSpec.DoubleValue REWARD_SHIELD_BLOCK_BONUS =
            BUILDER.comment("One-time reward for each successful shield block.")
                    .defineInRange("reward_shield_block_bonus", 1.0, -1000.0, 1000.0);

    public static final ForgeConfigSpec.DoubleValue REWARD_SHIELD_DURABILITY_PENALTY =
            BUILDER.comment("Reward adjustment for each shield durability point consumed by a successful block. Negative values discourage unnecessary wear.")
                    .defineInRange("reward_shield_durability_penalty", -0.02, -1000.0, 1000.0);

    public static final ForgeConfigSpec.DoubleValue REWARD_SHIELD_BLOCKED_DAMAGE_WEIGHT =
            BUILDER.comment("Additional reward multiplier per point of damage prevented by a shield.")
                    .defineInRange("reward_shield_blocked_damage_weight", 0.1, -1000.0, 1000.0);

    public static final ForgeConfigSpec.DoubleValue REWARD_ARROW_CONSUMED_PENALTY =
            BUILDER.comment("Reward adjustment for each arrow consumed during a combat sequence. Negative values discourage waste.")
                    .defineInRange("reward_arrow_consumed_penalty", -0.05, -1000.0, 1000.0);

    public static final ForgeConfigSpec.DoubleValue REWARD_FIREWORK_CONSUMED_PENALTY =
            BUILDER.comment("Reward adjustment for each firework rocket consumed during a combat sequence. Negative values discourage waste.")
                    .defineInRange("reward_firework_consumed_penalty", -0.10, -1000.0, 1000.0);

    public static final ForgeConfigSpec.DoubleValue REWARD_MOVE_ACTION_PENALTY =
            BUILDER.comment(
                            "Reward adjustment for each explicit MOVE_TO_CELL action in a completed combat sequence. Negative values discourage unnecessary repositioning.",
                            "This does not penalize movement used by ATTACK_TARGET to approach an enemy."
                    )
                    .defineInRange("reward_move_action_penalty", -0.005, -1000.0, 1000.0);

    public static final ForgeConfigSpec.DoubleValue REWARD_NO_ATTACK_WITH_HOSTILE_PENALTY =
            BUILDER.comment(
                            "Reward adjustment for completing a sequence without ATTACK_TARGET while at least one hostile is observed.",
                            "Negative values discourage idle, wait-only, and movement-only sequences during combat."
                    )
                    .defineInRange("reward_no_attack_with_hostile_penalty", -0.25, -1000.0, 0.0);

    public static final ForgeConfigSpec.DoubleValue REWARD_MOVE_MIN_PROGRESS_PER_SECOND =
            BUILDER.comment(
                            "Minimum horizontal reduction in waypoint distance expected per second while executing MOVE_TO_CELL.",
                            "A negative reward is applied when progress is below this threshold."
                    )
                    .defineInRange("reward_move_min_progress_per_second", 0.25, 0.0, 10.0);

    public static final ForgeConfigSpec.DoubleValue REWARD_MOVE_NO_PROGRESS_PENALTY_PER_SECOND =
            BUILDER.comment("Reward adjustment applied once per second when MOVE_TO_CELL makes insufficient progress.")
                    .defineInRange("reward_move_no_progress_penalty_per_second", -0.05, -1000.0, 0.0);

    public static final ForgeConfigSpec.DoubleValue REWARD_MOVE_RECOVERY_BONUS =
            BUILDER.comment(
                            "Reward bonus when a maid reaches a safe detour after a stalled MOVE_TO_CELL waypoint.",
                            "This is awarded once per successful detour, not for merely attempting recovery."
                    )
                    .defineInRange("reward_move_recovery_bonus", 0.05, 0.0, 1000.0);

    public static final ForgeConfigSpec.IntValue COMBAT_COVER_MAX_HOSTILES =
            BUILDER.comment(
                            "Maximum number of nearest hostile entities sampled for per-cell block line-of-sight exposure.",
                            "Each selected hostile is within combat_cover_hostile_radius blocks."
                    )
                    .defineInRange("combat_cover_max_hostiles", 4, 1, 8);

    public static final ForgeConfigSpec.DoubleValue COMBAT_COVER_HOSTILE_RADIUS =
            BUILDER.comment("Maximum distance in blocks for hostile line-of-sight cover sampling.")
                    .defineInRange("combat_cover_hostile_radius", 32.0, 8.0, 64.0);

    public static final ForgeConfigSpec.BooleanValue REWARD_BREAK_CONTACT_ENABLED =
            BUILDER.comment("Enables conditional sequence-level reward for reducing hostile exposure and disengaging at low health.")
                    .define("reward_break_contact_enabled", true);

    public static final ForgeConfigSpec.DoubleValue REWARD_BREAK_CONTACT_LOW_HEALTH_RATIO =
            BUILDER.comment("Break-contact trigger when maid health ratio is at or below this value.")
                    .defineInRange("reward_break_contact_low_health_ratio", 0.35, 0.01, 1.0);

    public static final ForgeConfigSpec.DoubleValue REWARD_BREAK_CONTACT_DAMAGE_THRESHOLD =
            BUILDER.comment("Break-contact trigger when damage received during the active sequence reaches this amount.")
                    .defineInRange("reward_break_contact_damage_threshold", 2.0, 0.0, 1000.0);

    public static final ForgeConfigSpec.DoubleValue REWARD_BREAK_CONTACT_DISTANCE =
            BUILDER.comment("Maximum hostile separation distance credited by the break-contact potential, in blocks.")
                    .defineInRange("reward_break_contact_distance", 8.0, 1.0, 32.0);

    public static final ForgeConfigSpec.DoubleValue REWARD_BREAK_CONTACT_EXPOSURE_WEIGHT =
            BUILDER.comment("Reward weight for reducing the fraction of sampled hostiles with block line of sight.")
                    .defineInRange("reward_break_contact_exposure_weight", 0.25, -10.0, 10.0);

    public static final ForgeConfigSpec.DoubleValue REWARD_BREAK_CONTACT_DISTANCE_WEIGHT =
            BUILDER.comment("Reward weight for increasing distance from the nearest hostile, normalized by the disengagement distance.")
                    .defineInRange("reward_break_contact_distance_weight", 0.25, -10.0, 10.0);

    public static final ForgeConfigSpec.DoubleValue REWARD_BREAK_CONTACT_MAX_ABS =
            BUILDER.comment("Maximum absolute break-contact reward added to one completed sequence.")
                    .defineInRange("reward_break_contact_max_abs", 0.5, 0.0, 10.0);

    public static final ForgeConfigSpec.DoubleValue REWARD_FORMATION_OWNER_TARGET_DISTANCE =
            BUILDER.comment("Owner distance in blocks at which the owner-follow formation reward stops increasing.")
                    .defineInRange("reward_formation_owner_target_distance", 6.0, 0.0, 64.0);

    public static final ForgeConfigSpec.DoubleValue REWARD_FORMATION_OWNER_WEIGHT =
            BUILDER.comment("Owner-follow formation reward per block of progress.")
                    .defineInRange("reward_formation_owner_weight", 0.05, -1000.0, 1000.0);

    public static final ForgeConfigSpec.DoubleValue REWARD_FORMATION_OWNER_MAX_ABS =
            BUILDER.comment("Maximum absolute owner-follow formation reward per completed sequence.")
                    .defineInRange("reward_formation_owner_max_abs", 0.5, 0.0, 1000.0);

    public static final ForgeConfigSpec.DoubleValue REWARD_FORMATION_ALLY_TARGET_DISTANCE =
            BUILDER.comment("Nearest allied-maid distance in blocks at which the cohesion reward stops increasing.")
                    .defineInRange("reward_formation_ally_target_distance", 4.0, 0.0, 64.0);

    public static final ForgeConfigSpec.DoubleValue REWARD_FORMATION_ALLY_WEIGHT =
            BUILDER.comment("Ally-cohesion reward per block of progress.")
                    .defineInRange("reward_formation_ally_weight", 0.025, -1000.0, 1000.0);

    public static final ForgeConfigSpec.DoubleValue REWARD_FORMATION_ALLY_MAX_ABS =
            BUILDER.comment("Maximum absolute ally-cohesion reward per completed sequence.")
                    .defineInRange("reward_formation_ally_max_abs", 0.25, 0.0, 1000.0);

    public static final ForgeConfigSpec.DoubleValue REWARD_TEAM_DAMAGE_WEIGHT =
            BUILDER.comment("Additional reward per damage point when at least two maids are committed to the same hostile target.")
                    .defineInRange("reward_team_damage_weight", 0.15, -100.0, 100.0);

    public static final ForgeConfigSpec.DoubleValue REWARD_TEAM_ASSIST_WEIGHT =
            BUILDER.comment("Additional reward per damage point for a coordinated maid other than the maid that dealt the damage.")
                    .defineInRange("reward_team_assist_weight", 0.10, -100.0, 100.0);

    public static final ForgeConfigSpec.DoubleValue REWARD_TEAM_DEFEAT_BONUS =
            BUILDER.comment("Shared bonus when at least two active maids selected the same hostile target and it is defeated.")
                    .defineInRange("reward_team_defeat_bonus", 1.0, -1000.0, 1000.0);

    public static final ForgeConfigSpec.IntValue LEARNING_CONTINUOUS_SAMPLE_THRESHOLD =
            BUILDER.comment(
                            "Number of newly recorded sequences required before continuous training starts.",
                            "Training runs in a background process and does not block the server thread."
                    )
                    .defineInRange("learning_continuous_sample_threshold", 64, 2, 4096);

    public static final ForgeConfigSpec.IntValue LEARNING_INITIALIZATION_EPOCHS =
            BUILDER.comment(
                            "Supervised behavior-cloning epochs used only when the unified policy checkpoint does not exist.",
                            "The default is 10 to bound first-run bootstrap time; increase it after reviewing validation loss and training duration."
                    )
                    .defineInRange("learning_initialization_epochs", 10, 1, 500);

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

    public static final ForgeConfigSpec.BooleanValue LEARNING_EPISODIC_BACKGROUND_ENABLED =
            BUILDER.comment(
                            "Enables automatic episodic-memory background training and evaluation after policy dataset conversion.",
                            "Configured memory-conditioned inference/training remains active when this is disabled.",
                            "Explicit /maidmind learning train episodic requests can run this stage once regardless of this setting."
                    )
                    .define("learning_episodic_background_enabled", false);

    public static final ForgeConfigSpec.IntValue LEARNING_EPISODIC_BACKGROUND_INTERVAL_SAMPLES =
            BUILDER.comment(
                            "Minimum newly recorded sequences between automatic episodic background attempts.",
                            "The last attempt sample count is persisted per world; failures also start the interval."
                    )
                    .defineInRange("learning_episodic_background_interval_samples", 4096, 1, 1000000);

    public static final ForgeConfigSpec.BooleanValue COMMANDER_STALL_BREAKER_ENABLED =
            BUILDER.comment(
                            "Enables the commander-layer no-damage stall breaker for combat arenas.",
                            "When disabled (default), no forced stall reposition or stalemate timeout is applied."
                    )
                    .define("commander_stall_breaker_enabled", false);

    public static final ForgeConfigSpec.ConfigValue<String> COMMANDER_ARENA_LOADOUT =
            BUILDER.comment(
                            "Default ranged loadout preset for arena and debug-spawn maids.",
                            "'tier1' (default) gives the ResurrectTF tier-1 primary m16a1 plus tier-1 secondary m1911 and drops the beam rifle;",
                            "'default' keeps the legacy beam_rifle primary + cross-class secondary.",
                            "Explicit arena weapon arguments override the primary; the 'tier1'/'default' arena weapon tokens select a preset for one arena row."
                    )
                    .define("commander_arena_loadout", "tier1");

    public static final ForgeConfigSpec.BooleanValue COMMANDER_SIDECAR_ENABLED =
            BUILDER.comment(
                            "Sends Transformer commander token tensors to the Python TCP sidecar.",
                            "When disabled (default), inference stays inside the JVM.",
                            "Requests are asynchronous; if the sidecar is down or slow the configured fallback applies."
                    )
                    .define("commander_sidecar_enabled", false);

    public static final ForgeConfigSpec.ConfigValue<String> COMMANDER_SIDECAR_HOST =
            BUILDER.comment("Localhost address of the Transformer Python sidecar.")
                    .define("commander_sidecar_host", "127.0.0.1");

    public static final ForgeConfigSpec.IntValue COMMANDER_SIDECAR_PORT =
            BUILDER.comment("TCP port of the Transformer Python sidecar (default 47113).")
                    .defineInRange("commander_sidecar_port", 47113, 1, 65535);

    public static final ForgeConfigSpec.BooleanValue COMMANDER_SIDECAR_AUTO_START =
            BUILDER.comment(
                            "Starts tools/commander/tf_sidecar.py with ProcessBuilder when sidecar mode is enabled.",
                            "Disable to connect only to a manually started sidecar."
                    )
                    .define("commander_sidecar_auto_start", true);

    public static final ForgeConfigSpec.ConfigValue<String> COMMANDER_SIDECAR_PYTHON =
            BUILDER.comment("Python executable used to auto-start the Transformer sidecar.")
                    .define("commander_sidecar_python", "py");

    public static final ForgeConfigSpec.ConfigValue<String> COMMANDER_SIDECAR_SCRIPT =
            BUILDER.comment(
                            "Path to tools/commander/tf_sidecar.py. Leave empty to discover it from the server working directory and its parents."
                    )
                    .define("commander_sidecar_script", "");

    public static final ForgeConfigSpec.IntValue COMMANDER_SIDECAR_TIMEOUT_MS =
            BUILDER.comment(
                            "Maximum asynchronous wait for a sidecar response before falling back or skipping.",
                            "The logical server thread never blocks waiting for the sidecar."
                    )
                    .defineInRange("commander_sidecar_timeout_ms", 1000, 10, 60000);

    public static final ForgeConfigSpec.ConfigValue<String> COMMANDER_SIDECAR_FALLBACK =
            BUILDER.comment("Sidecar failure/timeout behavior: 'java' (fallback to JVM inference) or 'skip' (issue no new order).")
                    .define("commander_sidecar_fallback", "java");

    public static final ForgeConfigSpec.IntValue COMMANDER_SIDECAR_BATCH_DELAY_MS =
            BUILDER.comment(
                            "Milliseconds the sidecar I/O thread waits after the first queued observation to collect a batch from multiple arenas."
                    )
                    .defineInRange("commander_sidecar_batch_delay_ms", 5, 0, 100);

    public static final ForgeConfigSpec SPEC = BUILDER.build();

    private MaidMindConfig() {
    }

    public static void register() {
        ModLoadingContext.get().registerConfig(ModConfig.Type.SERVER, SPEC);
    }
}
