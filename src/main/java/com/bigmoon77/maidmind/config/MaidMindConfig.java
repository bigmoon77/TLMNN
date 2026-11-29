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

    public static final ForgeConfigSpec SPEC = BUILDER.build();

    private MaidMindConfig() {
    }

    public static void register() {
        ModLoadingContext.get().registerConfig(ModConfig.Type.SERVER, SPEC);
    }
}
