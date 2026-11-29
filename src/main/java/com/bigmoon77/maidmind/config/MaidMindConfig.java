package com.bigmoon77.maidmind.config;

import net.minecraftforge.common.ForgeConfigSpec;
import net.minecraftforge.fml.ModLoadingContext;
import net.minecraftforge.fml.config.ModConfig;

/**
 * Server-side runtime settings for the initial combat baseline.
 */
public final class MaidMindConfig {
    private static final ForgeConfigSpec.Builder BUILDER = new ForgeConfigSpec.Builder();

    public static final ForgeConfigSpec.BooleanValue ENABLE_INITIAL_COMBAT_POLICY =
            BUILDER.comment(
                            "Enables the experimental heuristic combat policy for loaded maids.",
                            "Keep false to leave combat control to Touhou Little Maid."
                    )
                    .define("enable_initial_combat_policy", false);

    public static final ForgeConfigSpec SPEC = BUILDER.build();

    private MaidMindConfig() {
    }

    public static void register() {
        ModLoadingContext.get().registerConfig(ModConfig.Type.SERVER, SPEC);
    }
}
