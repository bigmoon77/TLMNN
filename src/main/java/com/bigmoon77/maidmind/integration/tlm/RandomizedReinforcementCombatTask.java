package com.bigmoon77.maidmind.integration.tlm;

import com.bigmoon77.maidmind.MaidMind;
import com.bigmoon77.maidmind.config.MaidMindConfig;
import com.github.tartaricacid.touhoulittlemaid.entity.passive.EntityMaid;
import com.google.common.collect.Lists;
import com.mojang.datafixers.util.Pair;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.sounds.SoundEvent;
import net.minecraft.world.entity.ai.behavior.BehaviorControl;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;

import java.util.Collections;
import java.util.List;
import java.util.function.Predicate;

/**
 * Unified-policy task that strongly randomizes valid action choices for
 * reward-driven initial exploration.
 */
public final class RandomizedReinforcementCombatTask implements UnifiedPolicyAttackTask {
    public static final ResourceLocation UID =
            new ResourceLocation(MaidMind.MOD_ID, "randomized_reinforcement_combat");

    @Override
    public double getExplorationNoiseScale() {
        return 0.0;
    }

    @Override
    public boolean isStochasticExploration() {
        return true;
    }

    @Override
    public ResourceLocation getUid() {
        return UID;
    }

    @Override
    public ItemStack getIcon() {
        return Items.COMPASS.getDefaultInstance();
    }

    @Override
    public SoundEvent getAmbientSound(EntityMaid maid) {
        return null;
    }

    @Override
    public List<Pair<Integer, BehaviorControl<? super EntityMaid>>> createBrainTasks(EntityMaid maid) {
        return Collections.emptyList();
    }

    @Override
    public boolean isEnable(EntityMaid maid) {
        return MaidMindConfig.ENABLE_UNIFIED_COMBAT_POLICY.get();
    }

    @Override
    public boolean enableLookAndRandomWalk(EntityMaid maid) {
        return false;
    }

    @Override
    public boolean enablePanic(EntityMaid maid) {
        return false;
    }

    @Override
    public List<Pair<String, Predicate<EntityMaid>>> getEnableConditionDesc(EntityMaid maid) {
        return Lists.newArrayList(Pair.of(
                "policy_enabled",
                ignored -> MaidMindConfig.ENABLE_UNIFIED_COMBAT_POLICY.get()
        ));
    }
}
