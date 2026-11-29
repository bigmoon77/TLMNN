package com.bigmoon77.maidmind.integration.tlm;

import com.github.tartaricacid.touhoulittlemaid.entity.passive.EntityMaid;
import net.minecraft.world.entity.LivingEntity;
import net.minecraftforge.event.TickEvent;
import net.minecraftforge.event.entity.EntityJoinLevelEvent;
import net.minecraftforge.event.entity.EntityLeaveLevelEvent;
import net.minecraftforge.event.entity.living.LivingDeathEvent;
import net.minecraftforge.event.entity.living.LivingHurtEvent;
import net.minecraftforge.eventbus.api.SubscribeEvent;

public final class MaidMindTlmEvents {
    @SubscribeEvent
    public void onEntityJoinLevel(EntityJoinLevelEvent event) {
        if (event.getLevel().isClientSide() || !(event.getEntity() instanceof EntityMaid maid)) {
            return;
        }

        MaidObservationManager.INSTANCE.onMaidLoaded(maid);
    }

    @SubscribeEvent
    public void onEntityLeaveLevel(EntityLeaveLevelEvent event) {
        if (event.getLevel().isClientSide() || !(event.getEntity() instanceof EntityMaid maid)) {
            return;
        }

        MaidObservationManager.INSTANCE.onMaidUnloaded(maid);
    }

    @SubscribeEvent
    public void onLivingHurt(LivingHurtEvent event) {
        LivingEntity victim = event.getEntity();
        if (victim.level().isClientSide()) {
            return;
        }

        if (event.getSource().getEntity() instanceof EntityMaid attacker) {
            CombatRewardTracker.INSTANCE.recordDamageDealt(attacker.getUUID(), event.getAmount());
        }

        if (victim instanceof EntityMaid maid) {
            CombatRewardTracker.INSTANCE.recordDamageReceived(maid.getUUID(), event.getAmount());
        }
    }

    @SubscribeEvent
    public void onLivingDeath(LivingDeathEvent event) {
        LivingEntity victim = event.getEntity();
        if (victim.level().isClientSide()) {
            return;
        }

        if (event.getSource().getEntity() instanceof EntityMaid attacker) {
            CombatRewardTracker.INSTANCE.recordDefeat(attacker.getUUID());
        }

        if (victim instanceof EntityMaid maid) {
            CombatRewardTracker.INSTANCE.recordDeath(maid.getUUID());
        }
    }

    @SubscribeEvent
    public void onServerTick(TickEvent.ServerTickEvent event) {
        if (event.phase == TickEvent.Phase.END) {
            MaidObservationManager.INSTANCE.tick();
        }
    }
}
