package com.bigmoon77.maidmind.mixin;

import com.bigmoon77.maidmind.MaidMind;
import com.bigmoon77.maidmind.integration.tlm.UnifiedCombatSequenceExecutor;
import com.github.tartaricacid.touhoulittlemaid.entity.passive.EntityMaid;
import net.minecraft.world.entity.LivingEntity;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/**
 * Blocks Touhou Little Maid's own owner-follow teleport while NN movement owns the maid.
 *
 * <p>This intercepts the shared teleport method, covering both the follow-owner brain task
 * and the chunk-unload safety teleport in TLM.</p>
 */
@Mixin(EntityMaid.class)
public abstract class EntityMaidTeleportMixin {
    @Inject(method = "teleportToOwner", at = @At("HEAD"), cancellable = true, remap = false)
    private void maidmind$blockOwnerTeleport(
            LivingEntity owner,
            CallbackInfoReturnable<Boolean> callback
    ) {
        EntityMaid maid = (EntityMaid) (Object) this;
        if (maid.level().isClientSide
                || !UnifiedCombatSequenceExecutor.INSTANCE.isExecuting(maid.getUUID())) {
            return;
        }

        MaidMind.LOGGER.debug(
                "[UnifiedPolicy] Blocked TLM owner-follow teleport: maid={} owner={}",
                maid.getUUID(),
                owner == null ? "null" : owner.getUUID()
        );
        callback.setReturnValue(false);
    }
}
