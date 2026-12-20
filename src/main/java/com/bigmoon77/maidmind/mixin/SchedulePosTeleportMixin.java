package com.bigmoon77.maidmind.mixin;

import com.bigmoon77.maidmind.MaidMind;
import com.bigmoon77.maidmind.commander.MaidTeleportGuard;
import com.github.tartaricacid.touhoulittlemaid.entity.passive.EntityMaid;
import com.github.tartaricacid.touhoulittlemaid.entity.passive.SchedulePos;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Blocks Touhou Little Maid's periodic schedule/home teleport while commander
 * control or a unified policy sequence owns the maid.
 *
 * <p>{@code SchedulePos#tick} invokes {@code teleport} every 40 ticks when home
 * mode is enabled and the maid leaves its schedule restriction radius. That
 * path uses {@code TeleportHelper#teleportToRestrictCenter} and
 * {@code EntityMaid#randomTeleport} rather than {@code teleportToOwner}, so it
 * is not covered by {@link EntityMaidTeleportMixin}.</p>
 */
@Mixin(SchedulePos.class)
public abstract class SchedulePosTeleportMixin {
    @Inject(
            method = "teleport(Lcom/github/tartaricacid/touhoulittlemaid/entity/passive/EntityMaid;)V",
            at = @At("HEAD"),
            cancellable = true,
            remap = false
    )
    private void maidmind$blockScheduleTeleport(EntityMaid maid, CallbackInfo callback) {
        if (!MaidTeleportGuard.suppressesAutoTeleport(maid)) {
            return;
        }
        MaidMind.LOGGER.debug(
                "[UnifiedPolicy] Blocked TLM schedule/home teleport: maid={} center={} radius={}",
                maid.getUUID(),
                maid.getRestrictCenter(),
                maid.getRestrictRadius()
        );
        callback.cancel();
    }
}
