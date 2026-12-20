package com.bigmoon77.maidmind.mixin;

import com.bigmoon77.maidmind.MaidMind;
import com.github.tartaricacid.touhoulittlemaid.entity.passive.EntityMaid;
import net.minecraft.world.entity.Entity;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(Entity.class)
public abstract class EntityDiscardDebugMixin {
    @Inject(method = "remove", at = @At("HEAD"))
    private void maidmind$logMaidRemove(Entity.RemovalReason reason, CallbackInfo ci) {
        if ((Object) this instanceof EntityMaid maid) {
            MaidMind.LOGGER.warn("[CommanderDebug] maid remove called: uuid={} reason={} pos={}",
                    maid.getUUID(), reason, maid.position(), new Exception("remove stack"));
        }
    }

    @Inject(method = "discard", at = @At("HEAD"))
    private void maidmind$logMaidDiscard(CallbackInfo ci) {
        if ((Object) this instanceof EntityMaid maid) {
            MaidMind.LOGGER.warn("[CommanderDebug] maid discard called: uuid={} pos={}",
                    maid.getUUID(), maid.position(), new Exception("discard stack"));
        }
    }
}
