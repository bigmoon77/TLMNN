package com.bigmoon77.maidmind.integration.tlm;

import com.github.tartaricacid.touhoulittlemaid.entity.passive.EntityMaid;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.item.ShieldItem;
import net.minecraft.world.item.BowItem;
import net.minecraft.world.item.CrossbowItem;
import net.minecraft.world.item.ArrowItem;
import net.minecraftforge.items.ItemStackHandler;

import java.util.ArrayList;
import java.util.List;
import java.util.UUID;

/**
 * Immutable, value-only view of a maid's state.
 *
 * Capture this on the logical server thread. The resulting object can safely be
 * handed to later AI code without retaining a live entity or inventory handler.
 */
public record MaidSnapshot(
        UUID uuid,
        double x,
        double y,
        double z,
        ResourceLocation taskId,
        float health,
        float maxHealth,
        double velocityX,
        double velocityY,
        double velocityZ,
        float yaw,
        float pitch,
        boolean onGround,
        int arrowCount,
        int fireworkRocketCount,
        int rangedAmmoCount,
        boolean holdingRangedWeapon,
        double rangedWeaponRange,
        int rangedWeaponCooldown,
        boolean holdingShield,
        boolean shieldRaised,
        boolean shieldBlocking,
        double shieldDurabilityRatio,
        List<InventoryEntry> inventory
) {
    public MaidSnapshot {
        inventory = List.copyOf(inventory);
    }

    public static MaidSnapshot capture(EntityMaid maid) {
        ItemStackHandler handler = maid.getMaidInv();
        List<InventoryEntry> inventory = new ArrayList<>(handler.getSlots());

        int arrowCount = 0;
        int fireworkRocketCount = 0;
        for (int slot = 0; slot < handler.getSlots(); slot++) {
            ItemStack stack = handler.getStackInSlot(slot);
            ResourceLocation itemId = stack.isEmpty()
                    ? BuiltInRegistries.ITEM.getKey(Items.AIR)
                    : BuiltInRegistries.ITEM.getKey(stack.getItem());

            inventory.add(new InventoryEntry(slot, itemId, stack.getCount()));
            if (stack.getItem() instanceof ArrowItem) {
                arrowCount += stack.getCount();
            } else if (stack.is(Items.FIREWORK_ROCKET)) {
                fireworkRocketCount += stack.getCount();
            }
        }

        ItemStack mainHand = maid.getMainHandItem();
        ItemStack offHand = maid.getOffhandItem();
        ItemStack rangedStack = mainHand.getItem() instanceof BowItem
                || mainHand.getItem() instanceof CrossbowItem ? mainHand
                : offHand.getItem() instanceof BowItem || offHand.getItem() instanceof CrossbowItem
                        ? offHand : ItemStack.EMPTY;
        boolean holdingRangedWeapon = !rangedStack.isEmpty();
        double rangedWeaponRange = rangedStack.getItem() instanceof CrossbowItem ? 40.0
                : rangedStack.getItem() instanceof BowItem ? 32.0 : 0.0;
        int rangedAmmoCount = arrowCount + fireworkRocketCount;
        int rangedWeaponCooldown = UnifiedCombatSequenceExecutor.INSTANCE
                .getRemainingRangedCooldown(maid.getUUID());
        ItemStack shieldStack = mainHand.getItem() instanceof ShieldItem ? mainHand
                : offHand.getItem() instanceof ShieldItem ? offHand : ItemStack.EMPTY;
        boolean holdingShield = !shieldStack.isEmpty();
        boolean shieldRaised = holdingShield && maid.isUsingItem()
                && maid.getUseItem().getItem() instanceof ShieldItem;
        boolean shieldBlocking = shieldRaised && maid.isBlocking();
        double shieldDurabilityRatio = holdingShield && shieldStack.getMaxDamage() > 0
                ? (double) (shieldStack.getMaxDamage() - shieldStack.getDamageValue()) / shieldStack.getMaxDamage()
                : 0.0;

        return new MaidSnapshot(
                maid.getUUID(),
                maid.getX(),
                maid.getY(),
                maid.getZ(),
                maid.getTask().getUid(),
                maid.getHealth(),
                maid.getMaxHealth(),
                maid.getDeltaMovement().x,
                maid.getDeltaMovement().y,
                maid.getDeltaMovement().z,
                maid.getYRot(),
                maid.getXRot(),
                maid.onGround(),
                arrowCount,
                fireworkRocketCount,
                rangedAmmoCount,
                holdingRangedWeapon,
                rangedWeaponRange,
                rangedWeaponCooldown,
                holdingShield,
                shieldRaised,
                shieldBlocking,
                shieldDurabilityRatio,
                inventory
        );
    }

    public record InventoryEntry(int slot, ResourceLocation itemId, int count) {
    }
}
