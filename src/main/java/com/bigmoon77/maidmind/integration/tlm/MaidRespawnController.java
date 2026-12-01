package com.bigmoon77.maidmind.integration.tlm;

import com.bigmoon77.maidmind.MaidMind;
import com.github.tartaricacid.touhoulittlemaid.entity.item.EntityTombstone;
import com.github.tartaricacid.touhoulittlemaid.entity.passive.EntityMaid;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.Vec3;
import net.minecraft.server.level.ServerLevel;

import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;

/**
 * Recreates owned maids from their saved entity data after a short delay.
 *
 * All methods are called on the logical server thread. The saved entity data
 * preserves TLM-specific maid configuration, owner, equipment, and inventory.
 * The corresponding TLM tombstone is suppressed while automatic respawn is pending.
 */
public final class MaidRespawnController {
    public static final MaidRespawnController INSTANCE = new MaidRespawnController();

    private static final int INITIAL_DELAY_TICKS = 20;
    private static final int MAX_ATTEMPTS = 200;
    private static final int MIN_RADIUS = 8;
    private static final int MAX_RADIUS = 24;

    private final List<PendingRespawn> pendingRespawns = new ArrayList<>();

    private MaidRespawnController() {
    }

    /**
     * Captures a dead, owned maid for deferred recreation when automatic mode
     * is enabled. Unowned or untamed maids retain normal death behavior.
     */
    public void onMaidDeath(EntityMaid maid) {
        if (MaidRespawnModeController.getMode() != MaidRespawnMode.AUTOMATIC) {
            return;
        }
        if (!(maid.level() instanceof ServerLevel serverLevel) || maid.getOwnerUUID() == null) {
            return;
        }

        CompoundTag savedData = new CompoundTag();
        maid.saveWithoutId(savedData);
        PendingRespawn pendingRespawn = new PendingRespawn(
                serverLevel,
                savedData,
                maid.blockPosition(),
                maid.getUUID(),
                maid.getOwnerUUID()
        );
        pendingRespawns.add(pendingRespawn);

        MaidMind.LOGGER.info(
                "[リスポーン] メイドの復活を予約しました: maid={} dimension={} origin={}",
                maid.getUUID(),
                serverLevel.dimension().location(),
                maid.blockPosition()
        );
    }

    /**
     * Advances delayed respawns and performs at most one candidate search per
     * pending maid per server tick.
     */
    public void tick() {
        Iterator<PendingRespawn> iterator = pendingRespawns.iterator();
        while (iterator.hasNext()) {
            PendingRespawn pending = iterator.next();

            if (pending.delayTicks > 0) {
                pending.delayTicks--;
                continue;
            }

            if (tryRespawn(pending)) {
                iterator.remove();
                continue;
            }

            pending.attempts++;
            if (pending.attempts >= MAX_ATTEMPTS) {
                MaidMind.LOGGER.warn(
                        "[リスポーン] 安全な復活地点がまだ見つかりません。探索を継続します: maid={} attempts={}",
                        pending.maidUuid,
                        pending.attempts
                );
                pending.attempts = 0;
            }
        }
    }

    public boolean hasPendingRespawn(java.util.UUID maidUuid) {
        return pendingRespawns.stream().anyMatch(pending -> pending.maidUuid.equals(maidUuid));
    }

    public void clear() {
        pendingRespawns.clear();
    }

    /**
     * Suppresses the TLM tombstone created for a maid that has a pending
     * automatic respawn. The maid's original NBT snapshot retains its inventory.
     */
    public boolean suppressTombstone(EntityTombstone tombstone) {
        if (!(tombstone.level() instanceof ServerLevel serverLevel)) {
            return false;
        }

        PendingRespawn nearestPending = null;
        double nearestDistance = Double.MAX_VALUE;
        for (PendingRespawn pending : pendingRespawns) {
            if (pending.level != serverLevel || !pending.ownerUuid.equals(tombstone.getOwnerId())) {
                continue;
            }

            double dx = pending.origin.getX() + 0.5 - tombstone.getX();
            double dz = pending.origin.getZ() + 0.5 - tombstone.getZ();
            double horizontalDistance = dx * dx + dz * dz;
            if (horizontalDistance <= 4.0 && horizontalDistance < nearestDistance) {
                nearestPending = pending;
                nearestDistance = horizontalDistance;
            }
        }

        if (nearestPending == null) {
            return false;
        }

        // TLM registers the tombstone before adding it to the level.
        // Discarding it removes that world-data entry as well.
        tombstone.discard();
        MaidMind.LOGGER.info(
                "[リスポーン] 自動復活対象の墓生成を抑止しました: owner={} tombstone={}",
                tombstone.getOwnerId(),
                tombstone.getUUID()
        );
        return true;
    }

    private boolean tryRespawn(PendingRespawn pending) {
        BlockPos spawnPos = findSafeSpawnPosition(pending.level, pending.origin);
        if (spawnPos == null) {
            return false;
        }

        EntityMaid respawnedMaid = new EntityMaid(pending.level);
        respawnedMaid.load(pending.savedData);
        respawnedMaid.setHealth(respawnedMaid.getMaxHealth());
        respawnedMaid.setPos(
                spawnPos.getX() + 0.5,
                spawnPos.getY(),
                spawnPos.getZ() + 0.5
        );
        respawnedMaid.setDeltaMovement(Vec3.ZERO);
        respawnedMaid.setYRot(pending.level.getRandom().nextFloat() * 360.0F);
        respawnedMaid.setXRot(0.0F);

        if (!pending.level.noCollision(respawnedMaid)) {
            return false;
        }
        if (!pending.level.addFreshEntity(respawnedMaid)) {
            return false;
        }

        MaidMind.LOGGER.info(
                "[リスポーン] メイドを復活させました: oldMaid={} newMaid={} position={} dimension={}",
                pending.maidUuid,
                respawnedMaid.getUUID(),
                spawnPos,
                pending.level.dimension().location()
        );
        return true;
    }

    private BlockPos findSafeSpawnPosition(ServerLevel level, BlockPos origin) {
        for (int candidateIndex = 0; candidateIndex < 24; candidateIndex++) {
            int angleStep = level.getRandom().nextInt(360);
            int radius = MIN_RADIUS + level.getRandom().nextInt(MAX_RADIUS - MIN_RADIUS + 1);
            int offsetX = (int) Math.round(Math.cos(Math.toRadians(angleStep)) * radius);
            int offsetZ = (int) Math.round(Math.sin(Math.toRadians(angleStep)) * radius);
            int x = origin.getX() + offsetX;
            int z = origin.getZ() + offsetZ;
            int startY = Math.min(level.getMaxBuildHeight() - 2, origin.getY() + 6);
            int minY = Math.max(level.getMinBuildHeight() + 1, origin.getY() - 12);

            for (int y = startY; y >= minY; y--) {
                BlockPos feetPos = new BlockPos(x, y, z);
                BlockPos headPos = feetPos.above();
                BlockPos supportPos = feetPos.below();

                if (!level.hasChunkAt(feetPos) || !level.hasChunkAt(headPos)) {
                    continue;
                }

                BlockState feetState = level.getBlockState(feetPos);
                BlockState headState = level.getBlockState(headPos);
                BlockState supportState = level.getBlockState(supportPos);

                if (!feetState.getFluidState().isEmpty() || !headState.getFluidState().isEmpty()) {
                    continue;
                }
                if (!feetState.getCollisionShape(level, feetPos).isEmpty()
                        || !headState.getCollisionShape(level, headPos).isEmpty()) {
                    continue;
                }
                if (!supportState.isFaceSturdy(level, supportPos, Direction.UP)) {
                    continue;
                }
                if (isDangerous(feetState) || isDangerous(headState) || isDangerous(supportState)) {
                    continue;
                }

                return feetPos;
            }
        }
        return null;
    }

    private boolean isDangerous(BlockState state) {
        return state.is(Blocks.LAVA)
                || state.is(Blocks.FIRE)
                || state.is(Blocks.SOUL_FIRE)
                || state.is(Blocks.MAGMA_BLOCK)
                || state.is(Blocks.CACTUS)
                || state.is(Blocks.CAMPFIRE)
                || state.is(Blocks.SOUL_CAMPFIRE)
                || state.is(Blocks.SWEET_BERRY_BUSH)
                || state.is(Blocks.POWDER_SNOW);
    }

    private static final class PendingRespawn {
        private final ServerLevel level;
        private final CompoundTag savedData;
        private final BlockPos origin;
        private final java.util.UUID maidUuid;
        private final java.util.UUID ownerUuid;
        private int delayTicks = INITIAL_DELAY_TICKS;
        private int attempts;

        private PendingRespawn(ServerLevel level, CompoundTag savedData, BlockPos origin, java.util.UUID maidUuid, java.util.UUID ownerUuid) {
            this.level = level;
            this.savedData = savedData.copy();
            this.origin = origin.immutable();
            this.maidUuid = maidUuid;
            this.ownerUuid = ownerUuid;
        }
    }
}
