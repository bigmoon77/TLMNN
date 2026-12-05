package com.bigmoon77.maidmind.integration.tlm;

import com.bigmoon77.maidmind.MaidMind;
import com.bigmoon77.maidmind.config.MaidMindConfig;
import com.github.tartaricacid.touhoulittlemaid.api.task.IAttackTask;
import com.github.tartaricacid.touhoulittlemaid.entity.passive.EntityMaid;
import net.minecraft.core.BlockPos;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.EquipmentSlot;
import net.minecraft.world.item.ArrowItem;
import net.minecraft.world.item.BowItem;
import net.minecraft.world.item.CrossbowItem;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.item.ShieldItem;
import net.minecraft.world.item.enchantment.EnchantmentHelper;
import net.minecraft.world.item.enchantment.Enchantments;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.entity.projectile.AbstractArrow;
import net.minecraftforge.items.ItemStackHandler;
import net.minecraft.world.entity.ai.memory.MemoryModuleType;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.tags.FluidTags;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.UUID;

/**
 * Executes the exact ordered token stream emitted by the unified policy.
 *
 * Waypoints are driven through MoveControl directly. This class never asks
 * Minecraft navigation/pathfinding to select a route.
 */
public final class UnifiedCombatSequenceExecutor {
    public static final UnifiedCombatSequenceExecutor INSTANCE =
            new UnifiedCombatSequenceExecutor();

    // TLM interprets this as a multiplier for the maid's MOVEMENT_SPEED attribute.
    // Keep NN control at or below the normal multiplier; MaidMoveControl applies
    // TLM's native 3x movement behavior while swimming.
    private static final double MAX_MOVEMENT_SPEED_MODIFIER = 1.0;
    private static final double ARRIVAL_DISTANCE_SQUARED = 0.36;
    private static final double ATTACK_RANGE_SQUARED = 6.25;

    private static final int MAX_MOVE_TICKS = 200;
    /** Keeps one complete chunk between policy movement and the active chunk-distance edge. */
    private static final int OWNER_RANGE_SAFETY_CHUNKS = 1;
    /** Horizontal width of one Minecraft chunk. */
    private static final double BLOCKS_PER_CHUNK = 16.0;

    private final Map<UUID, Execution> executions = new HashMap<>();
    private final Map<UUID, Integer> rangedCooldowns = new HashMap<>();

    private UnifiedCombatSequenceExecutor() {
    }

    public boolean isExecuting(UUID maidUuid) {
        return executions.containsKey(maidUuid);
    }

    public int getActiveExecutionCount() {
        return executions.size();
    }

    /** Returns other active sequences committed to the specified target. */
    public int getTargetingMaidCount(UUID targetUuid, UUID excludedMaidUuid) {
        int count = 0;
        for (Map.Entry<UUID, Execution> entry : executions.entrySet()) {
            if (!entry.getKey().equals(excludedMaidUuid)
                    && targetUuid.equals(entry.getValue().selectedTargetUuid)) {
                count++;
            }
        }
        return count;
    }

    /**
     * Returns a snapshot of active policy sequences committed to one target.
     * A selected target remains visible until its sequence ends, including
     * after a ranged projectile has been launched.
     */
    public Set<UUID> getMaidsTargeting(UUID targetUuid) {
        Set<UUID> result = new java.util.LinkedHashSet<>();
        for (Map.Entry<UUID, Execution> entry : executions.entrySet()) {
            if (targetUuid.equals(entry.getValue().selectedTargetUuid)) {
                result.add(entry.getKey());
            }
        }
        return Set.copyOf(result);
    }

    public int getRemainingRangedCooldown(UUID maidUuid) {
        return Math.max(0, rangedCooldowns.getOrDefault(maidUuid, 0));
    }

    /**
     * Returns whether a maid is currently allowed to receive NN combat actions.
     * Sitting and sleeping are explicit owner-controlled standby states.
     */
    public static boolean isMaidEligibleForPolicy(EntityMaid maid) {
        return maid != null
                && maid.isAlive()
                && !maid.isRemoved()
                && !maid.isMaidInSittingPose()
                && !maid.isSleeping()
                && maid.getTask() instanceof UnifiedPolicyAttackTask;
    }

    /**
     * Validates the complete sequence against the observation and current
     * world before accepting any part of it.
     */
    public boolean start(
            EntityMaid maid,
            CombatObservation observation,
            CombatActionSequence sequence
    ) {
        if (!isMaidEligibleForPolicy(maid)
                || observation == null || sequence == null
                || !maid.getUUID().equals(observation.maid().uuid())
                || executions.containsKey(maid.getUUID())
                || !(maid.getTask() instanceof UnifiedPolicyAttackTask attackTask)) {
            return false;
        }

        List<CombatObservation.EntityObservation> observedEntities =
                observation.nearbyEntities();
        int previousX = 0;
        int previousZ = 0;
        for (CombatActionSequence.ActionStep step : sequence.steps()) {
            if (step.actionType() == CombatActionSequence.ActionType.MOVE_TO_CELL) {
                TerrainObservation.Cell cell = observation.terrain().cellAt(
                        step.gridX(), step.gridZ()
                );
                int deltaX = Math.abs(step.gridX() - previousX);
                int deltaZ = Math.abs(step.gridZ() - previousZ);
                if (cell == null || !cell.hasGround() || !cell.standable()
                        || deltaX > 1 || deltaZ > 1 || (deltaX == 0 && deltaZ == 0)
                        || !isLiveWaypointSafe(maid, observation, step)) {
                    return false;
                }
                previousX = step.gridX();
                previousZ = step.gridZ();
            } else if (step.actionType() == CombatActionSequence.ActionType.RAISE_SHIELD
                    && findShieldHand(maid) == null) {
                return false;
            } else if (step.actionType() == CombatActionSequence.ActionType.ATTACK_TARGET) {
                if (step.targetIndex() >= observedEntities.size()) {
                    return false;
                }
                CombatObservation.EntityObservation target =
                        observedEntities.get(step.targetIndex());
                LivingEntity liveTarget = findTarget(maid, target.uuid());
                if (target.allied() || liveTarget == null || !liveTarget.isAlive()
                        || maid.isAlliedTo(liveTarget)
                        || !attackTask.canAttack(maid, liveTarget)) {
                    return false;
                }
            }
        }

        Execution execution = new Execution(maid, observation, sequence);
        execution.suppressOwnerFollowTeleport();
        CombatRewardTracker.INSTANCE.beginSequence(maid.getUUID());
        executions.put(maid.getUUID(), execution);
        MaidMind.LOGGER.info(
                "[UnifiedPolicy] Sequence accepted: maid={} tokens={}",
                maid.getUUID(), sequence.steps().size()
        );
        return true;
    }

    /**
     * Advances active sequences on the logical server thread.
     */
    public void tick(EntityMaid maid) {
        if (maid == null) {
            return;
        }
        Integer cooldown = rangedCooldowns.get(maid.getUUID());
        if (cooldown != null) {
            if (cooldown <= 1) {
                rangedCooldowns.remove(maid.getUUID());
            } else {
                rangedCooldowns.put(maid.getUUID(), cooldown - 1);
            }
        }
        Execution execution = executions.get(maid.getUUID());
        if (execution == null) {
            return;
        }
        execution.totalTicks++;
        if (!isMaidEligibleForPolicy(maid)
                || !(maid.getTask() instanceof UnifiedPolicyAttackTask attackTask)) {
            cancel(maid, "maid unavailable, in standby, or task changed");
            return;
        }

        if (execution.stepIndex >= execution.sequence.steps().size()) {
            finish(maid, execution);
            return;
        }

        CombatActionSequence.ActionStep step =
                execution.sequence.steps().get(execution.stepIndex);
        execution.elapsedTicks++;

        switch (step.actionType()) {
            case MOVE_TO_CELL -> tickMove(maid, execution, step);
            case ATTACK_TARGET -> tickAttack(maid, execution, step, attackTask);
            case RAISE_SHIELD -> tickRaiseShield(maid, execution);
            case LOWER_SHIELD -> tickLowerShield(maid, execution);
            case WAIT -> {
                maid.getNavigation().stop();
                maid.getMoveControl().setWantedPosition(
                        maid.getX(), maid.getY(), maid.getZ(), 0.0
                );
                if (execution.elapsedTicks >= step.durationTicks()) {
                    advance(execution);
                }
            }
            case END_SEQUENCE -> finish(maid, execution);
        }
    }

    private void tickRaiseShield(EntityMaid maid, Execution execution) {
        InteractionHand hand = findShieldHand(maid);
        if (hand == null) {
            cancel(maid, "shield is no longer held");
            return;
        }
        maid.getNavigation().stop();
        maid.getBrain().eraseMemory(MemoryModuleType.WALK_TARGET);
        maid.getBrain().eraseMemory(MemoryModuleType.ATTACK_TARGET);
        if (!isShieldRaised(maid)) {
            maid.startUsingItem(hand);
        }
        advance(execution);
    }

    private void tickLowerShield(EntityMaid maid, Execution execution) {
        maid.stopUsingItem();
        advance(execution);
    }

    private boolean isShieldRaised(EntityMaid maid) {
        return maid.isUsingItem() && maid.getUseItem().getItem() instanceof ShieldItem;
    }

    private InteractionHand findShieldHand(EntityMaid maid) {
        if (maid.getOffhandItem().getItem() instanceof ShieldItem) {
            return InteractionHand.OFF_HAND;
        }
        if (maid.getMainHandItem().getItem() instanceof ShieldItem) {
            return InteractionHand.MAIN_HAND;
        }
        return null;
    }

    private void tickMove(
            EntityMaid maid,
            Execution execution,
            CombatActionSequence.ActionStep step
    ) {
        if (!isLiveWaypointSafe(maid, execution.observation, step)) {
            cancel(maid, "waypoint became unsafe");
            return;
        }

        TerrainObservation.Cell cell = execution.observation.terrain().cellAt(
                step.gridX(), step.gridZ()
        );
        double targetX = execution.observation.terrain().centerX()
                + step.gridX() + 0.5;
        double targetY = cell.groundY() + 1.0;
        double targetZ = execution.observation.terrain().centerZ()
                + step.gridZ() + 0.5;

        double distanceSquared = maid.distanceToSqr(targetX, targetY, targetZ);
        if (distanceSquared <= ARRIVAL_DISTANCE_SQUARED) {
            maid.getNavigation().stop();
            advance(execution);
            return;
        }

        double horizontalDistance = Math.hypot(
                targetX - maid.getX(),
                targetZ - maid.getZ()
        );
        if (execution.moveProgressSampleTicks == 0) {
            execution.moveProgressSampleStartDistance = horizontalDistance;
        }
        execution.moveProgressSampleTicks++;
        if (execution.moveProgressSampleTicks >= 20) {
            double progressBlocks = execution.moveProgressSampleStartDistance - horizontalDistance;
            double penalty = CombatRewardTracker.INSTANCE.recordMoveProgressPenalty(
                    maid.getUUID(),
                    progressBlocks
            );
            if (penalty < 0.0) {
                MaidMind.LOGGER.debug(
                        "[CombatReward] MoveProgress: maid={} progressBlocks={} penalty={}",
                        maid.getUUID(), progressBlocks, penalty
                );
            }
            execution.moveProgressSampleTicks = 0;
            execution.moveProgressSampleStartDistance = horizontalDistance;
        }

        if (execution.elapsedTicks > MAX_MOVE_TICKS) {
            MaidMind.LOGGER.warn(
                    "[UnifiedPolicy] Waypoint timed out and was skipped: maid={} target=({}, {}, {}) distance={}",
                    maid.getUUID(), targetX, targetY, targetZ, Math.sqrt(distanceSquared)
            );
            advance(execution);
            return;
        }

        maid.getNavigation().stop();
        maid.getBrain().eraseMemory(MemoryModuleType.WALK_TARGET);
        maid.getBrain().eraseMemory(MemoryModuleType.ATTACK_TARGET);
        setMovementTarget(
                maid,
                targetX,
                targetY,
                targetZ,
                MAX_MOVEMENT_SPEED_MODIFIER
        );
    }

    /**
     * Applies the inference-only owner chunk-range boundary to NN movement.
     *
     * The boundary uses the smaller of the server view and simulation distances,
     * leaving one chunk of margin so an actively controlled maid remains inside
     * the owner's loaded and entity-ticking area.
     */
    private void setMovementTarget(
            EntityMaid maid,
            double targetX,
            double targetY,
            double targetZ,
            double speedModifier
    ) {
        Vec3 requestedTarget = new Vec3(targetX, targetY, targetZ);
        Vec3 constrainedTarget = constrainMovementTarget(maid, requestedTarget);
        maid.getMoveControl().setWantedPosition(
                constrainedTarget.x,
                constrainedTarget.y,
                constrainedTarget.z,
                speedModifier
        );
    }

    private Vec3 constrainMovementTarget(EntityMaid maid, Vec3 requestedTarget) {
        if (LearningModeController.getMode() != LearningMode.INFERENCE_ONLY
                || !(maid.level() instanceof ServerLevel serverLevel)) {
            return requestedTarget;
        }

        LivingEntity owner = maid.getOwner();
        if (owner == null || owner.level() != maid.level() || !owner.isAlive()) {
            return requestedTarget;
        }

        int viewDistance = serverLevel.getServer().getPlayerList().getViewDistance();
        int simulationDistance = serverLevel.getServer().getPlayerList().getSimulationDistance();
        int effectiveChunkDistance = Math.min(viewDistance, simulationDistance);
        int safeChunkDistance = Math.max(
                1,
                effectiveChunkDistance - OWNER_RANGE_SAFETY_CHUNKS
        );
        double maximumDistance = safeChunkDistance * BLOCKS_PER_CHUNK;

        double offsetX = requestedTarget.x - owner.getX();
        double offsetZ = requestedTarget.z - owner.getZ();
        double targetDistance = Math.hypot(offsetX, offsetZ);
        if (targetDistance <= maximumDistance || targetDistance <= 1.0e-6) {
            return requestedTarget;
        }

        double scale = maximumDistance / targetDistance;
        return new Vec3(
                owner.getX() + offsetX * scale,
                requestedTarget.y,
                owner.getZ() + offsetZ * scale
        );
    }

    private void tickAttack(
            EntityMaid maid,
            Execution execution,
            CombatActionSequence.ActionStep step,
            IAttackTask attackTask
    ) {
        List<CombatObservation.EntityObservation> entities =
                execution.observation.nearbyEntities();
        if (step.targetIndex() >= entities.size()) {
            cancel(maid, "attack target index is stale");
            return;
        }

        CombatObservation.EntityObservation observedTarget =
                entities.get(step.targetIndex());
        execution.selectedTargetUuid = observedTarget.uuid();
        LivingEntity target = findTarget(maid, observedTarget.uuid());
        if (observedTarget.allied() || target == null || !target.isAlive()
                || maid.isAlliedTo(target) || target instanceof EntityMaid
                || !attackTask.canAttack(maid, target)) {
            cancel(maid, "attack target is no longer valid");
            return;
        }

        maid.stopUsingItem();
        maid.getNavigation().stop();
        maid.getBrain().eraseMemory(MemoryModuleType.WALK_TARGET);
        maid.getBrain().eraseMemory(MemoryModuleType.ATTACK_TARGET);

        RangedWeapon rangedWeapon = findRangedWeapon(maid);
        if (rangedWeapon != null) {
            if (maid.distanceToSqr(target) <= rangedWeapon.rangeSquared()
                    && maid.hasLineOfSight(target)) {
                if (getRemainingRangedCooldown(maid.getUUID()) > 0) {
                    maid.getMoveControl().setWantedPosition(maid.getX(), maid.getY(), maid.getZ(), 0.0);
                    return;
                }
                if (fireArrow(maid, target, rangedWeapon)) {
                    rangedCooldowns.put(maid.getUUID(), rangedWeapon.cooldownTicks());
                    advance(execution);
                    return;
                }
            }
        }

        if (maid.distanceToSqr(target) <= ATTACK_RANGE_SQUARED) {
            maid.getNavigation().stop();
            maid.doHurtTarget(target);
            advance(execution);
            return;
        }

        if (execution.elapsedTicks > MAX_MOVE_TICKS) {
            cancel(maid, "attack approach timed out");
            return;
        }

        setMovementTarget(
                maid,
                target.getX(),
                target.getY(),
                target.getZ(),
                MAX_MOVEMENT_SPEED_MODIFIER
        );
    }

    private RangedWeapon findRangedWeapon(EntityMaid maid) {
        ItemStack mainHand = maid.getMainHandItem();
        RangedWeapon mainHandWeapon = createRangedWeapon(InteractionHand.MAIN_HAND, mainHand);
        if (mainHandWeapon != null) {
            return mainHandWeapon;
        }
        return createRangedWeapon(InteractionHand.OFF_HAND, maid.getOffhandItem());
    }

    private RangedWeapon createRangedWeapon(InteractionHand hand, ItemStack stack) {
        if (stack.getItem() instanceof BowItem) {
            return new RangedWeapon(hand, stack, 32.0 * 32.0, 20, 3.0F, true);
        }
        if (stack.getItem() instanceof CrossbowItem) {
            return new RangedWeapon(hand, stack, 40.0 * 40.0, 25, 3.15F, false);
        }
        return null;
    }

    /** Fires one arrow using the held ranged weapon and the maid's own inventory. */
    private boolean fireArrow(EntityMaid maid, LivingEntity target, RangedWeapon rangedWeapon) {
        ItemStackHandler inventory = maid.getMaidInv();
        ItemStack ammunition = ItemStack.EMPTY;
        for (int slot = 0; slot < inventory.getSlots(); slot++) {
            ItemStack candidate = inventory.getStackInSlot(slot);
            if (!candidate.isEmpty() && candidate.getItem() instanceof ArrowItem) {
                ammunition = candidate;
                break;
            }
        }
        if (ammunition.isEmpty()) {
            return false;
        }

        ItemStack projectileStack = ammunition.copyWithCount(1);
        AbstractArrow projectile = ((ArrowItem) projectileStack.getItem()).createArrow(
                maid.level(), projectileStack, maid
        );
        projectile.setOwner(maid);
        net.minecraft.world.phys.Vec3 aim = target.getBoundingBox().getCenter()
                .subtract(maid.getEyePosition());
        float velocity = rangedWeapon.projectileVelocity();
        projectile.shoot(aim.x, aim.y, aim.z, velocity, 1.0F);
        if (!maid.level().addFreshEntity(projectile)) {
            return false;
        }

        boolean infinity = rangedWeapon.infinityAllowed() && ammunition.is(Items.ARROW)
                && EnchantmentHelper.getItemEnchantmentLevel(
                        Enchantments.INFINITY_ARROWS, rangedWeapon.stack()
                ) > 0;
        if (!infinity) {
            ammunition.shrink(1);
        }
        EquipmentSlot equipmentSlot = rangedWeapon.hand() == InteractionHand.MAIN_HAND
                ? EquipmentSlot.MAINHAND : EquipmentSlot.OFFHAND;
        rangedWeapon.stack().hurtAndBreak(
                1, maid, brokenEntity -> brokenEntity.broadcastBreakEvent(equipmentSlot)
        );
        return true;
    }

    private record RangedWeapon(
            InteractionHand hand,
            ItemStack stack,
            double rangeSquared,
            int cooldownTicks,
            float projectileVelocity,
            boolean infinityAllowed
    ) {
    }

    private boolean isLiveWaypointSafe(
            EntityMaid maid,
            CombatObservation observation,
            CombatActionSequence.ActionStep step
    ) {
        TerrainObservation.Cell cell = observation.terrain().cellAt(
                step.gridX(), step.gridZ()
        );
        if (cell == null || !cell.hasGround() || !cell.standable()) {
            return false;
        }

        double x = observation.terrain().centerX() + step.gridX() + 0.5;
        double y = cell.groundY() + 1.0;
        double z = observation.terrain().centerZ() + step.gridZ() + 0.5;
        BlockPos groundPos = BlockPos.containing(x, y - 0.1, z);
        BlockState groundState = maid.level().getBlockState(groundPos);
        if (groundState.getCollisionShape(maid.level(), groundPos).isEmpty()) {
            return false;
        }
        BlockPos feetPos = groundPos.above();
        BlockPos headPos = feetPos.above();
        if (maid.level().getFluidState(feetPos).is(FluidTags.LAVA)
                || maid.level().getFluidState(headPos).is(FluidTags.LAVA)) {
            return false;
        }

        AABB destination = new AABB(
                x - maid.getBbWidth() * 0.5, y, z - maid.getBbWidth() * 0.5,
                x + maid.getBbWidth() * 0.5, y + maid.getBbHeight(),
                z + maid.getBbWidth() * 0.5
        );
        return maid.level().noCollision(maid, destination);
    }

    private LivingEntity findTarget(EntityMaid maid, UUID targetUuid) {
        if (targetUuid == null) {
            return null;
        }
        if (maid.level() instanceof ServerLevel serverLevel
                && serverLevel.getEntity(targetUuid) instanceof LivingEntity target) {
            return target;
        }
        return null;
    }

    private void advance(Execution execution) {
        execution.stepIndex++;
        execution.elapsedTicks = 0;
        execution.moveProgressSampleTicks = 0;
        execution.moveProgressSampleStartDistance = Double.NaN;
    }

    private void finish(EntityMaid maid, Execution execution) {
        executions.remove(maid.getUUID());
        execution.restoreOwnerFollowTeleport();
        maid.getNavigation().stop();
        maid.getBrain().eraseMemory(MemoryModuleType.WALK_TARGET);
        maid.getBrain().eraseMemory(MemoryModuleType.ATTACK_TARGET);
        maid.getMoveControl().setWantedPosition(
                maid.getX(), maid.getY(), maid.getZ(), 0.0
        );
        CombatObservation nextObservation = CombatObservation.capture(maid);
        CombatRewardTracker.INSTANCE.recordResourceConsumption(
                execution.observation.maid(), nextObservation.maid()
        );
        double formationReward = CombatRewardTracker.calculateFormationReward(
                execution.observation,
                nextObservation
        );
        long movementActionCount = execution.sequence.steps().stream()
                .filter(step -> step.actionType() == CombatActionSequence.ActionType.MOVE_TO_CELL)
                .count();
        double movementPenalty = movementActionCount
                * MaidMindConfig.REWARD_MOVE_ACTION_PENALTY.get();
        boolean hostileObserved = execution.observation.nearbyEntities().stream()
                .anyMatch(CombatObservation.EntityObservation::hostile);
        boolean attackActionSelected = execution.sequence.steps().stream()
                .anyMatch(step -> step.actionType()
                        == CombatActionSequence.ActionType.ATTACK_TARGET);
        double noAttackPenalty = hostileObserved && !attackActionSelected
                ? MaidMindConfig.REWARD_NO_ATTACK_WITH_HOSTILE_PENALTY.get()
                : 0.0;
        CombatRewardTracker.CombatReward sequenceReward =
                CombatRewardTracker.INSTANCE.drain(maid.getUUID());
        double breakContactReward = CombatRewardTracker.calculateBreakContactReward(
                execution.observation,
                nextObservation,
                sequenceReward.damageReceived()
        );
        double reward = sequenceReward.totalReward()
                + formationReward
                + movementPenalty
                + noAttackPenalty
                + breakContactReward;
        try {
            CombatSequenceRecorder.INSTANCE.record(new CombatSequenceExperience(
                    maid.getUUID(),
                    execution.observation.gameTime(),
                    execution.observation,
                    execution.sequence.steps(),
                    reward,
                    nextObservation,
                    false
            ));
            MaidMind.LOGGER.info(
                    "[UnifiedPolicy] Sequence executed: maid={} reward={} elapsedTicks={}",
                    maid.getUUID(), reward, execution.totalTicks
            );
            MaidMind.LOGGER.debug(
                    "[UnifiedPolicy] Formation reward: maid={} reward={}",
                    maid.getUUID(), formationReward
            );
            MaidMind.LOGGER.debug(
                    "[UnifiedPolicy] Movement action cost: maid={} actions={} penalty={}",
                    maid.getUUID(), movementActionCount, movementPenalty
            );
            MaidMind.LOGGER.debug(
                    "[UnifiedPolicy] Engagement reward: maid={} hostileObserved={} attackActionSelected={} penalty={}",
                    maid.getUUID(), hostileObserved, attackActionSelected, noAttackPenalty
            );
            MaidMind.LOGGER.debug(
                    "[UnifiedPolicy] Break-contact reward: maid={} damageReceived={} reward={}",
                    maid.getUUID(), sequenceReward.damageReceived(), breakContactReward
            );
        } catch (RuntimeException exception) {
            MaidMind.LOGGER.error(
                    "[UnifiedPolicy] Failed to record executed sequence: maid={}",
                    maid.getUUID(), exception
            );
        }
    }

    private void cancel(EntityMaid maid, String reason) {
        if (maid != null) {
            maid.stopUsingItem();
            maid.getNavigation().stop();
            maid.getBrain().eraseMemory(MemoryModuleType.WALK_TARGET);
            maid.getBrain().eraseMemory(MemoryModuleType.ATTACK_TARGET);
            maid.getMoveControl().setWantedPosition(
                    maid.getX(), maid.getY(), maid.getZ(), 0.0
            );
            cancel(maid.getUUID(), reason);
        }
    }

    private void cancel(UUID maidUuid, String reason) {
        Execution execution = executions.remove(maidUuid);
        if (execution != null) {
            execution.restoreOwnerFollowTeleport();
            execution.maid.stopUsingItem();
            rangedCooldowns.remove(maidUuid);
            double discardedReward = CombatRewardTracker.INSTANCE.drain(maidUuid).totalReward();
            MaidMind.LOGGER.warn(
                    "[UnifiedPolicy] Sequence cancelled: maid={} step={}/{} reason={} discardedReward={}",
                    maidUuid, execution.stepIndex + 1,
                    execution.sequence.steps().size(), reason, discardedReward
            );
        }
    }

    public void onMaidUnloaded(UUID maidUuid) {
        cancel(maidUuid, "maid unloaded");
        rangedCooldowns.remove(maidUuid);
    }

    public void clear() {
        for (Execution execution : executions.values()) {
            execution.restoreOwnerFollowTeleport();
            execution.maid.stopUsingItem();
        }
        for (UUID maidUuid : executions.keySet()) {
            CombatRewardTracker.INSTANCE.drain(maidUuid);
        }
        executions.clear();
        rangedCooldowns.clear();
    }

    private static final class Execution {
        private final CombatObservation observation;
        private final CombatActionSequence sequence;
        private UUID selectedTargetUuid;
        private int stepIndex;
        private int elapsedTicks;
        private int totalTicks;
        private int moveProgressSampleTicks;
        private double moveProgressSampleStartDistance = Double.NaN;
        private final boolean ownerFollowTeleportSuppressed;
        private final net.minecraft.core.BlockPos originalRestrictCenter;
        private final float originalRestrictRadius;

        private Execution(
                EntityMaid maid,
                CombatObservation observation,
                CombatActionSequence sequence
        ) {
            this.maid = maid;
            this.observation = observation;
            this.sequence = sequence;
            for (CombatActionSequence.ActionStep step : sequence.steps()) {
                if (step.actionType() == CombatActionSequence.ActionType.ATTACK_TARGET
                        && step.targetIndex() < observation.nearbyEntities().size()) {
                    this.selectedTargetUuid = observation.nearbyEntities()
                            .get(step.targetIndex()).uuid();
                    break;
                }
            }
            this.originalRestrictCenter = maid.getRestrictCenter();
            this.originalRestrictRadius = maid.getRestrictRadius();
            this.ownerFollowTeleportSuppressed = true;
        }

        private final EntityMaid maid;

        private void suppressOwnerFollowTeleport() {
            if (ownerFollowTeleportSuppressed) {
                maid.restrictTo(originalRestrictCenter, 1024);
            }
        }

        private void restoreOwnerFollowTeleport() {
            if (ownerFollowTeleportSuppressed) {
                maid.restrictTo(
                        originalRestrictCenter,
                        Math.round(originalRestrictRadius)
                );
            }
        }
    }
}
