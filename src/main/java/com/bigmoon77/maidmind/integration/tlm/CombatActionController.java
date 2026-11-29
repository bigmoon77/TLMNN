package com.bigmoon77.maidmind.integration.tlm;

import com.github.tartaricacid.touhoulittlemaid.api.task.IAttackTask;
import com.github.tartaricacid.touhoulittlemaid.entity.passive.EntityMaid;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.ai.memory.MemoryModuleType;
import net.minecraft.world.entity.ai.memory.WalkTarget;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;

import java.util.Comparator;
import java.util.UUID;

/**
 * Validates and applies the initial combat action space.
 *
 * This controller is an explicit API. It does not take over TLM task behavior
 * or choose actions automatically; a policy must call execute() on the server
 * thread when it is ready to control a maid.
 */
public final class CombatActionController {
    public static final CombatActionController INSTANCE = new CombatActionController();

    private static final double MOVEMENT_SPEED = 1.0;
    private static final double TARGET_SEARCH_RADIUS = CombatObservation.DEFAULT_ENTITY_RADIUS;

    private CombatActionController() {
    }

    /**
     * Applies one action and starts its reward/observation transition if valid.
     */
    public CombatActionResult execute(
            EntityMaid maid,
            CombatAction action,
            UUID targetUuid
    ) {
        if (maid == null || maid.isRemoved() || !maid.isAlive()) {
            return CombatActionResult.MAID_UNAVAILABLE;
        }
        if (CombatExperienceRecorder.INSTANCE.hasPendingStep(maid.getUUID())) {
            return CombatActionResult.EXPERIENCE_STEP_ALREADY_PENDING;
        }
        if (action == null) {
            throw new IllegalArgumentException("action must not be null");
        }

        if (action != CombatAction.HOLD && !maid.canBrainMoving()) {
            return CombatActionResult.MAID_CANNOT_MOVE;
        }

        LivingEntity target = null;
        if (action != CombatAction.HOLD) {
            if (!(maid.getTask() instanceof IAttackTask attackTask)) {
                return CombatActionResult.ACTION_NOT_SUPPORTED_BY_TASK;
            }
            if (targetUuid == null) {
                return CombatActionResult.TARGET_REQUIRED;
            }

            target = findTarget(maid, targetUuid);
            if (target == null) {
                return CombatActionResult.TARGET_NOT_FOUND;
            }
            if (!target.isAlive() || !attackTask.canAttack(maid, target)) {
                return CombatActionResult.TARGET_INVALID;
            }
        }

        CombatObservation observation = CombatObservation.capture(maid);
        CombatActionResult result = apply(maid, action, target, observation);
        if (result != CombatActionResult.ACCEPTED) {
            return result;
        }

        if (!CombatExperienceRecorder.INSTANCE.begin(maid, observation, action)) {
            return CombatActionResult.EXPERIENCE_STEP_ALREADY_PENDING;
        }

        return CombatActionResult.ACCEPTED;
    }

    private CombatActionResult apply(
            EntityMaid maid,
            CombatAction action,
            LivingEntity target,
            CombatObservation observation
    ) {
        switch (action) {
            case HOLD -> {
                maid.getBrain().eraseMemory(MemoryModuleType.WALK_TARGET);
                maid.getBrain().eraseMemory(MemoryModuleType.ATTACK_TARGET);
                maid.getNavigation().stop();
                return CombatActionResult.ACCEPTED;
            }
            case APPROACH_TARGET -> {
                maid.getBrain().eraseMemory(MemoryModuleType.ATTACK_TARGET);
                maid.getBrain().setMemory(
                        MemoryModuleType.WALK_TARGET,
                        new WalkTarget(target, (float) MOVEMENT_SPEED, 1)
                );
                return CombatActionResult.ACCEPTED;
            }
            case RETREAT_FROM_TARGET -> {
                maid.getBrain().eraseMemory(MemoryModuleType.ATTACK_TARGET);
                return retreat(maid, target, observation.terrain())
                        ? CombatActionResult.ACCEPTED
                        : CombatActionResult.NO_SAFE_RETREAT_POSITION;
            }
            case ATTACK_TARGET -> {
                maid.getBrain().setMemory(MemoryModuleType.ATTACK_TARGET, target);
                maid.getBrain().setMemory(
                        MemoryModuleType.WALK_TARGET,
                        new WalkTarget(target, (float) MOVEMENT_SPEED, 1)
                );
                return CombatActionResult.ACCEPTED;
            }
            default -> throw new IllegalStateException("Unhandled combat action: " + action);
        }
    }

    private boolean retreat(
            EntityMaid maid,
            LivingEntity target,
            TerrainObservation terrain
    ) {
        double targetX = target.getX() - maid.getX();
        double targetZ = target.getZ() - maid.getZ();
        double length = Math.sqrt(targetX * targetX + targetZ * targetZ);
        if (length < 0.001) {
            return false;
        }

        double directionX = -targetX / length;
        double directionZ = -targetZ / length;

        TerrainObservation.Cell destination = terrain.cells().stream()
                .filter(TerrainObservation.Cell::standable)
                .filter(cell -> cell.heightDelta() >= -1 && cell.heightDelta() <= 1)
                .filter(cell -> cell.offsetX() * directionX + cell.offsetZ() * directionZ > 0.0)
                .max(Comparator.comparingDouble((TerrainObservation.Cell cell) -> {
                    double awayScore = cell.offsetX() * directionX + cell.offsetZ() * directionZ;
                    double lateralScore = Math.abs(
                            cell.offsetX() * directionZ - cell.offsetZ() * directionX
                    );
                    return awayScore - lateralScore * 0.25;
                }))
                .orElse(null);

        if (destination == null) {
            return false;
        }

        double destinationX = terrain.centerX() + destination.offsetX() + 0.5;
        double destinationY = destination.groundY() + 1.0;
        double destinationZ = terrain.centerZ() + destination.offsetZ() + 0.5;
        if (maid.distanceToSqr(destinationX, destinationY, destinationZ)
                > TARGET_SEARCH_RADIUS * TARGET_SEARCH_RADIUS) {
            return false;
        }

        maid.getBrain().setMemory(
                MemoryModuleType.WALK_TARGET,
                new WalkTarget(
                        new Vec3(destinationX, destinationY, destinationZ),
                        (float) MOVEMENT_SPEED,
                        0
                )
        );
        return true;
    }

    private LivingEntity findTarget(EntityMaid maid, UUID targetUuid) {
        AABB searchBounds = maid.getBoundingBox().inflate(TARGET_SEARCH_RADIUS);
        return maid.level().getEntitiesOfClass(
                        LivingEntity.class,
                        searchBounds,
                        candidate -> candidate.getUUID().equals(targetUuid)
                                && candidate != maid
                                && candidate.isAlive()
                )
                .stream()
                .findFirst()
                .orElse(null);
    }
}
