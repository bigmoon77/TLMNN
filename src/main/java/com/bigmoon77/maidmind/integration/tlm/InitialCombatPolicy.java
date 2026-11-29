package com.bigmoon77.maidmind.integration.tlm;

import com.bigmoon77.maidmind.MaidMind;
import com.bigmoon77.maidmind.config.MaidMindConfig;
import com.github.tartaricacid.touhoulittlemaid.api.task.IAttackTask;
import com.github.tartaricacid.touhoulittlemaid.entity.passive.EntityMaid;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.phys.AABB;

import java.util.Comparator;
import java.util.List;
import java.util.UUID;

/**
 * Deterministic heuristic baseline used to validate the action/experience
 * pipeline before neural-network inference is introduced.
 *
 * This policy is opt-in and only controls maids with an IAttackTask.
 */
public final class InitialCombatPolicy {
    public static final InitialCombatPolicy INSTANCE = new InitialCombatPolicy();

    private static final int UPDATE_INTERVAL_TICKS = 20;
    private static final double TARGET_SEARCH_RADIUS = CombatObservation.DEFAULT_ENTITY_RADIUS;
    private static final double ATTACK_DISTANCE_SQUARED = 12.25;
    private static final double RETREAT_DISTANCE_SQUARED = 25.0;
    private static final float LOW_HEALTH_RATIO = 0.35F;

    private int tickCounter;

    private InitialCombatPolicy() {
    }

    /**
     * Evaluates loaded maids at a low frequency and submits at most one action
     * per maid while the previous experience step is still pending.
     */
    public void tick() {
        if (!MaidMindConfig.ENABLE_INITIAL_COMBAT_POLICY.get()) {
            return;
        }

        if (++tickCounter < UPDATE_INTERVAL_TICKS) {
            return;
        }
        tickCounter = 0;

        List<EntityMaid> maids = MaidObservationManager.INSTANCE.getTrackedMaids();
        for (EntityMaid maid : maids) {
            evaluate(maid);
        }
    }

    private void evaluate(EntityMaid maid) {
        if (maid.isRemoved() || !maid.isAlive()
                || !(maid.getTask() instanceof IAttackTask attackTask)
                || CombatExperienceRecorder.INSTANCE.hasPendingStep(maid.getUUID())) {
            return;
        }

        LivingEntity target = findTarget(maid, attackTask);
        if (target == null) {
            return;
        }

        double distanceSquared = maid.distanceToSqr(target);
        CombatAction action = chooseAction(maid, target, distanceSquared);
        UUID targetUuid = target.getUUID();

        CombatActionResult result = CombatActionController.INSTANCE.execute(
                maid,
                action,
                targetUuid
        );

        if (result == CombatActionResult.ACCEPTED) {
            MaidMind.LOGGER.info(
                    "[InitialCombatPolicy] Action accepted: maid={} action={} target={} distanceSquared={}",
                    maid.getUUID(),
                    action,
                    targetUuid,
                    String.format("%.2f", distanceSquared)
            );
        } else {
            MaidMind.LOGGER.debug(
                    "[InitialCombatPolicy] Action rejected: maid={} action={} target={} result={}",
                    maid.getUUID(),
                    action,
                    targetUuid,
                    result
            );
        }
    }

    private CombatAction chooseAction(
            EntityMaid maid,
            LivingEntity target,
            double distanceSquared
    ) {
        float healthRatio = maid.getHealth() / maid.getMaxHealth();
        if (healthRatio <= LOW_HEALTH_RATIO
                && distanceSquared <= RETREAT_DISTANCE_SQUARED) {
            return CombatAction.RETREAT_FROM_TARGET;
        }

        if (distanceSquared > ATTACK_DISTANCE_SQUARED
                || !maid.hasLineOfSight(target)) {
            return CombatAction.APPROACH_TARGET;
        }

        return CombatAction.ATTACK_TARGET;
    }

    private LivingEntity findTarget(EntityMaid maid, IAttackTask attackTask) {
        AABB searchBounds = maid.getBoundingBox().inflate(TARGET_SEARCH_RADIUS);
        return maid.level().getEntitiesOfClass(
                        LivingEntity.class,
                        searchBounds,
                        candidate -> candidate != maid
                                && candidate.isAlive()
                                && !maid.isAlliedTo(candidate)
                                && attackTask.canAttack(maid, candidate)
                )
                .stream()
                .min(Comparator.comparingDouble(candidate -> maid.distanceToSqr(candidate)))
                .orElse(null);
    }
}
