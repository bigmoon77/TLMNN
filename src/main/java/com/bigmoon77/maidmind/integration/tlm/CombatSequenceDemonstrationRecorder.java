package com.bigmoon77.maidmind.integration.tlm;

import com.bigmoon77.maidmind.MaidMind;
import com.bigmoon77.maidmind.config.MaidMindConfig;
import com.github.tartaricacid.touhoulittlemaid.entity.passive.EntityMaid;
import com.github.tartaricacid.touhoulittlemaid.api.task.IAttackTask;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.ai.memory.MemoryModuleType;
import net.minecraft.world.level.pathfinder.Node;
import net.minecraft.world.level.pathfinder.Path;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;

/**
 * Optional teacher-data collector for the unified policy.
 *
 * It observes the existing TLM melee navigation path and attack target as
 * demonstrations. It never issues movement or combat commands.
 */
public final class CombatSequenceDemonstrationRecorder {
    public static final CombatSequenceDemonstrationRecorder INSTANCE =
            new CombatSequenceDemonstrationRecorder();

    private static final int EXPERIENCE_WINDOW_TICKS = 20;

    private final Map<UUID, PendingSequence> pendingSequences = new HashMap<>();

    private CombatSequenceDemonstrationRecorder() {
    }

    public void tick() {
        boolean bootstrappingInitialPolicy = !UnifiedPolicyPaths.hasCheckpoint(
                MaidMindConfig.UNIFIED_POLICY_CHECKPOINT.get(),
                CombatSequenceExperienceStorage.getStoragePath()
        );
        if (!MaidMindConfig.ENABLE_UNIFIED_COMBAT_POLICY.get()
                || ((!MaidMindConfig.ENABLE_TLM_SEQUENCE_DEMONSTRATIONS.get()
                && !bootstrappingInitialPolicy)
                || MaidMindConfig.ENABLE_INITIAL_COMBAT_POLICY.get())) {
            clearPendingSequences();
            return;
        }

        for (EntityMaid maid : MaidObservationManager.INSTANCE.getTrackedMaids()) {
            PendingSequence pending = pendingSequences.get(maid.getUUID());
            if (pending != null) {
                if (!maid.isAlive()) {
                    finish(maid, pending, null, true);
                    continue;
                }
                if (maid.level().getGameTime() - pending.gameTime() >= EXPERIENCE_WINDOW_TICKS) {
                    finish(maid, pending, CombatObservation.capture(maid), false);
                }
            }
        }

        for (EntityMaid maid : MaidObservationManager.INSTANCE.getTrackedMaids()) {
            if (!maid.isAlive() || pendingSequences.containsKey(maid.getUUID())) {
                continue;
            }
            if (!(maid.getTask() instanceof IAttackTask)) {
                continue;
            }

            CombatObservation observation = CombatObservation.capture(maid);
            List<CombatActionSequence.ActionStep> actions =
                    captureDemonstrationActions(maid, observation);
            if (actions.isEmpty()) {
                continue;
            }

            CombatRewardTracker rewardTracker = CombatRewardTracker.INSTANCE;
            long rewardSequenceGeneration = -1L;
            if (!rewardTracker.isSequenceActive(maid.getUUID())) {
                rewardTracker.beginSequence(maid.getUUID());
                rewardSequenceGeneration = rewardTracker.getSequenceGeneration(maid.getUUID());
            }
            pendingSequences.put(
                    maid.getUUID(),
                    new PendingSequence(
                            maid.getUUID(),
                            observation.gameTime(),
                            observation,
                            actions,
                            rewardSequenceGeneration
                    )
            );
        }
    }

    public void onMaidDeath(EntityMaid maid) {
        PendingSequence pending = pendingSequences.remove(maid.getUUID());
        if (pending != null) {
            finish(maid, pending, null, true);
        }
    }

    public void cancel(EntityMaid maid) {
        PendingSequence pending = pendingSequences.remove(maid.getUUID());
        if (pending != null) {
            closeRewardWindowIfOwned(maid.getUUID(), pending);
        }
    }

    public void clear() {
        clearPendingSequences();
    }

    private void clearPendingSequences() {
        for (Map.Entry<UUID, PendingSequence> entry : pendingSequences.entrySet()) {
            closeRewardWindowIfOwned(entry.getKey(), entry.getValue());
        }
        pendingSequences.clear();
    }

    private void closeRewardWindowIfOwned(UUID maidUuid, PendingSequence pending) {
        if (pending.rewardSequenceGeneration() >= 0L
                && CombatRewardTracker.INSTANCE.getSequenceGeneration(maidUuid)
                == pending.rewardSequenceGeneration()) {
            CombatRewardTracker.INSTANCE.drain(maidUuid);
        }
    }

    private void finish(
            EntityMaid maid,
            PendingSequence pending,
            CombatObservation nextObservation,
            boolean terminal
    ) {
        pendingSequences.remove(maid.getUUID());
        CombatRewardTracker rewardTracker = CombatRewardTracker.INSTANCE;
        boolean ownsRewardWindow = pending.rewardSequenceGeneration() >= 0L
                && rewardTracker.getSequenceGeneration(maid.getUUID())
                == pending.rewardSequenceGeneration();
        if (ownsRewardWindow && nextObservation != null) {
            rewardTracker.recordResourceConsumption(
                    pending.observation().maid(), nextObservation.maid()
            );
        }
        double reward = ownsRewardWindow
                ? rewardTracker.drain(maid.getUUID()).totalReward()
                : 0.0;
        try {
            CombatSequenceExperience experience = new CombatSequenceExperience(
                    pending.maidUuid(),
                    pending.gameTime(),
                    pending.observation(),
                    pending.actions(),
                    reward,
                    nextObservation,
                    terminal
            );
            CombatSequenceRecorder.INSTANCE.record(experience);
        } catch (RuntimeException exception) {
            MaidMind.LOGGER.warn(
                    "[CombatSequenceDemo] Rejected invalid demonstration: maid={} gameTime={}",
                    pending.maidUuid(),
                    pending.gameTime(),
                    exception
            );
        }
    }

    private List<CombatActionSequence.ActionStep> captureDemonstrationActions(
            EntityMaid maid,
            CombatObservation observation
    ) {
        List<CombatActionSequence.ActionStep> actions = new ArrayList<>();
        Path path = maid.getNavigation().getPath();

        if (path != null && !path.isDone()) {
            int previousX = 0;
            int previousZ = 0;
            int startIndex = path.getNextNodeIndex();
            for (int nodeIndex = startIndex; nodeIndex < path.getNodeCount(); nodeIndex++) {
                if (actions.size() >= CombatActionSequence.MAX_STEPS - 2) {
                    break;
                }

                Node node = path.getNode(nodeIndex);
                int gridX = node.x - observation.terrain().centerX();
                int gridZ = node.z - observation.terrain().centerZ();

                if (gridX == previousX && gridZ == previousZ) {
                    continue;
                }
                if (gridX < -CombatActionSequence.GRID_RADIUS
                        || gridX > CombatActionSequence.GRID_RADIUS
                        || gridZ < -CombatActionSequence.GRID_RADIUS
                        || gridZ > CombatActionSequence.GRID_RADIUS) {
                    break;
                }

                int deltaX = Math.abs(gridX - previousX);
                int deltaZ = Math.abs(gridZ - previousZ);
                if (deltaX > 1 || deltaZ > 1 || (deltaX == 0 && deltaZ == 0)) {
                    break;
                }

                TerrainObservation.Cell cell = observation.terrain().cellAt(gridX, gridZ);
                if (cell == null || !cell.hasGround() || !cell.standable()) {
                    break;
                }

                actions.add(CombatActionSequence.ActionStep.moveToCell(gridX, gridZ));
                previousX = gridX;
                previousZ = gridZ;
            }
        }

        Optional<LivingEntity> attackTarget = maid.getBrain().getMemory(
                MemoryModuleType.ATTACK_TARGET
        );
        if (attackTarget.isPresent()
                && attackTarget.get().isAlive()
                && maid.getTask() instanceof IAttackTask attackTask) {
            LivingEntity target = attackTarget.get();
            int targetIndex = findEntitySlot(observation, target.getUUID());
            if (targetIndex >= 0) {
                if (attackTask.canAttack(maid, target)) {
                    actions.add(CombatActionSequence.ActionStep.attackTarget(targetIndex));
                } else if (actions.isEmpty()) {
                    actions.add(CombatActionSequence.ActionStep.waitTicks(5));
                }
            }
        }

        if (actions.isEmpty()) {
            return List.of();
        }

        actions.add(CombatActionSequence.ActionStep.endSequence());
        return List.copyOf(actions);
    }

    private int findEntitySlot(CombatObservation observation, UUID targetUuid) {
        int entityLimit = Math.min(
                observation.nearbyEntities().size(),
                CombatActionSequence.MAX_ENTITY_TARGETS
        );
        for (int index = 0; index < entityLimit; index++) {
            if (observation.nearbyEntities().get(index).uuid().equals(targetUuid)) {
                return index;
            }
        }
        return -1;
    }

    private record PendingSequence(
            UUID maidUuid,
            long gameTime,
            CombatObservation observation,
            List<CombatActionSequence.ActionStep> actions,
            long rewardSequenceGeneration
    ) {
        private PendingSequence {
            actions = List.copyOf(actions);
        }
    }
}
