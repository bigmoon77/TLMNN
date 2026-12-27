package com.bigmoon77.maidmind.integration.tlm;

import com.bigmoon77.maidmind.MaidMind;
import com.bigmoon77.maidmind.command.LearningModeCommand;
import com.bigmoon77.maidmind.command.CommanderDebugCommand;
import com.bigmoon77.maidmind.command.MaidRespawnCommand;
import com.bigmoon77.maidmind.commander.ArenaController;
import com.bigmoon77.maidmind.commander.CommanderController;
import com.bigmoon77.maidmind.commander.CommanderNn2History;
import com.bigmoon77.maidmind.commander.CommanderOutcomeStats;
import com.bigmoon77.maidmind.commander.MovementArenaStats;
import com.bigmoon77.maidmind.commander.NeuralCommander;
import com.bigmoon77.maidmind.commander.RuleCommander;
import com.github.tartaricacid.touhoulittlemaid.entity.item.EntityTombstone;
import com.github.tartaricacid.touhoulittlemaid.entity.passive.EntityMaid;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.projectile.Arrow;
import net.minecraft.world.phys.EntityHitResult;
import net.minecraftforge.event.RegisterCommandsEvent;
import net.minecraftforge.event.TickEvent;
import net.minecraftforge.event.entity.EntityJoinLevelEvent;
import net.minecraftforge.event.entity.EntityLeaveLevelEvent;
import net.minecraftforge.event.entity.ProjectileImpactEvent;
import net.minecraftforge.event.entity.living.LivingDeathEvent;
import net.minecraftforge.event.entity.living.LivingEntityUseItemEvent;
import net.minecraftforge.event.entity.living.LivingHurtEvent;
import net.minecraftforge.event.entity.living.ShieldBlockEvent;
import net.minecraftforge.event.server.ServerStartedEvent;
import net.minecraftforge.event.server.ServerStoppingEvent;
import net.minecraftforge.eventbus.api.SubscribeEvent;

public final class MaidMindTlmEvents {
    @SubscribeEvent
    public void onRegisterCommands(RegisterCommandsEvent event) {
        LearningModeCommand.register(event);
        MaidRespawnCommand.register(event);
        CommanderDebugCommand.register(event);
    }

    @SubscribeEvent
    public void onServerStarted(ServerStartedEvent event) {
        LearningModeController.initialize(event.getServer());
        MaidRespawnModeController.initialize(event.getServer());
        MaidRespawnController.INSTANCE.clear();
        CombatExperienceStorage.load(event.getServer());
        CombatSequenceExperienceStorage.initialize(event.getServer());
        LearningTrainingManager.INSTANCE.initialize(event.getServer());
        ServerTickPerformanceMonitor.INSTANCE.initialize(event.getServer());
        UnifiedCombatInferenceRuntime.INSTANCE.start(event.getServer());
        CommanderController.INSTANCE.initialize(event.getServer());
    }

    @SubscribeEvent
    public void onServerStopping(ServerStoppingEvent event) {
        LearningTrainingManager.INSTANCE.stop();
        ServerTickPerformanceMonitor.INSTANCE.clear();
        MaidRespawnController.INSTANCE.clear();
        LearningModeController.clear();
        MaidRespawnModeController.clear();
        UnifiedCombatInferenceRuntime.INSTANCE.stop();
        CombatSequenceDemonstrationRecorder.INSTANCE.clear();
        CombatExperienceStorage.close();
        CombatSequenceExperienceStorage.close();
        CommanderController.INSTANCE.clear();
        CommanderOutcomeStats.INSTANCE.clear();
        MovementArenaStats.INSTANCE.clear(
                event.getServer() == null ? 0L : event.getServer().overworld().getGameTime());
    }

    @SubscribeEvent
    public void onEntityJoinLevel(EntityJoinLevelEvent event) {
        if (event.getLevel().isClientSide()) {
            return;
        }

        if (event.getEntity() instanceof EntityTombstone tombstone
                && MaidRespawnController.INSTANCE.suppressTombstone(tombstone)) {
            event.setCanceled(true);
            return;
        }

        if (event.getEntity() instanceof EntityMaid maid) {
            MaidObservationManager.INSTANCE.onMaidLoaded(maid);
        }
    }

    @SubscribeEvent
    public void onEntityLeaveLevel(EntityLeaveLevelEvent event) {
        if (event.getLevel().isClientSide() || !(event.getEntity() instanceof EntityMaid maid)) {
            return;
        }

        MaidMind.LOGGER.info(
                "[CombatReward] Maid entity leaving level: maid={} health={} alive={} removed={} removalReason={}",
                maid.getUUID(),
                maid.getHealth(),
                maid.isAlive(),
                maid.isRemoved(),
                maid.getRemovalReason()
        );

        UnifiedCombatInferenceRuntime.INSTANCE.onMaidUnloaded(maid.getUUID());
        CombatExperienceRecorder.INSTANCE.cancel(maid.getUUID());
        CombatSequenceDemonstrationRecorder.INSTANCE.cancel(maid);
        MaidObservationManager.INSTANCE.onMaidUnloaded(maid);
        CommanderController.INSTANCE.onMaidRemoved(maid.getUUID());
    }

    @SubscribeEvent
    public void onShieldBlock(ShieldBlockEvent event) {
        LivingEntity blocker = event.getEntity();
        if (blocker.level().isClientSide() || !(blocker instanceof EntityMaid maid)) return;
        float blockedDamage = event.getBlockedDamage();
        CombatRewardTracker.INSTANCE.recordShieldBlock(
                maid.getUUID(), blockedDamage, event.shieldTakesDamage()
        );
        CommanderOutcomeStats.INSTANCE.onShieldBlock(maid, blockedDamage);
        MaidMind.LOGGER.debug("[CombatReward] ShieldBlock: maid={} blockedDamage={} durabilityDamage={}",
                maid.getUUID(), blockedDamage, event.shieldTakesDamage());
    }

    @SubscribeEvent
    public void onLivingHurt(LivingHurtEvent event) {
        LivingEntity victim = event.getEntity();
        if (victim.level().isClientSide() || event.getAmount() <= 0.0F) {
            return;
        }

        if (event.getSource().getEntity() instanceof EntityMaid attacker) {
            CombatRewardTracker.INSTANCE.recordDamageDealt(attacker.getUUID(), event.getAmount());
            CommanderOutcomeStats.INSTANCE.onDamageDealt(attacker, victim, event.getAmount());
            CommanderNn2History.recordDamageDealt(attacker, event.getAmount());
            if (victim instanceof net.minecraft.world.entity.monster.Enemy) {
                int coordinatedMaids = CombatRewardTracker.INSTANCE.recordCoordinatedDamage(
                        victim.getUUID(), attacker.getUUID(), event.getAmount()
                );
                if (coordinatedMaids > 0) {
                    MaidMind.LOGGER.debug(
                            "[CombatReward] CoordinatedDamage: target={} attacker={} participants={} amount={}",
                            victim.getUUID(), attacker.getUUID(), coordinatedMaids, event.getAmount()
                    );
                }
            }
            MaidMind.LOGGER.debug(
                    "[CombatReward] DamageDealt: maid={} target={} targetType={} amount={}",
                    attacker.getUUID(),
                    victim.getUUID(),
                    victim.getType(),
                    event.getAmount()
            );
        }

        if (victim instanceof EntityMaid maid) {
            CombatRewardTracker.INSTANCE.recordDamageReceived(maid.getUUID(), event.getAmount());
            net.minecraft.world.entity.Entity damageSourceEntity = event.getSource().getEntity();
            if (!(damageSourceEntity instanceof net.minecraft.world.entity.LivingEntity)
                    && event.getSource().getDirectEntity() instanceof net.minecraft.world.entity.LivingEntity direct) {
                damageSourceEntity = direct;
            }
            CommanderOutcomeStats.INSTANCE.onDamageTaken(maid, event.getAmount(), damageSourceEntity);
            CommanderNn2History.recordDamageTaken(maid, event.getAmount());
            MaidMind.LOGGER.debug(
                    "[CombatReward] DamageReceived: maid={} attacker={} attackerType={} amount={}",
                    maid.getUUID(),
                    event.getSource().getEntity() == null ? "environment" : event.getSource().getEntity().getUUID(),
                    event.getSource().getEntity() == null ? "environment" : event.getSource().getEntity().getType(),
                    event.getAmount()
            );
        }
    }

    @SubscribeEvent
    public void onLivingDeath(LivingDeathEvent event) {
        LivingEntity victim = event.getEntity();
        if (victim.level().isClientSide()) {
            return;
        }

        MaidMind.LOGGER.info(
                "[CombatReward] LivingDeathEvent received: entity={} entityType={} maid={}",
                victim.getUUID(),
                victim.getType(),
                victim instanceof EntityMaid
        );

        if (event.getSource().getEntity() instanceof EntityMaid attacker) {
            CombatRewardTracker.INSTANCE.recordDefeat(attacker.getUUID());
            if (ArenaController.INSTANCE.isRegisteredArenaEnemy(victim)) {
                CommanderOutcomeStats.INSTANCE.onKill(attacker, victim);
            }
            if (victim instanceof net.minecraft.world.entity.monster.Enemy) {
                int coordinatedMaids = CombatRewardTracker.INSTANCE.recordCoordinatedDefeat(
                        victim.getUUID()
                );
                if (coordinatedMaids > 0) {
                    MaidMind.LOGGER.debug(
                            "[CombatReward] CoordinatedDefeat: target={} participants={}",
                            victim.getUUID(), coordinatedMaids
                    );
                }
            }
            MaidMind.LOGGER.debug(
                    "[CombatReward] Defeat: maid={} target={} targetType={}",
                    attacker.getUUID(),
                    victim.getUUID(),
                    victim.getType()
            );
        }

        if (victim instanceof EntityMaid maid) {
            UnifiedCombatInferenceRuntime.INSTANCE.onMaidUnloaded(maid.getUUID());
            CombatRewardTracker.INSTANCE.recordDeath(maid.getUUID());
            CommanderOutcomeStats.INSTANCE.onMaidDeath(maid);
            CombatExperienceRecorder.INSTANCE.onMaidDeath(maid.getUUID());
            CombatSequenceDemonstrationRecorder.INSTANCE.onMaidDeath(maid);
            MaidRespawnController.INSTANCE.onMaidDeath(maid);
            MaidMind.LOGGER.info(
                    "[CombatReward] Death: maid={} source={} sourceType={}",
                    maid.getUUID(),
                    event.getSource().getEntity() == null ? "environment" : event.getSource().getEntity().getUUID(),
                    event.getSource().getEntity() == null ? "environment" : event.getSource().getEntity().getType()
            );
        }
    }

    /** Ordered ranged shots that hit a registered arena enemy (spot-check metric). */
    @SubscribeEvent
    public void onProjectileImpact(ProjectileImpactEvent event) {
        if (event.getEntity().level().isClientSide()) return;
        if (!(event.getProjectile() instanceof Arrow arrow)) return;
        if (!arrow.getPersistentData().getBoolean(CommanderController.COMMANDER_ARROW_TAG)) return;
        if (!(event.getRayTraceResult() instanceof EntityHitResult hit)) return;
        if (!ArenaController.INSTANCE.isRegisteredArenaEnemy(hit.getEntity())) return;
        if (arrow.getOwner() instanceof EntityMaid maid) {
            CommanderOutcomeStats.INSTANCE.onShotHit(maid);
        }
    }

    /** Food actually eaten by a maid (heal consumables). */
    @SubscribeEvent
    public void onItemUseFinish(LivingEntityUseItemEvent.Finish event) {
        if (event.getEntity().level().isClientSide()) return;
        if (event.getEntity() instanceof EntityMaid maid) {
            CommanderOutcomeStats.INSTANCE.onFoodUsed(maid, event.getItem());
        }
    }

    @SubscribeEvent
    public void onServerTick(TickEvent.ServerTickEvent event) {
        if (event.phase == TickEvent.Phase.START) {
            ServerTickPerformanceMonitor.INSTANCE.onTickStart(event.getServer());
            return;
        }

        if (event.phase == TickEvent.Phase.END) {
            MaidObservationManager.INSTANCE.tick();
            MaidRespawnController.INSTANCE.tick();
            CombatExperienceRecorder.INSTANCE.tick();
            InitialCombatPolicy.INSTANCE.tick();
            CombatSequenceDemonstrationRecorder.INSTANCE.tick();
            LearningTrainingManager.INSTANCE.tick(event.getServer());
            UnifiedCombatInferenceRuntime.INSTANCE.tick(event.getServer());
            ArenaController.INSTANCE.tick(event.getServer());
            RuleCommander.INSTANCE.tick(event.getServer());
            NeuralCommander.INSTANCE.tick(event.getServer());
            CommanderController.INSTANCE.tick();
            CommanderOutcomeStats.INSTANCE.tick(event.getServer());
            ServerTickPerformanceMonitor.INSTANCE.onTickEnd(event.getServer());
        }
    }
}
