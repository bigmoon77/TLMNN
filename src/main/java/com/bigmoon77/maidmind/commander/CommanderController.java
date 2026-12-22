package com.bigmoon77.maidmind.commander;

import com.bigmoon77.maidmind.MaidMind;
import com.github.tartaricacid.touhoulittlemaid.entity.passive.EntityMaid;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.ai.memory.MemoryModuleType;
import net.minecraft.world.entity.ai.memory.WalkTarget;
import net.minecraft.world.phys.Vec3;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.item.Item;
import net.minecraft.world.item.ItemStack;
import net.minecraftforge.registries.ForgeRegistries;
import com.github.tartaricacid.touhoulittlemaid.entity.task.TaskManager;

import java.util.HashMap;
import java.util.Iterator;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;

/**
 * Owns commander orders independently of Brain memories. WALK_TARGET is only
 * a bridge into the existing TLM rule-based AI; on release we erase it only
 * when it still holds the value this controller wrote.
 */
public final class CommanderController {
    public static final CommanderController INSTANCE = new CommanderController();

    public enum Status { ACCEPTED, EXECUTING, COMPLETED, EXPIRED, CLEARED, INTERRUPTED, TARGET_LOST, MAID_UNAVAILABLE }

    public record OrderState(CommanderCommand command, Status status, Vec3 lastWrittenTarget, long updatedTick, int interruptions) {}

    /** Server-thread authoring map. Never read directly by client renderers. */
    private final Map<UUID, OrderState> orders = new HashMap<>();
    /**
     * Immutable snapshot of {@link #orders}, published on the server thread
     * after every mutation and read lock-free by client debug rendering.
     */
    private volatile Map<UUID, OrderState> ordersSnapshot = Map.of();
    /** Per-maid tick when the next TF bandage may finish its 14-tick use. */
    private final Map<UUID, Long> bandageReadyAt = new HashMap<>();
    private static final long BANDAGE_USE_TICKS = 14;
    private MinecraftServer server;

    private CommanderController() {}

    public void initialize(MinecraftServer server) { this.server = server; }
    public void clear() {
        orders.clear();
        ordersSnapshot = Map.of();
        bandageReadyAt.clear();
        server = null;
    }
    public Optional<OrderState> state(UUID maidUuid) {
        return Optional.ofNullable(ordersSnapshot.get(maidUuid));
    }
    public Map<UUID, OrderState> states() { return ordersSnapshot; }
    /** True while the maid still has a non-terminal commander order. */
    public boolean hasActiveOrder(UUID maidUuid) {
        OrderState state = ordersSnapshot.get(maidUuid);
        return state != null && !isTerminal(state.status());
    }

    private void putOrder(UUID maidUuid, OrderState state) {
        orders.put(maidUuid, state);
        publishOrders();
    }

    private void publishOrders() {
        ordersSnapshot = Map.copyOf(orders);
    }

    public Status issue(EntityMaid maid, CommanderCommand command) {
        if (maid == null || !maid.isAlive() || maid.isRemoved()) return Status.MAID_UNAVAILABLE;
        if (!maid.getUUID().equals(command.maidUuid())) throw new IllegalArgumentException("command maidUuid mismatch");
        releaseOwnedWalkTarget(maid);
        if (command.type() == CommanderCommand.Type.CLEAR) {
            putOrder(maid.getUUID(), new OrderState(command, Status.CLEARED, null, command.issuedTick(), 0));
            return Status.CLEARED;
        }
        if (command.type() == CommanderCommand.Type.HOLD) {
            maid.getNavigation().stop();
        }
        putOrder(maid.getUUID(), new OrderState(command, Status.ACCEPTED, null, command.issuedTick(), 0));
        apply(maid, command.issuedTick());
        return orders.get(maid.getUUID()).status();
    }

    /** Result of issuing an order, including whether an identical live order was kept. */
    public record IssueResult(Status status, CommanderCommand command, boolean keptExisting) {}

    /**
     * Issue an order unless the maid still has a live order with the same role,
     * target and destination (within 2 blocks). In that case the existing order
     * is kept untouched and only its expiry is extended, preventing high-rate
     * decisions from resetting execution every interval.
     */
    public IssueResult issueKeepIfSame(EntityMaid maid, CommanderCommand command) {
        if (maid == null || !maid.isAlive() || maid.isRemoved()) {
            return new IssueResult(Status.MAID_UNAVAILABLE, command, false);
        }
        if (!maid.getUUID().equals(command.maidUuid())) throw new IllegalArgumentException("command maidUuid mismatch");
        OrderState current = orders.get(maid.getUUID());
        if (current != null && !isTerminal(current.status())
                && isSameOrder(current.command(), command)) {
            long extendedExpiry = Math.max(current.command().expiresTick(), command.expiresTick());
            CommanderCommand extended = extendedExpiry == current.command().expiresTick()
                    ? current.command() : current.command().withExpiresTick(extendedExpiry);
            putOrder(maid.getUUID(), new OrderState(extended, current.status(),
                    current.lastWrittenTarget(), command.issuedTick(), current.interruptions()));
            return new IssueResult(current.status(), extended, true);
        }
        Status status = issue(maid, command);
        return new IssueResult(status, command, false);
    }

    private static boolean isSameOrder(CommanderCommand existing, CommanderCommand candidate) {
        if (existing.type() != candidate.type()) return false;
        if (!java.util.Objects.equals(existing.role(), candidate.role())) return false;
        if (!java.util.Objects.equals(existing.followTargetUuid(), candidate.followTargetUuid())) return false;
        if (existing.holdFire() != candidate.holdFire()) return false;
        Vec3 existingDest = existing.destination();
        Vec3 candidateDest = candidate.destination();
        if (existingDest == null && candidateDest == null) return true;
        if (existingDest == null || candidateDest == null) return false;
        return existingDest.distanceToSqr(candidateDest) <= 4.0;
    }

    public void onMaidRemoved(UUID maidUuid) {
        if (orders.remove(maidUuid) != null) publishOrders();
        bandageReadyAt.remove(maidUuid);
    }

    public void tick() {
        if (server == null || orders.isEmpty()) return;
        long now = server.overworld().getGameTime();
        Iterator<Map.Entry<UUID, OrderState>> it = orders.entrySet().iterator();
        while (it.hasNext()) {
            Map.Entry<UUID, OrderState> entry = it.next();
            OrderState state = entry.getValue();
            if (isTerminal(state.status())) continue;
            EntityMaid maid = findMaid(entry.getKey());
            if (maid == null) {
                entry.setValue(new OrderState(state.command(), Status.MAID_UNAVAILABLE, state.lastWrittenTarget(), now, state.interruptions()));
                publishOrders();
                continue;
            }
            if (now >= state.command().expiresTick()) {
                releaseOwnedWalkTarget(maid);
                entry.setValue(new OrderState(state.command(), Status.EXPIRED, null, now, state.interruptions()));
                publishOrders();
                continue;
            }
            apply(maid, now);
        }
    }

    private void apply(EntityMaid maid, long now) {
        OrderState state = orders.get(maid.getUUID());
        if (state == null || isTerminal(state.status())) return;
        CommanderCommand command = state.command();
        if (command.type() == CommanderCommand.Type.HOLD) {
            // Do not fight the existing AI every tick; HOLD only released our
            // own walk target at issue time. Survival behaviour may override.
            putOrder(maid.getUUID(), new OrderState(command, Status.EXECUTING, null, now, state.interruptions()));
            return;
        }
        if (command.type() == CommanderCommand.Type.ATTACK) {
            Entity targetEntity = maid.level() instanceof ServerLevel level
                    ? level.getEntity(command.followTargetUuid()) : null;
            if (!(targetEntity instanceof LivingEntity target) || !target.isAlive()
                    || !ArenaController.INSTANCE.isRegisteredTargetFor(maid, target)) {
                putOrder(maid.getUUID(), new OrderState(command, Status.TARGET_LOST, null, now, state.interruptions()));
                return;
            }
            TaskManager.findTask(new ResourceLocation("touhou_little_maid", "attack"))
                    .ifPresent(maid::setTask);
            maid.getBrain().setMemory(MemoryModuleType.ATTACK_TARGET, target);
            boolean ranged = "engage-ranged".equals(command.role());
            if (ranged) {
                equipRangedWeapon(maid);
            } else {
                equipWeapon(maid, false);
            }
            if (ranged) {
                maid.getLookControl().setLookAt(target);
                Vec3 firingPos = command.destination();
                if (firingPos != null && maid.position().distanceTo(firingPos) > 2.0) {
                    if (now % 10 == 0 || maid.getNavigation().isDone()) {
                        maid.getNavigation().moveTo(firingPos.x, firingPos.y, firingPos.z,
                                command.speedModifier());
                    }
                } else {
                    maid.getNavigation().stop();
                }
                if (!command.holdFire() && maid.distanceTo(target) <= 20.0
                        && maid.hasLineOfSight(target)) {
                    ItemStack held = maid.getMainHandItem();
                    int interval = TfGunSupport.isTfFirearm(held)
                            ? TfGunSupport.fireIntervalTicks(held) : 25;
                    if (now % Math.max(1, interval) == 0) {
                        fireRanged(maid, target, held);
                    }
                }
                putOrder(maid.getUUID(), new OrderState(command, Status.EXECUTING, firingPos, now, state.interruptions()));
                return;
            }
            // TLM attack task alone does not close distance reliably for
            // debug-spawned maids (schedule/home behaviours compete), so
            // the execution layer drives pursuit and strikes directly.
            double dist = maid.distanceTo(target);
            if (dist > 2.0) {
                if (now % 10 == 0 || maid.getNavigation().isDone()) {
                    maid.getNavigation().moveTo(target, command.speedModifier());
                }
            } else if (!command.holdFire() && now % 15 == 0) {
                maid.getLookControl().setLookAt(target);
                maid.swing(net.minecraft.world.InteractionHand.MAIN_HAND);
                maid.doHurtTarget(target);
            }
            putOrder(maid.getUUID(), new OrderState(command, Status.EXECUTING, target.position(), now, state.interruptions()));
            return;
        }
        if (command.type() == CommanderCommand.Type.DEFEND) {
            maid.getNavigation().stop();
            LivingEntity threat = resolveThreat(maid, command);
            if (threat != null) maid.getLookControl().setLookAt(threat);
            equipWeapon(maid, false);
            if (maid.getOffhandItem().is(net.minecraft.world.item.Items.SHIELD)
                    && !maid.isUsingItem()) {
                maid.startUsingItem(net.minecraft.world.InteractionHand.OFF_HAND);
            }
            putOrder(maid.getUUID(), new OrderState(command, Status.EXECUTING,
                    threat != null ? threat.position() : null, now, state.interruptions()));
            return;
        }
        if (command.type() == CommanderCommand.Type.GUARD) {
            Vec3 post = command.destination();
            LivingEntity intruder = nearestEnemy(maid, post, 10.0);
            if (intruder != null) {
                equipWeapon(maid, false);
                if (maid.distanceTo(intruder) > 2.0) {
                    if (now % 10 == 0 || maid.getNavigation().isDone()) {
                        maid.getNavigation().moveTo(intruder, command.speedModifier());
                    }
                } else if (!command.holdFire() && now % 15 == 0) {
                    maid.getLookControl().setLookAt(intruder);
                    maid.swing(net.minecraft.world.InteractionHand.MAIN_HAND);
                    maid.doHurtTarget(intruder);
                }
            } else if (maid.position().distanceTo(post) > 1.5) {
                if (now % 10 == 0 || maid.getNavigation().isDone()) {
                    maid.getNavigation().moveTo(post.x, post.y, post.z, command.speedModifier());
                }
            } else {
                maid.getNavigation().stop();
            }
            putOrder(maid.getUUID(), new OrderState(command, Status.EXECUTING, post, now, state.interruptions()));
            return;
        }
        if (command.type() == CommanderCommand.Type.HEAL) {
            if (maid.getHealth() >= maid.getMaxHealth() && !maid.isUsingItem()) {
                bandageReadyAt.remove(maid.getUUID());
                equipWeapon(maid, false);
                putOrder(maid.getUUID(), new OrderState(command, Status.COMPLETED, null, now, state.interruptions()));
                return;
            }
            maid.getNavigation().stop();
            if (!maid.isUsingItem()) {
                ItemStack bandage = findAndEquipBandage(maid);
                if (bandage != null) {
                    long readyAt = bandageReadyAt.getOrDefault(maid.getUUID(), 0L);
                    if (now >= readyAt) {
                        applyBandageHeal(maid, now);
                    }
                    putOrder(maid.getUUID(), new OrderState(command, Status.EXECUTING, null, now, state.interruptions()));
                    return;
                }
                if (!equipFood(maid)) {
                    equipWeapon(maid, false);
                    putOrder(maid.getUUID(), new OrderState(command, Status.COMPLETED, null, now, state.interruptions()));
                    return;
                }
                maid.startUsingItem(net.minecraft.world.InteractionHand.MAIN_HAND);
            }
            putOrder(maid.getUUID(), new OrderState(command, Status.EXECUTING, null, now, state.interruptions()));
            return;
        }
        Vec3 destination = resolveDestination(maid, command);
        if (destination == null) {
            releaseOwnedWalkTarget(maid);
            putOrder(maid.getUUID(), new OrderState(command, Status.TARGET_LOST, null, now, state.interruptions()));
            return;
        }
        double arriveDist = Math.max(1.0, command.closeEnoughDist() + 0.5);
        if (command.targetMode() == CommanderCommand.TargetMode.FIXED
                && maid.position().distanceTo(destination) <= arriveDist) {
            MaidMind.LOGGER.info("[Commander] order completed: maid={} pos={} dest={} dist={}",
                    maid.getUUID(), maid.position(), destination, maid.position().distanceTo(destination));
            releaseOwnedWalkTarget(maid);
            putOrder(maid.getUUID(), new OrderState(command, Status.COMPLETED, null, now, state.interruptions()));
            return;
        }
        Optional<WalkTarget> current = maid.getBrain().getMemory(MemoryModuleType.WALK_TARGET);
        if (state.lastWrittenTarget() != null && current.isPresent()
                && !sameTarget(current.get(), state.lastWrittenTarget())) {
            // Existing TLM AI overwrote our bridge value. Record the
            // interruption, then reassert the order: a commander order that
            // yields permanently to idle wandering is not an order. Combat
            // and survival memories other than WALK_TARGET stay untouched.
            int interruptions = state.interruptions() + 1;
            if (interruptions == 1 || interruptions % 100 == 0) {
                MaidMind.LOGGER.info("[Commander] order interrupted by existing AI: maid={} command={} count={}",
                        maid.getUUID(), command.commandId(), interruptions);
            }
            state = new OrderState(command, Status.INTERRUPTED, state.lastWrittenTarget(), now, interruptions);
            putOrder(maid.getUUID(), state);
        }
        maid.getBrain().setMemory(MemoryModuleType.WALK_TARGET,
                new WalkTarget(destination, command.speedModifier(), command.closeEnoughDist()));
        // WALK_TARGET alone loses to schedule/follow behaviours that also
        // write it; drive navigation directly so the order actually moves
        // the maid. Reissued only when navigation has no path to roughly
        // the destination, to avoid path recalculation every tick.
        if (maid.getNavigation().isDone()) {
            maid.getNavigation().moveTo(destination.x, destination.y, destination.z,
                    command.speedModifier());
        }
        putOrder(maid.getUUID(), new OrderState(command, Status.EXECUTING, destination, now, state.interruptions()));
    }

    private LivingEntity resolveThreat(EntityMaid maid, CommanderCommand command) {
        if (command.followTargetUuid() != null
                && maid.level() instanceof ServerLevel level
                && level.getEntity(command.followTargetUuid()) instanceof LivingEntity target
                && target.isAlive()
                && ArenaController.INSTANCE.isRegisteredTargetFor(maid, target)) {
            return target;
        }
        return nearestEnemy(maid, maid.position(), 16.0);
    }

    private static LivingEntity nearestEnemy(EntityMaid maid, Vec3 center, double radius) {
        return maid.level().getEntitiesOfClass(LivingEntity.class,
                        new net.minecraft.world.phys.AABB(center, center).inflate(radius),
                        e -> (e instanceof net.minecraft.world.entity.monster.Enemy
                                || e.getType().getCategory()
                                        == net.minecraft.world.entity.MobCategory.MONSTER)
                                && e.isAlive() && !e.isRemoved()
                                && ArenaController.INSTANCE.isRegisteredTargetFor(maid, e))
                .stream().min(java.util.Comparator.comparingDouble(
                        e -> e.distanceToSqr(center))).orElse(null);
    }

    private static boolean equipFood(EntityMaid maid) {
        if (maid.getMainHandItem().isEdible()) return true;
        var inv = maid.getMaidInv();
        for (int i = 0; i < inv.getSlots(); i++) {
            var stack = inv.getStackInSlot(i);
            if (stack.isEdible()) {
                var current = maid.getMainHandItem();
                maid.setItemSlot(net.minecraft.world.entity.EquipmentSlot.MAINHAND, stack);
                inv.setStackInSlot(i, current);
                return true;
            }
        }
        return false;
    }

    private static void equipWeapon(EntityMaid maid, boolean ranged) {
        equipWeapon(maid, ranged ? rangedWeaponItem(maid) : meleeWeaponItem());
    }

    private static void equipWeapon(EntityMaid maid, Item wanted) {
        if (wanted == null || maid.getMainHandItem().is(wanted)) return;
        var inv = maid.getMaidInv();
        for (int i = 0; i < inv.getSlots(); i++) {
            var stack = inv.getStackInSlot(i);
            if (stack.is(wanted)) {
                var current = maid.getMainHandItem();
                maid.setItemSlot(net.minecraft.world.entity.EquipmentSlot.MAINHAND, stack);
                inv.setStackInSlot(i, current);
                return;
            }
        }
    }

    /**
     * Equip the primary ranged arm weapon, automatically switching to the
     * carried off-class secondary weapon once the primary's magazine is empty
     * and no matching ammo item remains. Main-hand changes are observed by
     * CommanderOutcomeStats weaponSwitchesByMaid.
     */
    private static void equipRangedWeapon(EntityMaid maid) {
        Item primary = rangedWeaponItem(maid);
        Item wanted = primary;
        boolean exhausted = false;
        if (isWeaponAmmoExhausted(maid, primary)) {
            ResourceLocation secondaryId =
                    ArenaController.INSTANCE.arenaSecondaryWeaponId(maid);
            if (secondaryId == null) {
                ResourceLocation primaryId = ForgeRegistries.ITEMS.getKey(primary);
                secondaryId = primaryId == null
                        ? null : ArenaController.resolveSecondaryWeaponId(primaryId);
            }
            Item secondary = secondaryId == null ? null : ForgeRegistries.ITEMS.getValue(secondaryId);
            if (secondary != null && !secondary.equals(primary)
                    && findWeaponStack(maid, secondary) != null) {
                wanted = secondary;
                exhausted = true;
            }
        }
        boolean switching = exhausted && !maid.getMainHandItem().is(wanted);
        equipWeapon(maid, wanted);
        if (switching && maid.getMainHandItem().is(wanted)) {
            MaidMind.LOGGER.info(
                    "[Commander] ranged weapon switch: maid={} primary={} exhausted=true secondary={}",
                    maid.getUUID(), ForgeRegistries.ITEMS.getKey(primary),
                    ForgeRegistries.ITEMS.getKey(wanted));
        }
    }

    private static boolean isWeaponAmmoExhausted(EntityMaid maid, Item weapon) {
        ItemStack stack = findWeaponStack(maid, weapon);
        if (stack == null || stack.isEmpty()) return false;
        return !TfGunSupport.hasUsableAmmo(maid, stack);
    }

    /** Find the held or inventory stack of a weapon item, or null when absent. */
    private static ItemStack findWeaponStack(EntityMaid maid, Item weapon) {
        if (weapon == null) return null;
        if (maid.getMainHandItem().is(weapon)) return maid.getMainHandItem();
        var inv = maid.getMaidInv();
        for (int i = 0; i < inv.getSlots(); i++) {
            ItemStack stack = inv.getStackInSlot(i);
            if (stack.is(weapon)) return stack;
        }
        return null;
    }

    /** Default TF melee weapon with a vanilla fallback when the optional jar is absent. */
    private static Item meleeWeaponItem() {
        return ArenaController.itemOrDefault(ArenaController.DEFAULT_MELEE_WEAPON,
                net.minecraft.world.item.Items.IRON_SWORD);
    }

    /**
     * Arena arm weapon when configured for this maid, otherwise the default
     * ResurrectTF beam rifle (or vanilla bow when the optional jar is absent).
     * An explicit arena arm of minecraft:bow remains selectable.
     */
    private static Item rangedWeaponItem(EntityMaid maid) {
        ResourceLocation armId = ArenaController.INSTANCE.arenaArmWeaponId(maid);
        if (armId != null) {
            Item armItem = ForgeRegistries.ITEMS.getValue(armId);
            if (armItem != null) return armItem;
        }
        ResourceLocation defaultId = ArenaController.resolveArmWeaponId(null);
        Item defaultItem = ForgeRegistries.ITEMS.getValue(defaultId);
        return defaultItem != null ? defaultItem : net.minecraft.world.item.Items.BOW;
    }

    /** Recognized ResurrectTF bandage/aid items. */
    private static boolean isBandage(ItemStack stack) {
        return bandageHealAmount(stack) > 0.0F;
    }

    /**
     * Heal amount read from the ResurrectTF jar registration:
     * vantage = VantageItem(4.0), vantage_aid = VantageItem(6.0),
     * aidvantage = MedicalItem.vantage(6.0). All use a 14-tick use duration.
     */
    private static float bandageHealAmount(ItemStack stack) {
        if (stack == null || stack.isEmpty()) return 0.0F;
        ResourceLocation id = ForgeRegistries.ITEMS.getKey(stack.getItem());
        if (id == null || !"resurrecttf".equals(id.getNamespace())) return 0.0F;
        return switch (id.getPath()) {
            case "vantage" -> 4.0F;
            case "vantage_aid" -> 6.0F;
            case "aidvantage" -> 6.0F;
            default -> 0.0F;
        };
    }

    /** Find a bandage in hand or inventory and put it in the main hand. */
    private static ItemStack findAndEquipBandage(EntityMaid maid) {
        if (isBandage(maid.getMainHandItem())) return maid.getMainHandItem();
        var inv = maid.getMaidInv();
        for (int i = 0; i < inv.getSlots(); i++) {
            ItemStack stack = inv.getStackInSlot(i);
            if (isBandage(stack)) {
                ItemStack current = maid.getMainHandItem();
                maid.setItemSlot(net.minecraft.world.entity.EquipmentSlot.MAINHAND, stack);
                inv.setStackInSlot(i, current);
                return stack;
            }
        }
        return null;
    }

    /**
     * Server-side approximation of ResurrectTF bandage use for a non-player
     * maid: the jar's finishUsingItem only heals Player entities, so apply
     * the item's heal amount, consume one item, and enforce its 14-tick use
     * duration between applications.
     */
    private void applyBandageHeal(EntityMaid maid, long now) {
        ItemStack stack = maid.getMainHandItem();
        float amount = bandageHealAmount(stack);
        if (amount <= 0.0F) return;
        float before = maid.getHealth();
        float after = Math.min(maid.getMaxHealth(), before + amount);
        maid.setHealth(after);
        ItemStack consumed = stack.copy();
        consumed.setCount(1);
        stack.shrink(1);
        if (stack.isEmpty()) {
            maid.setItemSlot(net.minecraft.world.entity.EquipmentSlot.MAINHAND, ItemStack.EMPTY);
        }
        CommanderOutcomeStats.INSTANCE.onBandageUsed(maid, consumed);
        MaidMind.LOGGER.info(
                "[Commander] heal bandage used: maid={} item={} heal={} health={}->{} remaining={}",
                maid.getUUID(), ForgeRegistries.ITEMS.getKey(consumed.getItem()), amount,
                before, after, stack.getCount());
        bandageReadyAt.put(maid.getUUID(), now + BANDAGE_USE_TICKS);
    }

    private static void fireRanged(EntityMaid maid, LivingEntity target, ItemStack held) {
        if (TfGunSupport.isTfFirearm(held)) {
            if (TfGunSupport.fire(maid, target, held)) {
                maid.swing(net.minecraft.world.InteractionHand.MAIN_HAND);
                CommanderOutcomeStats.INSTANCE.onShotFired(maid);
            }
            return;
        }
        shootArrow(maid, target);
    }

    /** Persistent-data tag marking arrows spawned by commander ordered fire. */
    public static final String COMMANDER_ARROW_TAG = "maidmind_commander_arrow";

    private static void shootArrow(EntityMaid maid, LivingEntity target) {
        var arrow = new net.minecraft.world.entity.projectile.Arrow(
                maid.level(), maid);
        arrow.getPersistentData().putBoolean(COMMANDER_ARROW_TAG, true);
        double dx = target.getX() - maid.getX();
        double dy = target.getY(0.5) - arrow.getY();
        double dz = target.getZ() - maid.getZ();
        double horizontal = Math.sqrt(dx * dx + dz * dz);
        arrow.shoot(dx, dy + horizontal * 0.12, dz, 1.8F, 2.0F);
        maid.level().addFreshEntity(arrow);
        maid.swing(net.minecraft.world.InteractionHand.MAIN_HAND);
        CommanderOutcomeStats.INSTANCE.onShotFired(maid);
    }

    private Vec3 resolveDestination(EntityMaid maid, CommanderCommand command) {
        if (command.targetMode() == CommanderCommand.TargetMode.FIXED) return command.destination();
        if (!(maid.level() instanceof ServerLevel level)) return null;
        Entity target = level.getEntity(command.followTargetUuid());
        return target != null && target.isAlive()
                && ArenaController.INSTANCE.isRegisteredTargetFor(maid, target)
                ? target.position() : null;
    }

    private void releaseOwnedWalkTarget(EntityMaid maid) {
        OrderState state = orders.get(maid.getUUID());
        if (state == null || state.lastWrittenTarget() == null) return;
        Optional<WalkTarget> current = maid.getBrain().getMemory(MemoryModuleType.WALK_TARGET);
        if (current.isPresent() && sameTarget(current.get(), state.lastWrittenTarget())) {
            maid.getBrain().eraseMemory(MemoryModuleType.WALK_TARGET);
        }
    }

    private static boolean sameTarget(WalkTarget walkTarget, Vec3 expected) {
        Vec3 pos = walkTarget.getTarget().currentPosition();
        return pos.distanceToSqr(expected) < 0.01;
    }

    private EntityMaid findMaid(UUID maidUuid) {
        for (ServerLevel level : server.getAllLevels()) {
            Entity entity = level.getEntity(maidUuid);
            if (entity instanceof EntityMaid maid && maid.isAlive() && !maid.isRemoved()) return maid;
        }
        return null;
    }

    private static boolean isTerminal(Status status) {
        return switch (status) {
            case COMPLETED, EXPIRED, CLEARED, TARGET_LOST, MAID_UNAVAILABLE -> true;
            case ACCEPTED, EXECUTING, INTERRUPTED -> false;
        };
    }
}
