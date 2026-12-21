package com.bigmoon77.maidmind.commander;

import net.minecraft.world.phys.Vec3;
import java.util.UUID;

public record CommanderCommand(
        int schemaVersion, UUID commandId, UUID maidUuid, Type type,
        Vec3 destination, TargetMode targetMode, UUID followTargetUuid,
        long issuedTick, long expiresTick, float speedModifier, int closeEnoughDist, String role,
        boolean holdFire) {
    public static final int SCHEMA_VERSION = 2;
    public enum Type { MOVE, HOLD, CLEAR, ATTACK, DEFEND, GUARD, HEAL }
    public enum TargetMode { FIXED, FOLLOW }
    public CommanderCommand {
        if (schemaVersion != SCHEMA_VERSION) throw new IllegalArgumentException("unsupported schemaVersion: " + schemaVersion);
        if (commandId == null || maidUuid == null || type == null) throw new IllegalArgumentException("commandId, maidUuid, type required");
        if (expiresTick <= issuedTick) throw new IllegalArgumentException("expiresTick must be after issuedTick");
        if (type == Type.ATTACK && followTargetUuid == null)
            throw new IllegalArgumentException("followTargetUuid required for ATTACK");
        if (type == Type.MOVE) {
            if (targetMode == null) throw new IllegalArgumentException("targetMode required for MOVE");
            if (targetMode == TargetMode.FIXED && destination == null) throw new IllegalArgumentException("destination required for FIXED MOVE");
            if (targetMode == TargetMode.FOLLOW && followTargetUuid == null) throw new IllegalArgumentException("followTargetUuid required for FOLLOW MOVE");
        }
        if (!(speedModifier > 0.0F) || speedModifier > 2.0F) throw new IllegalArgumentException("speedModifier out of range");
        if (closeEnoughDist < 0 || closeEnoughDist > 16) throw new IllegalArgumentException("closeEnoughDist out of range");
    }
    public static CommanderCommand moveFixed(UUID maidUuid, Vec3 destination, long issuedTick, long durationTicks) {
        return new CommanderCommand(SCHEMA_VERSION, UUID.randomUUID(), maidUuid, Type.MOVE,
                destination, TargetMode.FIXED, null, issuedTick, issuedTick + durationTicks, 1.0F, 1, "manual", false);
    }
    public static CommanderCommand attack(UUID maidUuid, UUID targetUuid, long issuedTick, long durationTicks) {
        return new CommanderCommand(SCHEMA_VERSION, UUID.randomUUID(), maidUuid, Type.ATTACK,
                null, TargetMode.FOLLOW, targetUuid, issuedTick, issuedTick + durationTicks, 1.0F, 1, "engage", false);
    }
    public CommanderCommand withRole(String newRole) {
        return new CommanderCommand(schemaVersion, commandId, maidUuid, type, destination,
                targetMode, followTargetUuid, issuedTick, expiresTick, speedModifier,
                closeEnoughDist, newRole, holdFire);
    }
    public CommanderCommand withExpiresTick(long newExpiresTick) {
        return new CommanderCommand(schemaVersion, commandId, maidUuid, type, destination,
                targetMode, followTargetUuid, issuedTick, newExpiresTick, speedModifier,
                closeEnoughDist, role, holdFire);
    }
    public static CommanderCommand attackRanged(UUID maidUuid, UUID targetUuid, Vec3 firingPos,
                                                long issuedTick, long durationTicks) {
        return new CommanderCommand(SCHEMA_VERSION, UUID.randomUUID(), maidUuid, Type.ATTACK,
                firingPos, TargetMode.FOLLOW, targetUuid, issuedTick, issuedTick + durationTicks,
                1.0F, 1, "engage-ranged", false);
    }
    public static CommanderCommand hold(UUID maidUuid, long issuedTick, long durationTicks) {
        return new CommanderCommand(SCHEMA_VERSION, UUID.randomUUID(), maidUuid, Type.HOLD,
                null, null, null, issuedTick, issuedTick + durationTicks, 1.0F, 1, "rally", false);
    }
    /** Shield stance facing the threat (target may be null: face nearest enemy). */
    public static CommanderCommand defend(UUID maidUuid, UUID targetUuid, long issuedTick, long durationTicks) {
        return new CommanderCommand(SCHEMA_VERSION, UUID.randomUUID(), maidUuid, Type.DEFEND,
                null, TargetMode.FOLLOW, targetUuid, issuedTick, issuedTick + durationTicks,
                1.0F, 1, "defend", false);
    }
    /** Hold a post; engage enemies that come within guard radius, then return. */
    public static CommanderCommand guard(UUID maidUuid, Vec3 post, long issuedTick, long durationTicks) {
        return new CommanderCommand(SCHEMA_VERSION, UUID.randomUUID(), maidUuid, Type.GUARD,
                post, TargetMode.FIXED, null, issuedTick, issuedTick + durationTicks,
                1.0F, 1, "guard", false);
    }
    /** Use a healing/food item from inventory until full or out of items. */
    public static CommanderCommand heal(UUID maidUuid, long issuedTick, long durationTicks) {
        return new CommanderCommand(SCHEMA_VERSION, UUID.randomUUID(), maidUuid, Type.HEAL,
                null, null, null, issuedTick, issuedTick + durationTicks,
                1.0F, 1, "heal", false);
    }
    /** ROE modifier: approach/track but do not strike or shoot. */
    public CommanderCommand withHoldFire(boolean value) {
        return new CommanderCommand(schemaVersion, commandId, maidUuid, type, destination,
                targetMode, followTargetUuid, issuedTick, expiresTick, speedModifier,
                closeEnoughDist, role, value);
    }
    public static CommanderCommand clear(UUID maidUuid, long issuedTick) {
        return new CommanderCommand(SCHEMA_VERSION, UUID.randomUUID(), maidUuid, Type.CLEAR,
                null, null, null, issuedTick, issuedTick + 1, 1.0F, 1, "manual", false);
    }
}
