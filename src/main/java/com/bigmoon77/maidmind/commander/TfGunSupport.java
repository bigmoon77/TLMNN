package com.bigmoon77.maidmind.commander;

import com.bigmoon77.maidmind.MaidMind;
import com.github.tartaricacid.touhoulittlemaid.entity.passive.EntityMaid;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.projectile.Projectile;
import net.minecraft.world.item.BowItem;
import net.minecraft.world.item.CrossbowItem;
import net.minecraft.world.item.Item;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.level.Level;
import net.minecraft.world.phys.Vec3;
import net.minecraftforge.registries.ForgeRegistries;
import net.minecraftforge.items.ItemStackHandler;

import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import java.util.function.Supplier;

/**
 * Server-side firing support for ResurrectTF firearm items used by arena maids.
 *
 * <p>The ResurrectTF jar is an optional runtime dependency, so this class never
 * links against its item or projectile classes directly. Items and projectiles
 * are identified through the {@code resurrecttf} namespace and the item's
 * simple class name; item tuning values (damage, speed, pellet count, bullet
 * kind, ammo id) and projectile setters are read through reflection. Any
 * reflection or registry failure aborts the shot safely instead of throwing
 * into the commander/server tick.</p>
 *
 * <p>The jar's own {@code use}/{@code releaseUsing} paths cast the user to
 * {@link net.minecraft.world.entity.player.Player} (and use that player's
 * inventory, look vector, cooldown and recoil packets), so they cannot run
 * unchanged for a maid. The emulated path below mirrors what those methods do:
 * consume the same ammo, decrement the embedded magazine, spawn the same
 * projectile entity type from {@code GunItem.fire}/{@code RailgunItem}/
 * {@code CannonItem}, set the same damage/speed/inaccuracy/knockback and aim it
 * toward the target. The projectile entity type itself selects the damage
 * source in {@code Pabullet}: {@code beam}/{@code laser} projectiles use
 * {@code TFDamageSources.Kind.PENETRATE}; {@code bullet} uses {@code BULLET};
 * {@code pa_bullet} uses {@code PA_BULLET}.</p>
 */
public final class TfGunSupport {
    private static final String TF_NAMESPACE = "resurrecttf";
    private static final String AMMO_NBT = "ammo";
    private static final int DEFAULT_INTERVAL_TICKS = 25;
    /** ResurrectTF railgun hard-codes this recast delay in RailgunItem.releaseUsing. */
    private static final int RAILGUN_RECAST_TICKS = 780;

    private TfGunSupport() {}

    /** True for ResurrectTF items that fire projectiles (GunItem/RailgunItem/CannonItem). */
    public static boolean isTfFirearm(ItemStack stack) {
        if (stack == null || stack.isEmpty()) return false;
        ResourceLocation id = ForgeRegistries.ITEMS.getKey(stack.getItem());
        if (id == null || !TF_NAMESPACE.equals(id.getNamespace())) return false;
        String simple = stack.getItem().getClass().getSimpleName();
        return "GunItem".equals(simple) || "RailgunItem".equals(simple) || "CannonItem".equals(simple);
    }

    /** Items to stock in an arena maid for the chosen ranged arm weapon. */
    public static List<Item> ammoItemsFor(ItemStack weapon) {
        Set<Item> ammo = new LinkedHashSet<>();
        if (weapon == null || weapon.isEmpty()) return List.of();
        Item item = weapon.getItem();
        if (item instanceof BowItem || item instanceof CrossbowItem) {
            ammo.add(Items.ARROW);
            return List.copyOf(ammo);
        }
        if (!isTfFirearm(weapon)) return List.of();
        ResourceLocation id = ForgeRegistries.ITEMS.getKey(item);
        String simple = item.getClass().getSimpleName();
        try {
            if ("GunItem".equals(simple)) {
                addResolved(ammo, gunItemAmmoId(item), id);
            } else if ("RailgunItem".equals(simple)) {
                addResolved(ammo, "boxenergy", id);
            } else if ("CannonItem".equals(simple)) {
                addSupplierItem(ammo, readField(item, "ammo"));
                addSupplierItem(ammo, readField(item, "reloadBox"));
            }
        } catch (Throwable t) {
            logOnce("ammoItemsFor", t);
        }
        if (ammo.isEmpty()) {
            // Reflection fallback by known family name.
            addResolved(ammo, fallbackAmmoId(id, simple), id);
        }
        return List.copyOf(ammo);
    }

    /**
     * True when the maid can still fire {@code stack} at least once, either
     * from its embedded magazine/tag state or from ammo items in her inventory.
     * A ResurrectTF gun is exhausted only when its magazine is 0 and no matching
     * ammo item remains. Non-firearm ranged weapons keep their legacy path and
     * are treated as usable. Any reflection failure fails safe as usable so a
     * stats/execution support check can never crash or break a shot.
     */
    public static boolean hasUsableAmmo(EntityMaid maid, ItemStack stack) {
        if (stack == null || stack.isEmpty()) return false;
        if (!isTfFirearm(stack)) return true;
        Item item = stack.getItem();
        String simple = item.getClass().getSimpleName();
        try {
            if ("GunItem".equals(simple)) {
                int magazine = Math.max(1, readInt(item, "magazine"));
                if (ammoOf(stack, magazine) > 0) return true;
            } else if ("RailgunItem".equals(simple)) {
                CompoundTag tag = stack.getTag();
                if (tag != null && tag.getBoolean("loaded")) return true;
            }
            for (Item ammo : ammoItemsFor(stack)) {
                if (inventoryContains(maid, ammo)) return true;
            }
            return false;
        } catch (Throwable t) {
            logOnce("hasUsableAmmo", t);
            return true;
        }
    }

    private static boolean inventoryContains(EntityMaid maid, Item item) {
        if (maid == null || item == null) return false;
        ItemStackHandler inv = maid.getMaidInv();
        for (int slot = 0; slot < inv.getSlots(); slot++) {
            ItemStack candidate = inv.getStackInSlot(slot);
            if (!candidate.isEmpty() && candidate.is(item) && candidate.getCount() > 0) return true;
        }
        return false;
    }

    /** Ticks between shots for the held ranged weapon; 25 for bow/unknown. */
    public static int fireIntervalTicks(ItemStack stack) {
        if (!isTfFirearm(stack)) return DEFAULT_INTERVAL_TICKS;
        Item item = stack.getItem();
        String simple = item.getClass().getSimpleName();
        try {
            if ("GunItem".equals(simple)) {
                boolean fullAuto = readBoolean(item, "fullAuto");
                int cycleCount = readInt(item, "cycleCount");
                if (fullAuto) return Math.max(1, cycleCount + 1);
                float semiThreshold = readFloat(item, "semiThreshold");
                // GunItem.chargeRate(t, 1) = min(1, (x*x + 2x)/3) with x = t/20.
                // Solve chargeRate >= semiThreshold and round up to whole ticks.
                double threshold = Math.max(0.0, semiThreshold);
                double x = -1.0 + Math.sqrt(1.0 + 3.0 * threshold);
                int ticks = (int) Math.ceil(x * 20.0);
                return Math.max(1, ticks);
            }
            if ("RailgunItem".equals(simple)) return RAILGUN_RECAST_TICKS;
        } catch (Throwable t) {
            logOnce("fireIntervalTicks", t);
        }
        return DEFAULT_INTERVAL_TICKS;
    }

    /**
     * Fire one trigger pull of a ResurrectTF firearm toward {@code target}.
     * Returns true when at least one projectile entity was added to the level.
     */
    public static boolean fire(EntityMaid maid, LivingEntity target, ItemStack stack) {
        if (maid == null || target == null || stack == null || stack.isEmpty()) return false;
        if (!(maid.level() instanceof ServerLevel level)) return false;
        if (!isTfFirearm(stack)) return false;
        Item item = stack.getItem();
        String simple = item.getClass().getSimpleName();
        try {
            return switch (simple) {
                case "GunItem" -> fireGunItem(level, maid, target, stack, item);
                case "RailgunItem" -> fireRailgun(level, maid, target, stack, item);
                case "CannonItem" -> fireCannonItem(level, maid, target, stack, item);
                default -> false;
            };
        } catch (Throwable t) {
            logOnce("fire/" + simple, t);
            return false;
        }
    }

    private static boolean fireGunItem(ServerLevel level, EntityMaid maid, LivingEntity target,
                                       ItemStack stack, Item item) throws ReflectiveOperationException {
        int magazine = Math.max(1, readInt(item, "magazine"));
        int ammo = ammoOf(stack, magazine);
        if (ammo <= 0) {
            ammo = reloadGunItem(maid, stack, item, magazine);
            if (ammo <= 0) return false;
        }
        setAmmo(stack, ammo - 1, magazine);

        float damage = readFloat(item, "damage");
        float bulletSpeed = readFloat(item, "bulletSpeed");
        float inaccuracy = readFloat(item, "inaccuracy");
        float arrowFall = readFloat(item, "arrowFall");
        boolean alwaysCritical = readBoolean(item, "alwaysCritical");
        int pellets = Math.max(1, readInt(item, "pellets"));
        String bulletKind = readEnumName(item, "bulletKind", "NORMAL");

        String entityId = switch (bulletKind) {
            case "BEAM" -> "beam";
            case "BEAM2" -> "beam2";
            case "BEAM3" -> "beam3";
            case "LASER" -> "laser";
            case "GRENADE" -> "grenade";
            case "ARROW" -> "mechanic_arrow";
            case "PIERCING" -> "pa_bullet";
            default -> "bullet";
        };
        EntityType<?> type = tfEntityType(entityId);
        if (type == null) return false;

        boolean fired = false;
        for (int i = 0; i < pellets; i++) {
            boolean mechanicArrow = "mechanic_arrow".equals(entityId);
            if (spawnProjectile(level, maid, target, type, damage, 0, bulletSpeed, inaccuracy,
                    mechanicArrow, arrowFall, alwaysCritical)) {
                fired = true;
            }
        }
        return fired;
    }

    private static boolean fireRailgun(ServerLevel level, EntityMaid maid, LivingEntity target,
                                       ItemStack stack, Item item) throws ReflectiveOperationException {
        CompoundTag tag = stack.getOrCreateTag();
        boolean loaded = tag.getBoolean("loaded");
        if (!loaded) {
            Item box = tfItem("boxenergy");
            if (box == null || consumeFromMaidInventory(maid, box, 1) <= 0) return false;
            tag.putBoolean("loaded", true);
        }
        EntityType<?> type = tfEntityType("railgun");
        if (type == null) return false;
        boolean fired = spawnProjectile(level, maid, target, type, 100.0F, 1, 5.0F, 0.0F,
                false, 0.0F, false);
        if (fired) {
            tag.putBoolean("loaded", false);
            tag.putLong("coolUntil", level.getGameTime() + RAILGUN_RECAST_TICKS);
        }
        return fired;
    }

    private static boolean fireCannonItem(ServerLevel level, EntityMaid maid, LivingEntity target,
                                          ItemStack stack, Item item) throws ReflectiveOperationException {
        Object ammoSupplier = readField(item, "ammo");
        if (ammoSupplier != null) {
            Item ammo = supplierItem(ammoSupplier);
            if (ammo == null || consumeFromMaidInventory(maid, ammo, 1) <= 0) return false;
        }
        Object typeValue = supplierValue(readField(item, "entityType"));
        if (!(typeValue instanceof EntityType<?> type)) return false;
        float damage = readFloat(item, "damage");
        float speed = readFloat(item, "speed");
        float inaccuracy = readFloat(item, "inaccuracy");
        return spawnProjectile(level, maid, target, type, damage, 0, speed, inaccuracy,
                false, 0.0F, false);
    }

    private static boolean spawnProjectile(Level level, EntityMaid maid, LivingEntity target,
                                           EntityType<?> type, float damage, int knockback,
                                           float speed, float inaccuracy,
                                           boolean mechanicArrow, float arrowFall,
                                           boolean alwaysCritical) {
        Entity entity = type.create(level);
        if (!(entity instanceof Projectile projectile)) return false;
        try {
            invokeIntFloat(entity, "setDamage", damage);
            invokeSetKnockback(entity, knockback);
            if (mechanicArrow) {
                invokeSetFall(entity, arrowFall);
                invokeSetCritical(entity, alwaysCritical);
            }
        } catch (Throwable t) {
            logOnce("configureProjectile/" + type, t);
            return false;
        }
        projectile.setOwner(maid);
        Vec3 eye = maid.getEyePosition();
        double aimY = target.getY(0.5);
        double dx = target.getX() - eye.x;
        double dy = aimY - eye.y;
        double dz = target.getZ() - eye.z;
        entity.setPos(eye.x, eye.y - 0.1, eye.z);
        try {
            Method heading = entity.getClass().getMethod("setArrowHeading",
                    double.class, double.class, double.class, float.class, float.class);
            heading.invoke(entity, dx, dy, dz, speed, inaccuracy);
        } catch (Throwable t) {
            logOnce("setArrowHeading/" + type, t);
            return false;
        }
        entity.getPersistentData().putBoolean(CommanderController.COMMANDER_ARROW_TAG, true);
        return level.addFreshEntity(entity);
    }

    private static int ammoOf(ItemStack stack, int magazine) {
        CompoundTag tag = stack.getTag();
        int ammo = tag != null && tag.contains(AMMO_NBT) ? tag.getInt(AMMO_NBT) : magazine;
        return Math.max(0, Math.min(ammo, magazine));
    }

    private static void setAmmo(ItemStack stack, int ammo, int magazine) {
        int clamped = Math.max(0, Math.min(ammo, magazine));
        stack.getOrCreateTag().putInt(AMMO_NBT, clamped);
    }

    private static int reloadGunItem(EntityMaid maid, ItemStack stack, Item item, int magazine) {
        String ammoId = gunItemAmmoId(item);
        ResourceLocation weaponId = ForgeRegistries.ITEMS.getKey(item);
        Item ammoItem = resolveAmmoItem(ammoId, fallbackAmmoId(weaponId, "GunItem"));
        if (ammoItem == null) return 0;
        int consumed = consumeFromMaidInventory(maid, ammoItem, magazine);
        if (consumed <= 0) return 0;
        setAmmo(stack, consumed, magazine);
        return consumed;
    }

    private static String gunItemAmmoId(Item item) {
        try {
            Object value = readField(item, "ammoId");
            if (value instanceof String id && !id.isBlank()) return id;
        } catch (Throwable t) {
            logOnce("gunItemAmmoId", t);
        }
        return null;
    }

    private static String fallbackAmmoId(ResourceLocation id, String simple) {
        if ("RailgunItem".equals(simple)) return "boxenergy";
        if (id == null) return "boxrifle";
        String path = id.getPath();
        if (path.contains("beam") || path.contains("railgun") || path.contains("particle"))
            return "boxenergy";
        if (path.contains("shotgun") || path.contains("spas") || path.contains("saiga")
                || path.contains("m1014") || path.contains("vepr") || path.contains("m870")
                || path.contains("aa12"))
            return "boxshot";
        if (path.contains("sniper") || path.contains("m24") || path.contains("m200")
                || path.contains("m82") || path.contains("sinper") || path.contains("svd")
                || path.contains("mosin") || path.contains("awp"))
            return "boxsniper";
        return "boxrifle";
    }

    private static void addResolved(Set<Item> out, String ammoId, ResourceLocation weaponId) {
        String safeId = ammoId != null ? ammoId : fallbackAmmoId(weaponId, "");
        Item item = resolveAmmoItem(safeId, null);
        if (item != null) out.add(item);
    }

    private static Item resolveAmmoItem(String ammoId, String fallback) {
        String id = ammoId != null && !ammoId.isBlank() ? ammoId : fallback;
        if (id == null || id.isBlank()) return null;
        if ("minecraft:arrow".equals(id) || "arrow".equals(id)) return Items.ARROW;
        ResourceLocation rl = id.contains(":")
                ? ResourceLocation.tryParse(id)
                : ResourceLocation.tryParse(TF_NAMESPACE + ":" + id);
        if (rl == null) return null;
        return ForgeRegistries.ITEMS.getValue(rl);
    }

    private static Item tfItem(String path) {
        return ForgeRegistries.ITEMS.getValue(new ResourceLocation(TF_NAMESPACE, path));
    }

    private static EntityType<?> tfEntityType(String path) {
        return ForgeRegistries.ENTITY_TYPES.getValue(new ResourceLocation(TF_NAMESPACE, path));
    }

    private static void addSupplierItem(Set<Item> out, Object maybeSupplier) {
        Item item = supplierItem(maybeSupplier);
        if (item != null) out.add(item);
    }

    private static Item supplierItem(Object maybeSupplier) {
        Object value = supplierValue(maybeSupplier);
        return value instanceof Item item ? item : null;
    }

    private static Object supplierValue(Object maybeSupplier) {
        if (maybeSupplier == null) return null;
        if (maybeSupplier instanceof Supplier<?> supplier) return supplier.get();
        return maybeSupplier;
    }

    /** Consume up to {@code count} items from the maid's inventory; returns amount consumed. */
    private static int consumeFromMaidInventory(EntityMaid maid, Item item, int count) {
        if (count <= 0) return 0;
        ItemStackHandler inv = maid.getMaidInv();
        int remaining = count;
        for (int slot = 0; slot < inv.getSlots() && remaining > 0; slot++) {
            ItemStack candidate = inv.getStackInSlot(slot);
            if (candidate.isEmpty() || !candidate.is(item)) continue;
            int take = Math.min(remaining, candidate.getCount());
            candidate.shrink(take);
            inv.setStackInSlot(slot, candidate.isEmpty() ? ItemStack.EMPTY : candidate);
            remaining -= take;
        }
        return count - remaining;
    }

    // ------------------------------------------------------------ reflection

    private static Object readField(Object instance, String name) throws ReflectiveOperationException {
        Field field = findField(instance.getClass(), name);
        field.setAccessible(true);
        return field.get(instance);
    }

    private static int readInt(Object instance, String name) throws ReflectiveOperationException {
        Object value = readField(instance, name);
        return value instanceof Number n ? n.intValue() : 0;
    }

    private static float readFloat(Object instance, String name) throws ReflectiveOperationException {
        Object value = readField(instance, name);
        return value instanceof Number n ? n.floatValue() : 0.0F;
    }

    private static boolean readBoolean(Object instance, String name) throws ReflectiveOperationException {
        Object value = readField(instance, name);
        return value instanceof Boolean b && b;
    }

    private static String readEnumName(Object instance, String name, String fallback)
            throws ReflectiveOperationException {
        Object value = readField(instance, name);
        return value instanceof Enum<?> e ? e.name() : fallback;
    }

    private static Field findField(Class<?> type, String name) throws NoSuchFieldException {
        Class<?> current = type;
        while (current != null) {
            try {
                return current.getDeclaredField(name);
            } catch (NoSuchFieldException ignored) {
                current = current.getSuperclass();
            }
        }
        throw new NoSuchFieldException(name);
    }

    private static void invokeIntFloat(Entity entity, String method, float value) throws ReflectiveOperationException {
        Method m = entity.getClass().getMethod(method, float.class);
        m.invoke(entity, value);
    }

    private static void invokeSetKnockback(Entity entity, int value) throws ReflectiveOperationException {
        Method m = entity.getClass().getMethod("setKnockbackStrength", int.class);
        m.invoke(entity, value);
    }

    private static void invokeSetFall(Entity entity, double value) throws ReflectiveOperationException {
        Method m = entity.getClass().getMethod("setFall", double.class);
        m.invoke(entity, value);
    }

    private static void invokeSetCritical(Entity entity, boolean value) throws ReflectiveOperationException {
        Method m = entity.getClass().getMethod("setCritical", boolean.class);
        m.invoke(entity, value);
    }

    private static final Set<String> LOGGED_FAILURES = java.util.concurrent.ConcurrentHashMap.newKeySet();

    private static void logOnce(String operation, Throwable throwable) {
        String key = operation + ":" + throwable.getClass().getName();
        if (LOGGED_FAILURES.add(key)) {
            MaidMind.LOGGER.warn("[TfGunSupport] {} failed (further identical warnings suppressed): {}",
                    operation, throwable.toString());
        }
    }
}
