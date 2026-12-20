package com.bigmoon77.maidmind.client;

import com.bigmoon77.maidmind.MaidMind;
import com.bigmoon77.maidmind.commander.CommanderCommand;
import com.bigmoon77.maidmind.commander.CommanderController;
import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.blaze3d.vertex.PoseStack;
import com.mojang.blaze3d.vertex.VertexConsumer;
import net.minecraft.client.Camera;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.LevelRenderer;
import net.minecraft.client.renderer.RenderType;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;
import net.minecraftforge.api.distmarker.Dist;
import net.minecraftforge.client.event.RenderLevelStageEvent;
import net.minecraftforge.event.TickEvent;
import net.minecraftforge.eventbus.api.SubscribeEvent;
import net.minecraftforge.fml.common.Mod;

import java.awt.Color;
import java.util.HashMap;
import java.util.Map;
import java.util.UUID;

/**
 * Visualizes commander orders in-world (toggle: J).
 * ATTACK: maid and target outlined in the same color (per target),
 * joined by a ray. MOVE: destination marker with vertical beam.
 * Retreat role: maid outlined orange. Rally: green. Manual: white.
 * Singleplayer reads the integrated server's controller directly;
 * dedicated-server sync is not implemented yet.
 */
@Mod.EventBusSubscriber(modid = MaidMind.MOD_ID,
        bus = Mod.EventBusSubscriber.Bus.FORGE, value = Dist.CLIENT)
public final class CommanderDebugRenderer {
    private static boolean enabled = true;
    private CommanderDebugRenderer() {}

    @SubscribeEvent
    public static void onClientTick(TickEvent.ClientTickEvent event) {
        if (event.phase != TickEvent.Phase.END) return;
        while (TerrainDebugKeybinds.TOGGLE_COMMANDER_DEBUG.consumeClick()) {
            enabled = !enabled;
            MaidMind.LOGGER.info("Commander order rendering {}.", enabled ? "enabled" : "disabled");
        }
    }

    @SubscribeEvent
    public static void onRenderLevelStage(RenderLevelStageEvent event) {
        if (!enabled || event.getStage() != RenderLevelStageEvent.Stage.AFTER_TRANSLUCENT_BLOCKS) return;
        Minecraft minecraft = Minecraft.getInstance();
        if (minecraft.level == null) return;
        var states = CommanderController.INSTANCE.states();
        if (states.isEmpty()) return;

        Map<UUID, Entity> entities = new HashMap<>();
        for (Entity e : minecraft.level.entitiesForRendering()) entities.put(e.getUUID(), e);

        Camera camera = event.getCamera();
        Vec3 cam = camera.getPosition();
        PoseStack pose = event.getPoseStack();
        VertexConsumer lines = minecraft.renderBuffers().bufferSource().getBuffer(RenderType.lines());
        pose.pushPose();
        pose.translate(-cam.x, -cam.y, -cam.z);
        RenderSystem.lineWidth(3.0F);
        var matrix = pose.last().pose();

        for (var entry : states.entrySet()) {
            CommanderController.OrderState state = entry.getValue();
            if (state.status() == CommanderController.Status.COMPLETED
                    || state.status() == CommanderController.Status.CLEARED
                    || state.status() == CommanderController.Status.EXPIRED) continue;
            Entity maid = entities.get(entry.getKey());
            if (maid == null) continue;
            CommanderCommand cmd = state.command();
            Vec3 maidPos = maid.position().add(0, maid.getBbHeight() * 0.7, 0);

            if (cmd.type() == CommanderCommand.Type.ATTACK && cmd.followTargetUuid() != null) {
                Entity target = entities.get(cmd.followTargetUuid());
                float[] c = colorFor(cmd.followTargetUuid());
                box(pose, lines, maid.getBoundingBox().inflate(0.08), c);
                if (target != null) {
                    box(pose, lines, target.getBoundingBox().inflate(0.08), c);
                    Vec3 tp = target.position().add(0, target.getBbHeight() * 0.7, 0);
                    line(lines, matrix, maidPos, tp, c);
                }
                if (cmd.destination() != null) {
                    Vec3 fp = cmd.destination();
                    box(pose, lines, new AABB(fp.x - 0.4, fp.y, fp.z - 0.4,
                            fp.x + 0.4, fp.y + 0.8, fp.z + 0.4), c);
                    line(lines, matrix, fp.add(0, 0.4, 0), fp.add(0, 3.4, 0), c);
                    line(lines, matrix, maidPos, fp.add(0, 0.4, 0), c);
                }
            } else if (cmd.type() == CommanderCommand.Type.DEFEND) {
                box(pose, lines, maid.getBoundingBox().inflate(0.12),
                        new float[]{0.0F, 0.9F, 1.0F});
            } else if (cmd.type() == CommanderCommand.Type.HEAL) {
                box(pose, lines, maid.getBoundingBox().inflate(0.12),
                        new float[]{0.3F, 1.0F, 0.5F});
            } else if (cmd.type() == CommanderCommand.Type.GUARD && cmd.destination() != null) {
                float[] c = new float[]{1.0F, 0.9F, 0.0F};
                box(pose, lines, maid.getBoundingBox().inflate(0.08), c);
                Vec3 d = cmd.destination();
                box(pose, lines, new AABB(d.x - 0.4, d.y, d.z - 0.4, d.x + 0.4, d.y + 0.8, d.z + 0.4), c);
                line(lines, matrix, d.add(0, 0.4, 0), d.add(0, 3.4, 0), c);
                line(lines, matrix, maidPos, d.add(0, 0.4, 0), c);
            } else if (cmd.type() == CommanderCommand.Type.MOVE && cmd.destination() != null) {
                boolean retreat = "retreat".equals(cmd.role());
                float[] c = retreat ? new float[]{1.0F, 0.45F, 0.0F}
                        : "rally".equals(cmd.role()) ? new float[]{0.2F, 1.0F, 0.3F}
                        : new float[]{1.0F, 1.0F, 1.0F};
                if (retreat) box(pose, lines, maid.getBoundingBox().inflate(0.08), c);
                Vec3 d = cmd.destination();
                box(pose, lines, new AABB(d.x - 0.4, d.y, d.z - 0.4, d.x + 0.4, d.y + 0.8, d.z + 0.4), c);
                line(lines, matrix, d.add(0, 0.4, 0), d.add(0, 3.4, 0), c);
                line(lines, matrix, maidPos, d.add(0, 0.4, 0), c);
            } else if (cmd.type() == CommanderCommand.Type.HOLD) {
                box(pose, lines, maid.getBoundingBox().inflate(0.08),
                        new float[]{0.3F, 0.6F, 1.0F});
            }
        }
        pose.popPose();
        minecraft.renderBuffers().bufferSource().endBatch(RenderType.lines());
        RenderSystem.lineWidth(1.0F);
    }

    private static float[] colorFor(UUID uuid) {
        float hue = (uuid.hashCode() & 0xFFFF) / 65535.0F;
        Color color = Color.getHSBColor(hue, 0.85F, 1.0F);
        return new float[]{color.getRed() / 255.0F, color.getGreen() / 255.0F, color.getBlue() / 255.0F};
    }
    private static void box(PoseStack pose, VertexConsumer lines, AABB box, float[] c) {
        LevelRenderer.renderLineBox(pose, lines, box, c[0], c[1], c[2], 1.0F);
    }
    private static void line(VertexConsumer lines, org.joml.Matrix4f matrix,
                             Vec3 a, Vec3 b, float[] c) {
        Vec3 n = b.subtract(a).normalize();
        lines.vertex(matrix, (float) a.x, (float) a.y, (float) a.z)
                .color(c[0], c[1], c[2], 1.0F).normal((float) n.x, (float) n.y, (float) n.z).endVertex();
        lines.vertex(matrix, (float) b.x, (float) b.y, (float) b.z)
                .color(c[0], c[1], c[2], 1.0F).normal((float) n.x, (float) n.y, (float) n.z).endVertex();
    }
}
