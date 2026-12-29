# SPDX-License-Identifier: GPL-3.0-or-later
"""Already Animated Lite: apply the scale of something that is already animated, and keep the animation."""
_needs_reload = "bpy" in locals()

import traceback

import bpy
from bpy.props import BoolProperty, FloatProperty
from . import (
    check,
    curves,
    core,
)

if _needs_reload:
    import importlib
    check = importlib.reload(check)
    curves = importlib.reload(curves)
    core = importlib.reload(core)

SECONDS = 20                    # about how long checking may take for each action


def chosen(context):
    """Selected objects, parents before children."""
    def depth(ob):
        n = 0
        while ob.parent:
            ob, n = ob.parent, n + 1
        return n
    return sorted(context.selected_objects, key=depth)


def play(ob, action, slot):
    if ob.animation_data.action != action:
        ob.animation_data.action = action
    if ob.animation_data.action_slot != slot:
        ob.animation_data.action_slot = slot


def playing(ob):
    ad = ob.animation_data
    return (ad.action, ad.action_slot) if ad and ad.action else None


def shoot(ob, scene, spare):
    """Where every point is on every frame: first the scene as it plays, then each other action on its own."""
    watched, now = check.watch_list([ob]), playing(ob)
    takes = curves.takes_of(ob)
    if spare:
        takes += curves.spare_takes(ob, takes)[0]
    current = (now[0].name_full, now[1].handle) if now and now[1] else None
    lo, hi = scene.frame_start, scene.frame_end
    for other in watched:
        for t in curves.takes_of(other):
            span = t.span()
            if span and (other != ob or current is None or t.key == current):
                lo, hi = min(lo, span[0]), max(hi, span[1])
    points, used = check.look(scene, watched, check.pick_frames(lo, hi), SECONDS, own=ob)
    shots = [(None, watched, used, points)]
    ad = ob.animation_data
    if ad and not any(len(t.strips) for t in ad.nla_tracks):
        for t in takes:
            span = t.span()
            if t.key == current or not span:
                continue
            play(ob, t.action, t.slot)
            points, used = check.look(scene, watched, check.pick_frames(*span, limit=60), SECONDS / 4, own=ob)
            shots.append((t, watched, used, points))
        if now:
            play(ob, *now)
    return shots, now


def measure(ob, scene, shots, now):
    """How far the worst point moved, what it was on, and how many frames were checked."""
    worst, who, frames = 0.0, None, 0
    for take, watched, used, points in shots:
        if take:
            play(ob, take.action, take.slot)
        elif now:
            play(ob, *now)
        after, _ = check.look(scene, watched, used, own=ob)
        d, on = check.compare(points, after)
        frames += len(used)
        if d > worst:
            worst, who = d, on
    if now:
        play(ob, *now)
    return worst, who, frames


def likely_cause(ob, who, scene):
    other = scene.objects.get(who) if who else None
    if other and other != ob:
        ties = [c.name for c in other.constraints if getattr(c, 'target', None) == ob]
        ties += [m.name for m in other.modifiers
                 if ob in [getattr(m, k, None) for k in ('object', 'mirror_object', 'target', 'offset_object')]]
        if ties:
            return f"{other.name} follows it through {ties[0]}."
    depend = [m.name for m in ob.modifiers if m.type in {'MIRROR', 'ARRAY', 'SIMPLE_DEFORM', 'CAST', 'NODES', 'SCREW', 'LATTICE',
                                                         'CURVE', 'WAVE', 'WARP', 'HOOK', 'DISPLACE'}]
    if depend:
        return f"Its {depend[0]} modifier works from the scale. Apply that modifier first."
    if ob.constraints:
        return f"Its {ob.constraints[0].name} constraint works from the scale."
    return ""


class OBJECT_OT_apply_scale_keep_animation(bpy.types.Operator):
    """Make the scale 1, 1, 1 on this frame without changing how anything looks or moves. If a point moves too far, everything is put back"""
    bl_idname = "object.apply_scale_keep_animation"
    bl_label = "Scale, Keep Animation"
    bl_options = {'REGISTER', 'UNDO'}

    limit: FloatProperty(name="Largest Shift", description="If any point moves further than this on any checked frame, everything is put back",
                         default=0.0005, min=0.000001, max=0.1, precision=5, subtype='DISTANCE', unit='LENGTH')
    spare: BoolProperty(name="Correct Unused Clips Too", default=True,
                        description="Also correct actions in this file that were made for the same object or rig but aren't playing right now")
    lines = []                  # what happened last, shown under the settings

    @classmethod
    def poll(cls, context):
        if context.mode != 'OBJECT':
            cls.poll_message_set("Switch to Object Mode first")
            return False
        return bool(context.selected_objects)

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.prop(self, "limit")
        layout.prop(self, "spare")
        col = layout.column(align=True)
        for line in self.lines:
            col.label(text=line)

    def one(self, context, ob, notes):
        """Change one object. Returns the largest shift and the number of frames checked, or raises core.Refused."""
        scene = context.scene
        frame = scene.frame_current + scene.frame_subframe
        shots, now = None, playing(ob)
        for finer in (1.0, 0.2, 0.03):                      # a near miss gets another go with closer keys
            safety, said, off = core.Safety(), [], float('inf')
            stopped = None
            try:
                if shots is None:
                    shots, now = shoot(ob, scene, self.spare)
                check.set_frame(scene, frame)
                context.view_layer.update()
                core.apply_scale(ob, scene, self.limit * finer, safety, said, self.spare)
                off, who, frames = measure(ob, scene, shots, now)
            except core.Refused as e:
                stopped = str(e)
            except Exception as e:                          # never leave someone's scene half changed
                traceback.print_exc()
                stopped = f"{ob.name}: something unexpected went wrong ({type(e).__name__}: {e}). It was put back as it was."
            if now:
                play(ob, *now)
            check.set_frame(scene, frame)
            if not stopped and off <= self.limit:
                safety.forget()
                notes += said
                return off, frames
            safety.restore()
            context.view_layer.update()
            if stopped:
                raise core.Refused(stopped)
            if off > 200 * self.limit:
                break
        where = f" (on {who})" if who and who != ob.name else ""
        raise core.Refused(f"{ob.name}: something would have moved by {core.distance(off, scene)}{where}, so it was put back. "
                           f"{likely_cause(ob, who, scene)}".strip())

    def execute(self, context):
        done, skipped, notes, worst, total = [], [], [], 0.0, 0
        active, obs = context.view_layer.objects.active, chosen(context)
        wm = context.window_manager
        wm.progress_begin(0, len(obs))
        for n, ob in enumerate(obs):
            wm.progress_update(n)
            try:
                off, frames = self.one(context, ob, notes)
            except core.Refused as e:
                skipped.append(str(e))
                continue
            done.append(ob.name)
            worst, total = max(worst, off), total + frames
        wm.progress_end()
        context.view_layer.objects.active = active
        lines = []
        if done:
            lines.append(f"{done[0] if len(done) == 1 else f'{len(done)} objects'}: scale applied. "
                         f"Checked {total} frame{'s' if total != 1 else ''}, largest shift "
                         + ("under 0.001 mm" if worst < 1e-6 else core.distance(worst, context.scene)))
        OBJECT_OT_apply_scale_keep_animation.lines = lines + notes + skipped
        for line in notes + lines:
            self.report({'INFO'}, line)
        for line in skipped:
            self.report({'WARNING'} if done else {'ERROR'}, line)
        return {'FINISHED'} if done else {'CANCELLED'}


def menu(self, context):
    self.layout.separator()
    self.layout.operator(OBJECT_OT_apply_scale_keep_animation.bl_idname)


def register():
    bpy.utils.register_class(OBJECT_OT_apply_scale_keep_animation)
    bpy.types.VIEW3D_MT_object_apply.append(menu)


def unregister():
    bpy.types.VIEW3D_MT_object_apply.remove(menu)
    bpy.utils.unregister_class(OBJECT_OT_apply_scale_keep_animation)
