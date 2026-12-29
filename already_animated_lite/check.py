# SPDX-License-Identifier: GPL-3.0-or-later
"""Measuring: where every visible point is on every frame, before and after."""
import time
import bpy
import numpy as np

MOST_POINTS = 3000
SHAPED = {'MESH', 'CURVE', 'SURFACE', 'FONT', 'ARMATURE', 'LATTICE'}        # the rest (cameras, lights, empties...) is judged by where it is and where it points


def set_frame(scene, t):
    f = int(np.floor(t))
    scene.frame_set(f, subframe=float(t - f))


def _frame(m, own):
    """Where a thing without a surface is and where it points: its origin and a spot 1 m along each of its axes."""
    if own:
        return None                         # its own axes are what is being changed
    ax = m[:3, :3].T
    size = np.linalg.norm(ax, axis=1, keepdims=True)
    return np.vstack([m[:3, 3], m[:3, 3] + ax / np.where(size > 1e-12, size, 1.0)])


def _points(ob, dg, own=False):
    """World positions of an object's surface (every n-th point on heavy models), or of its bones."""
    ev = ob.evaluated_get(dg)
    m = np.array(ev.matrix_world, float)
    if ob.type == 'ARMATURE':
        co = np.array([c for b in ev.pose.bones for c in (*b.head, *b.tail)], float).reshape(-1, 3)
    elif ob.type in {'MESH', 'CURVE', 'SURFACE', 'FONT'}:
        try:
            me = ev.to_mesh()
        except RuntimeError:
            return _frame(m, own)
        if me is None:
            return _frame(m, own)
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get('co', co)
        ev.to_mesh_clear()
        co = co.reshape(-1, 3).astype(float)
        if len(co) > MOST_POINTS:
            co = co[::len(co) // MOST_POINTS + 1]
    elif ob.type == 'LATTICE':
        co = np.array([p.co_deform for p in ev.data.points], float)
    else:
        return _frame(m, own)
    if not len(co):
        return _frame(m, own)
    return co @ m[:3, :3].T + m[:3, 3]


def watch_list(obs):
    """The objects, everything parented to them, and everything that follows them through a constraint or modifier."""
    found, todo = [], list(obs)
    scene_obs = list(bpy.context.scene.objects)
    while todo:
        ob = todo.pop()
        if ob in found:
            continue
        found.append(ob)
        for other in scene_obs:
            if other in found:
                continue
            links = [other.parent]
            links += [getattr(c, 'target', None) for c in other.constraints]
            for c in other.constraints:
                if c.type == 'ARMATURE':
                    links += [t.target for t in c.targets]
            if other.type == 'ARMATURE' and other.pose:
                for b in other.pose.bones:
                    for c in b.constraints:
                        links += [getattr(c, 'target', None), getattr(c, 'pole_target', None)]
            for m in other.modifiers:
                links += [getattr(m, k, None) for k in ('object', 'mirror_object', 'target', 'offset_object', 'origin',
                                                        'auxiliary_target', 'object_from', 'object_to')]
            if ob in links:
                todo.append(other)
    return found


def pick_frames(lo, hi, extra=(), limit=400):
    whole = [float(f) for f in range(int(np.floor(lo)), int(np.ceil(hi)) + 1)]
    if len(whole) > limit:
        whole = [whole[i] for i in np.unique(np.linspace(0, len(whole) - 1, limit).astype(int))]
    return sorted(set(whole) | {float(t) for t in extra})


def look(scene, obs, frames, budget=None, own=None):
    """{object name: [points per frame]}. With a time budget it may return fewer frames; the frames used come back too."""
    out, used, start = {ob.name: [] for ob in obs}, [], time.time()
    for n, t in enumerate(frames):
        set_frame(scene, t)
        dg = bpy.context.evaluated_depsgraph_get()
        for ob in obs:
            out[ob.name].append(_points(ob, dg, ob == own))
        used.append(t)
        if budget and n == 2 and len(frames) > 6:
            each = (time.time() - start) / 3
            most = max(12, int(budget / max(each, 1e-6)))
            if most < len(frames):
                keep = np.unique(np.linspace(3, len(frames) - 1, most).astype(int))
                more, used2 = look(scene, obs, [frames[i] for i in keep], own=own)
                for k in out:
                    out[k] += more[k]
                return out, used + used2
    return out, used


def compare(a, b):
    """Largest distance any point moved, with the object it was on. None in both is fine; a changed point count isn't."""
    worst, who = 0.0, None
    for name, before in a.items():
        for x, y in zip(before, b.get(name, [])):
            if x is None and y is None:
                continue
            if x is None or y is None:
                return float('inf'), name
            if x.shape != y.shape:
                x = np.array([x.min(0), x.max(0)])
                y = np.array([y.min(0), y.max(0)])
            d = float(np.sqrt(((x - y) ** 2).sum(1)).max())
            if not np.isfinite(d):
                return float('inf'), name
            if d > worst:
                worst, who = d, name
    return worst, who
