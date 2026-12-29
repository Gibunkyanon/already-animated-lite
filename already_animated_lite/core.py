# SPDX-License-Identifier: GPL-3.0-or-later
"""The changes themselves. Each one is worked out from the curves, made, measured, and undone if anything moved."""
import math
import bpy
import numpy as np
from mathutils import Matrix, Vector, Euler, Quaternion
from . import curves as C
from . import check

SOLID = {'MESH', 'CURVE', 'SURFACE', 'LATTICE', 'ARMATURE', 'EMPTY'}
ROT_PATH = {'QUATERNION': ('rotation_quaternion', 4), 'AXIS_ANGLE': ('rotation_axis_angle', 4)}
XFORM = ('location', 'rotation_euler', 'rotation_quaternion', 'rotation_axis_angle', 'scale')
DELTAS = ('delta_location', 'delta_rotation_euler', 'delta_rotation_quaternion', 'delta_scale')
LENGTHS = {  # modifier settings that are distances, so they grow and shrink with the object's own scale
    'SOLIDIFY': ('thickness',), 'DISPLACE': ('strength',), 'SHRINKWRAP': ('offset', 'project_limit'), 'WELD': ('merge_threshold',),
    'MIRROR': ('merge_threshold', 'bisect_threshold'), 'ARRAY': ('constant_offset_displace', 'merge_threshold'), 'BEVEL': ('width',),
    'SCREW': ('screw_offset', 'merge_threshold'), 'SKIN': (), 'REMESH': ('voxel_size',), 'CAST': ('radius', 'size'),
    'WIREFRAME': ('thickness',), 'WAVE': ('height', 'width', 'narrowness', 'speed', 'start_position_x', 'start_position_y', 'falloff_radius'),
    'HOOK': ('falloff_radius',), 'WARP': ('falloff_radius',), 'DATA_TRANSFER': ('max_distance', 'ray_radius'), 'SURFACE_DEFORM': (),
}
NAMES = {'FONT': 'text object', 'META': 'metaball', 'GREASEPENCIL': 'Grease Pencil drawing', 'POINTCLOUD': 'point cloud', 'SURFACE': 'NURBS surface'}


class Refused(Exception):
    """Something this can't do exactly. The text is shown to the person as it is."""


def rot_tol(mode, tol, y):
    """Four-number rotations are more sensitive per number than angles are."""
    if mode == 'QUATERNION':
        return tol / 2
    if mode == 'AXIS_ANGLE':
        return tol / (2 + float(np.abs(y[:, 0]).max()))
    return tol


def rot_path(mode):
    return ROT_PATH.get(mode, ('rotation_euler', 3))


def to_matrix(mode, v):
    if mode == 'QUATERNION':
        q = Quaternion(v)
        q.normalize()
        return q.to_matrix()
    if mode == 'AXIS_ANGLE':
        return Matrix.Rotation(v[0], 3, Vector(v[1:]) if any(v[1:]) else Vector((0, 1, 0)))
    return Euler(v, mode).to_matrix()


def quat(m):
    """Matrix to quaternion in double precision."""
    m = np.array(m, float)[:3, :3]
    t = [1 + m[0, 0] + m[1, 1] + m[2, 2], 1 + m[0, 0] - m[1, 1] - m[2, 2], 1 - m[0, 0] + m[1, 1] - m[2, 2], 1 - m[0, 0] - m[1, 1] + m[2, 2]]
    i = int(np.argmax(t))
    a, b, c = m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]
    d, e, f = m[0, 1] + m[1, 0], m[0, 2] + m[2, 0], m[1, 2] + m[2, 1]
    q = np.array([(t[0], a, b, c), (a, t[1], d, e), (b, d, t[2], f), (c, e, f, t[3])][i])
    return q / np.linalg.norm(q)


def from_matrices(mode, mats):
    """Rotation values for a run of matrices, without jumps between frames."""
    out, prev = [], None
    if mode in ROT_PATH:
        Q = [quat(m) for m in mats]
        for i in range(1, len(Q)):
            if Q[i] @ Q[i - 1] < 0:
                Q[i] = -Q[i]
        if mode == 'QUATERNION':
            return np.array(Q)
        steady = np.array([0.0, 1.0, 0.0])
        big = [q for q in Q if np.linalg.norm(q[1:]) > 1e-3]
        prev_axis, prev_angle = (big[0][1:] / np.linalg.norm(big[0][1:]) if big else steady), 0.0
        for q in Q:
            length = np.linalg.norm(q[1:])
            axis = q[1:] / length if length > 1e-4 else prev_axis   # with no turn there is no axis, so keep the last one
            angle = 2 * math.atan2(q[1:] @ axis, q[0])
            if axis @ prev_axis < 0:
                axis, angle = -axis, -angle
            angle += round((prev_angle - angle) / math.tau) * math.tau
            prev_axis, prev_angle = axis, angle
            out.append((angle, *axis))
        return np.array(out)
    for m in mats:
        prev = m.to_euler(mode, prev) if prev is not None else m.to_euler(mode)
        out.append(tuple(prev))
    return np.array(out, float)


def near(a, b, tol=1e-6):
    return np.all(np.abs(np.asarray(a, float) - np.asarray(b, float)) <= tol)


def number(x):
    s = f"{x:.3f}".rstrip('0').rstrip('.')
    return "0" if s in {"-0", ""} else s


def distance(m, scene):
    """A length in words, following the scene's units."""
    m = m * scene.unit_settings.scale_length
    if scene.unit_settings.system == 'NONE':
        return f"{m:.6f} units"
    if m < 0.0000005:
        return "0 mm"
    if m < 1:
        return f"{m * 1000:.4f} mm" if m < 0.0001 else f"{m * 1000:.3f} mm" if m < 0.01 else f"{m * 100:.1f} cm"
    return f"{m:.2f} m"


class Motion:
    """Location, rotation and scale of an object (or bone) over one take, as numbers."""

    def __init__(self, ob, take, scene, prefix="", also=(), fine=4, only=None):
        self.ob, self.take, self.mode, self.prefix = ob, take, ob.rotation_mode, prefix
        rp, rn = rot_path(self.mode)
        self.rot_name = rp
        find = (lambda p, n: take.channels(prefix + p, n)) if take else (lambda p, n: [None] * n)
        self.loc, self.rot, self.sca = find('location', 3), find(rp, rn), find('scale', 3)
        fcs = [f for f in {'location': self.loc, 'rotation': self.rot}.get(only, self.loc + self.rot + self.sca) if f]
        self.keys, self.steps, self.kinds = C.key_times(fcs), C.held(fcs), C.kinds_of(fcs)
        self.keys |= set(also)
        self.open = C.needs_whole_scene(fcs)
        self.loop = C.loop_of(fcs)
        if self.loop:                                           # a repeating stretch stays a repeating stretch
            still_ways = {w for f in self.rot + self.sca if f for w in [tuple(getattr(m, k) for k in C.LOOP) for m in f.modifiers]}
            if any('OFFSET' in str(w) for w in still_ways):
                self.loop = None
            else:
                self.open = False
        self.loops = {p: C.loops_on(f) for p, f in (('location', self.loc), (rp, self.rot), ('scale', self.sca))} if self.loop else {}
        if self.keys:
            lo, hi = min(self.keys), max(self.keys)
            if self.open:
                lo, hi = min(lo, scene.frame_start), max(hi, scene.frame_end)
            grid = {k / fine for k in range(math.ceil(lo * fine), math.floor(hi * fine) + 1)}
            self.t = np.array(sorted({x for x in grid if all(abs(x - k) > 1e-3 for k in (round(x * fine) / fine,) if k in self.keys and k != x)}
                                     | self.keys | {lo, hi}))
            self.t = self.t[np.insert(np.diff(self.t) > 1e-3, 0, True)]
        else:
            self.t = np.array([float(scene.frame_current)])
        g = self.t
        self.L = C.sample(self.loc, ob.location, g)
        self.Rv = C.sample(self.rot, getattr(ob, rp), g)
        self.S = C.sample(self.sca, ob.scale, g)
        self.dL = self.dS = None
        self.R = [to_matrix(self.mode, v) for v in self.Rv]
        if not prefix:                                          # objects have a second, hidden set of transforms
            dr = ob.delta_rotation_quaternion if self.mode == 'QUATERNION' else ob.delta_rotation_euler
            dm = dr.to_matrix() if self.mode != 'AXIS_ANGLE' else Matrix.Identity(3)
            self.has_delta = not (near(ob.delta_location, (0, 0, 0)) and near(ob.delta_scale, (1, 1, 1))
                                  and near(np.array(dm), np.eye(3)))
            if self.has_delta:
                self.L = self.L + np.array(ob.delta_location)
                self.S = self.S * np.array(ob.delta_scale)
                self.R = [dm @ r for r in self.R]
        else:
            self.has_delta = False

    @property
    def moving(self):
        return bool(self.keys)

    def keyed(self, fcs):
        return any(f and len(f.keyframe_points) for f in fcs)

    def put(self, path, y, fcs, tol, here=True):
        """Write new values. Unkeyed channels that stay still remain plain numbers. `here`: this take is the one playing."""
        ob, still = self.ob, np.all(np.abs(y - y[0]) <= tol)
        had = self.keyed(fcs) or any(f and len(f.modifiers) for f in fcs)
        n = y.shape[1]
        if here:
            setattr(ob, path, y[0] if len(y) == 1 or still else y[int(np.abs(self.t - bpy.context.scene.frame_current).argmin())])
        if still and not had:
            return 0
        group = next((f.group.name for f in fcs if f and f.group), "")
        full = self.prefix + path
        bag = self.take.bag(make=True)
        if fcs and fcs[0] and fcs[0].data_path != full:
            for f in [f for f in fcs if f]:
                bag.fcurves.remove(f)
        if still:                                               # keep the original key times, all at one value
            tol = max(tol, 1e-9)
        loops = self.loops.get(path) if self.loop else None
        if loops is not None and not any(loops.values()):       # this channel starts moving because another one repeats
            first = next(iter(w for w in self.loop[1]))
            loops = {i: [dict(zip(C.LOOP, first))] for i in range(n)}
        elif loops:
            common = next(v for v in loops.values() if v)
            loops = {i: loops.get(i) or common for i in range(n)}
        return C.write(self.take, full, range(n), self.t, y, tol, group, self.keys, self.steps, self.kinds, loops)


class Safety:
    """A copy of everything a change touches."""

    def __init__(self):
        self.props, self.takes, self.data, self.undo = [], [], [], []

    def keep(self, owner, *names):
        for n in names:
            v = getattr(owner, n)
            if isinstance(v, Matrix):
                v = v.copy()
            elif hasattr(v, '__len__') and not isinstance(v, (str, bytes)):
                v = tuple(v)
            self.props.append((owner, n, v))

    def keep_object(self, ob):
        self.keep(ob, 'rotation_mode', *XFORM, 'delta_location', 'delta_rotation_euler', 'delta_rotation_quaternion', 'delta_scale',
                  'parent', 'parent_type', 'parent_bone', 'matrix_parent_inverse', 'empty_display_size')

    def keep_take(self, take, wanted):
        self.takes.append(C.Saved(take, wanted))

    def keep_data(self, ob):
        """A copy of the shape itself. Rigs are put back by reversing the change instead."""
        self.data.append((ob, ob.data, ob.data.name, ob.data.copy()))

    def restore(self):
        for fn in reversed(self.undo):
            fn()
        for s in self.takes:
            s.restore()
        for ob, data, name, copy in self.data:
            data.user_remap(copy)
            kind = getattr(bpy.data, {'MESH': 'meshes', 'LATTICE': 'lattices'}.get(ob.type, 'curves'))
            kind.remove(data)
            copy.name = name
        for owner, n, v in self.props:
            try:
                setattr(owner, n, v)
            except (AttributeError, TypeError):
                pass

    def forget(self):
        for ob, data, name, copy in self.data:
            kind = getattr(bpy.data, {'MESH': 'meshes', 'LATTICE': 'lattices'}.get(ob.type, 'curves'))
            kind.remove(copy)


def drivers_on(ob, paths):
    ad = ob.animation_data
    return [d for d in ad.drivers if d.data_path in paths] if ad else []


def stop_if_unsafe(ob, takes):
    if ob.library or (ob.data and ob.data.library):
        raise Refused(f"{ob.name} is linked from another file. Open that file, or make it local first.")
    if ob.type not in SOLID:
        raise Refused(f"{ob.name} is a {NAMES.get(ob.type) or ob.type.replace('_', ' ').lower()}. This works on meshes, curves, lattices, empties and rigs.")
    if drivers_on(ob, XFORM + DELTAS):
        raise Refused(f"{ob.name} is moved by a driver, so there are no keys to correct.")
    for t in takes:
        if t.action.library:
            raise Refused(f"The action {t.action.name} is linked from another file.")
        if any(fc.data_path in DELTAS for fc in t.curves()):
            raise Refused(f"{ob.name} has keys on its delta transforms, which this can't correct.")


def tell_spare(ob, extra, unclear, did, notes):
    if extra:
        many = len(extra) > 1
        notes.append(f"{len(extra)} other action{'s' if many else ''} made for {ob.name} {'were' if many else 'was'} {did} too.")
    if unclear:
        many = unclear > 1
        notes.append(f"{unclear} unused action{'s fit' if many else ' fits'} another rig as well, so {'they were' if many else 'it was'} left alone. "
                     f"Put {'them' if many else 'it'} on {ob.name}'s NLA tracks first if {'they belong' if many else 'it belongs'} here.")


def carry(parent, bone=""):
    """The matrix a child rides on."""
    if bone and parent.type == 'ARMATURE' and bone in parent.pose.bones:
        b = parent.pose.bones[bone]
        if b.bone.use_relative_parent:
            return parent.matrix_world @ b.matrix_channel
        return parent.matrix_world @ b.matrix @ Matrix.Translation((0, b.bone.length, 0))
    return parent.matrix_world.copy()


def own_data(ob, notes):
    """Give the object its own copy when its shape is shared, so the others don't change."""
    if ob.data and ob.data.users - (1 if ob.data.use_fake_user else 0) > 1:
        n = ob.data.users - (1 if ob.data.use_fake_user else 0) - 1
        ob.data = ob.data.copy()
        notes.append(f"{ob.name} shared its shape with {n} other object{'s' if n > 1 else ''}, so it now has its own copy.")


def tolerance(ob, want):
    """How far channels may be off so that the surface stays within `want` metres."""
    r = max(0.05, max((Vector(c).length for c in ob.bound_box), default=1.0) * max(abs(s) for s in ob.scale)) if ob.type in check.SHAPED else 1.0
    if ob.type == 'ARMATURE':
        r = max([r] + [(b.tail_local.length * max(abs(s) for s in ob.scale)) for b in ob.data.bones])
    for c in ob.children_recursive:
        r = max(r, (c.matrix_world.translation - ob.matrix_world.translation).length + (max(c.dimensions, default=0) if c.type in check.SHAPED else 1.0))
    return want / 3, want / (3 * r), want / (3 * r)


def rest_scale(rig, s, safety):
    """Settings on a rig that are lengths, so they need the same scaling as the bones."""
    for b in rig.pose.bones:
        if b.custom_shape:
            safety.keep(b, 'custom_shape_translation')
            b.custom_shape_translation = [v * s for v in b.custom_shape_translation]
            if not b.use_custom_shape_bone_size:
                safety.keep(b, 'custom_shape_scale_xyz')
                b.custom_shape_scale_xyz = [v * s for v in b.custom_shape_scale_xyz]
        for c in b.constraints:
            names = {'LIMIT_LOCATION': ('min_x', 'min_y', 'min_z', 'max_x', 'max_y', 'max_z') if c.owner_space != 'WORLD' else (),
                     'STRETCH_TO': ('rest_length',),
                     'FLOOR': ('offset',) if getattr(c, 'owner_space', '') != 'WORLD' else (),
                     }.get(c.type, ())
            if c.type == 'ACTION' and c.transform_channel.startswith('LOCATION') and c.target_space != 'WORLD':
                names = ('min', 'max')
            if c.type == 'TRANSFORM':
                if c.map_from == 'LOCATION' and c.target_space != 'WORLD':
                    names += tuple(f'from_{a}_{x}' for a in ('min', 'max') for x in 'xyz')
                if c.map_to == 'LOCATION' and c.owner_space != 'WORLD':
                    names += tuple(f'to_{a}_{x}' for a in ('min', 'max') for x in 'xyz')
            for n in names:
                safety.keep(c, n)
                setattr(c, n, getattr(c, n) * s)


def scale_modifiers(ob, s, safety):
    for md in ob.modifiers:
        names = LENGTHS.get(md.type, ())
        if md.type == 'BEVEL' and md.offset_type in {'PERCENT', 'ABSOLUTE'} - ({'ABSOLUTE'}):
            names = ()
        for n in names:
            v = getattr(md, n, None)
            if v is None:
                continue
            safety.keep(md, n)
            setattr(md, n, [x * s for x in v] if hasattr(v, '__len__') else v * s)


def reshape(ob, A, safety, notes, keep=True):
    """Put the matrix into the shape itself."""
    A4 = A.to_4x4() if len(A) == 3 else A
    if ob.type == 'EMPTY':
        s = A4.to_3x3().median_scale
        ob.empty_display_size *= s
        return
    own_data(ob, notes)
    if ob.type == 'ARMATURE':
        def turn(m, d=ob.data):
            d.transform(m)
            d.update_tag()
            ob.update_tag()
        turn(A4)
        safety.undo.append(lambda m=A4.inverted(): turn(m))
        return
    if keep:
        safety.keep_data(ob)
    if ob.type == 'LATTICE' or ob.type in {'CURVE', 'SURFACE', 'MESH'}:
        ob.data.transform(A4, shape_keys=True)
    if ob.type == 'MESH':
        if A4.determinant() < 0:
            ob.data.flip_normals()
        ob.data.update()


def carrier(k):
    """The matrix a child rides on, before its own parent-inverse and transform."""
    if not k.parent_type.startswith('VERTEX'):
        return carry(k.parent, k.parent_bone if k.parent_type == 'BONE' else "")
    own = k.matrix_parent_inverse @ k.matrix_basis
    if abs(own.determinant()) < 1e-20:
        raise Refused(f"{k.name} is parented here and has a scale of 0 on this frame. Go to a frame where it can be seen.")
    return k.matrix_world @ own.inverted()


def start_scale(ob):
    """The scale that goes into the shape, taken on the current frame."""
    s0 = Vector(a * b for a, b in zip(ob.scale, ob.delta_scale))
    if min(abs(x) for x in s0) < 1e-8:
        raise Refused(f"{ob.name} has a scale of 0 on this frame. Go to a frame where it can be seen, then try again.")
    if near(s0, (1, 1, 1), 1e-7):
        raise Refused(f"{ob.name} already has a clean scale. Nothing to do.")
    if ob.type == 'ARMATURE' and (not near(s0, [s0[0]] * 3, 1e-5 * abs(s0[0])) or s0[0] <= 0):
        raise Refused(f"{ob.name} is scaled unevenly ({', '.join(number(x) for x in s0)}). Bones can't be stretched like that. "
                      "Make the three numbers equal and positive first.")
    return s0


def apply_scale(ob, scene, want, safety, notes, spare=True):
    """Put the scale into the shape and correct every curve that depends on it."""
    takes = C.takes_of(ob)
    stop_if_unsafe(ob, takes)
    rig = ob.type == 'ARMATURE'
    tl, tr, ts = tolerance(ob, want)
    s0 = start_scale(ob)
    grown = s0[0] if rig else 1.0
    pose_takes = list(takes)
    if spare:
        lengths = rig and abs(grown - 1) > 1e-7
        found, unclear = C.spare_takes(ob, takes)
        extra = [t for t in found if lengths or any(fc.data_path in XFORM for fc in t.curves())]
        pose_takes += extra
        tell_spare(ob, extra, unclear if lengths else 0, "corrected", notes)
    for t in pose_takes:
        shared = C.other_users(t, [ob])
        if shared:
            raise Refused(f"The action {t.action.name} is also used by {', '.join(shared[:3])}. "
                          f"Give {ob.name} its own copy of the action first, or the others would change.")

    # 1. work everything out before touching anything
    plans = [(t, Motion(ob, t, scene)) for t in (takes or [None]) + pose_takes[len(takes):]]
    kids = [k for k in bpy.data.objects if k.parent == ob]
    bpy.context.view_layer.update()
    ride = {k: carrier(k) for k in kids}
    ties = []
    for other in bpy.data.objects:
        holders = [other] + (list(other.pose.bones) if other.type == 'ARMATURE' and other.pose else [])
        for h in holders:
            for c in h.constraints:
                if c.type == 'CHILD_OF' and c.target == ob:
                    b = ob.pose.bones.get(c.subtarget) if c.subtarget else None
                    ties.append((c, b.name if b else None, ob.matrix_world @ b.matrix if b else ob.matrix_world.copy()))

    # 2. keep copies
    safety.keep_object(ob)
    names = set(XFORM)
    for t in pose_takes:
        safety.keep_take(t, lambda p: p in names or p.startswith('pose.bones['))
    for k in kids:
        safety.keep_object(k)
    for c, _, _ in ties:
        safety.keep(c, 'inverse_matrix')

    # 3. the object's own curves
    for n, (t, m) in enumerate(plans):
        here = n == 0
        if m.has_delta:
            y = from_matrices(m.mode, m.R)
            m.put('location', m.L, m.loc, tl, here)
            m.put(m.rot_name, y, m.rot, rot_tol(m.mode, tr, y), here)
            m.put('scale', m.S / np.array(s0), m.sca, ts, here)
        else:
            for i, fc in enumerate(m.sca):
                if fc:
                    C.rescale(fc, 1.0 / s0[i])
    ob.scale = (1, 1, 1)
    if any(m.has_delta for _, m in plans):
        ob.delta_location, ob.delta_scale = (0, 0, 0), (1, 1, 1)
        ob.delta_rotation_euler, ob.delta_rotation_quaternion = (0, 0, 0), (1, 0, 0, 0)
        notes.append(f"{ob.name}'s delta transforms were folded into the normal ones.")

    # 4. the shape
    reshape(ob, Matrix.Diagonal(s0), safety, notes)
    if near(s0, [s0[0]] * 3, 1e-6 * abs(s0[0])) and ob.type != 'EMPTY':
        scale_modifiers(ob, abs(s0[0]), safety)

    # 5. bones keep their moves in their own lengths
    if rig:
        for b in ob.pose.bones:
            safety.keep(b, 'location')
            for t in pose_takes:
                for fc in t.channels(b.path_from_id('location'), 3):
                    if fc:
                        C.rescale(fc, grown)
            b.location = [v * grown for v in b.location]
        if abs(grown - 1) > 1e-9:
            rest_scale(ob, grown, safety)

    # 6. everything that rides on it stays where it was
    check.set_frame(scene, scene.frame_current + scene.frame_subframe)
    bpy.context.view_layer.update()
    for k in kids:
        now = carrier(k)
        fix = now.inverted() @ ride[k]
        skin = k.type == 'MESH' and rig and any(md.type == 'ARMATURE' and md.object == ob for md in k.modifiers)
        plain = not (k.animation_data and any(fc.data_path in XFORM for t in C.takes_of(k) for fc in t.curves())) and not k.constraints
        if skin and plain and not drivers_on(k, XFORM + DELTAS):
            full = fix @ k.matrix_parent_inverse @ k.matrix_basis   # the skin takes the same clean-up, so it ends at scale 1 too
            grandkids = [g for g in bpy.data.objects if g.parent == k]
            for g in grandkids:
                safety.keep_object(g)
            reshape(k, full, safety, notes)
            if abs(full.to_scale()[0] - 1) > 1e-6:
                scale_modifiers(k, full.median_scale, safety)
            k.matrix_parent_inverse = Matrix.Identity(4)
            k.location, k.scale = (0, 0, 0), (1, 1, 1)
            k.rotation_euler, k.rotation_quaternion, k.rotation_axis_angle = (0, 0, 0), (1, 0, 0, 0), (0, 0, 1, 0)
            k.delta_location, k.delta_scale = (0, 0, 0), (1, 1, 1)
            k.delta_rotation_euler, k.delta_rotation_quaternion = (0, 0, 0), (1, 0, 0, 0)
            for g in grandkids:
                g.matrix_parent_inverse = full @ g.matrix_parent_inverse
        else:
            k.matrix_parent_inverse = fix @ k.matrix_parent_inverse
    for c, bone, was in ties:
        now = ob.matrix_world @ ob.pose.bones[bone].matrix if bone else ob.matrix_world
        c.inverse_matrix = now.inverted() @ was @ c.inverse_matrix
    bpy.context.view_layer.update()
