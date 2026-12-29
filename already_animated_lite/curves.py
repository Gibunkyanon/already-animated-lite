# SPDX-License-Identifier: GPL-3.0-or-later
"""Reading and writing animation curves: every action and slot, exact edits, and refitting with as few keys as possible."""
import bpy
import numpy as np


def bags(action, slot):
    """The channel bags that hold this slot's curves."""
    out = []
    for layer in action.layers:
        for strip in layer.strips:
            if strip.type == 'KEYFRAME':
                bag = strip.channelbag(slot)
                if bag is not None:
                    out.append(bag)
    return out


class Take:
    """One action and slot as used by one object."""

    def __init__(self, action, slot):
        self.action, self.slot = action, slot

    @property
    def key(self):
        return (self.action.name_full, self.slot.handle)

    def bag(self, make=False):
        found = bags(self.action, self.slot)
        if found or not make:
            return found[0] if found else None
        layer = self.action.layers[0] if self.action.layers else self.action.layers.new("Layer")
        strip = layer.strips[0] if layer.strips else layer.strips.new(type='KEYFRAME')
        return strip.channelbag(self.slot, ensure=True)

    def curves(self):
        bag = self.bag()
        return list(bag.fcurves) if bag else []

    def find(self, path, index):
        bag = self.bag()
        return bag.fcurves.find(path, index=index) if bag else None

    def channels(self, path, size):
        return [self.find(path, i) for i in range(size)]

    def span(self):
        """First and last key of the whole slot."""
        lo, hi = None, None
        for fc in self.curves():
            if len(fc.keyframe_points):
                a, b = fc.range()
                lo = a if lo is None else min(lo, a)
                hi = b if hi is None else max(hi, b)
        return (lo, hi) if lo is not None else None


def takes_of(ob):
    """Every action the object plays: the active one and the ones on NLA strips."""
    out, seen = [], set()

    def add(action, slot):
        if action is None or slot is None:
            return
        t = Take(action, slot)
        if t.key not in seen:
            seen.add(t.key)
            out.append(t)
    ad = ob.animation_data
    if ad:
        add(ad.action, ad.action_slot)
        for track in ad.nla_tracks:
            for strip in track.strips:
                add(strip.action, strip.action_slot)
    return out


def bone_of(path):
    """The bone name in a path such as pose.bones["Hips"].location"""
    if not path.startswith('pose.bones["'):
        return None
    end = path.find('"]', 12)
    return bpy.utils.unescape_identifier(path[12:end]) if end > 0 else None


def fits(rig, bones):
    return bool(bones) and len(bones & {b.name for b in rig.data.bones}) >= 0.8 * len(bones)


def spare_takes(ob, have):
    """Actions in the file that belong to this object but aren't playing right now, such as a library of clips.
    Returns them, and how many were left out because they would fit another rig in the file just as well."""
    seen, out, unclear = {t.key for t in have}, [], 0
    playing = {t.key for o in bpy.data.objects if o != ob and o.animation_data for t in takes_of(o)}
    others = [o for o in bpy.data.objects if o != ob and o.type == 'ARMATURE'] if ob.type == 'ARMATURE' else []
    for action in bpy.data.actions:
        if action.library or action.override_library:
            continue
        for slot in action.slots:
            if slot.target_id_type not in {'OBJECT', 'UNSPECIFIED'}:
                continue
            t = Take(action, slot)
            if t.key in seen or t.key in playing:
                continue
            named = slot.identifier[2:] == ob.name              # Blender names a slot after the object it was made for
            if ob.type != 'ARMATURE':
                if named:
                    out.append(t)
                continue
            bones = {bone_of(fc.data_path) for fc in t.curves()} - {None}
            if not fits(ob, bones):
                continue
            rivals = [o for o in others if fits(o, bones)]
            if named or not rivals:
                out.append(t)
            elif not any(slot.identifier[2:] == o.name for o in rivals):
                unclear += 1
    return out, unclear


def other_users(take, mine):
    """Names of other objects that play the same action."""
    names = []
    for ob in bpy.data.objects:
        if ob not in mine and ob.animation_data:
            if any(t.key == take.key for t in takes_of(ob)):
                names.append(ob.name)
    return names


KEYS = ('co', 'handle_left', 'handle_right')
ENUMS = ('interpolation', 'handle_left_type', 'handle_right_type', 'type', 'easing')


def save_curve(fc):
    n = len(fc.keyframe_points)
    arrays = {}
    for k in KEYS:
        a = np.empty(n * 2, np.float32)
        fc.keyframe_points.foreach_get(k, a)
        arrays[k] = a
    mods = []
    for m in fc.modifiers:
        props = {p.identifier: getattr(m, p.identifier) for p in m.bl_rna.properties
                 if not p.is_readonly and p.type in {'FLOAT', 'INT', 'BOOLEAN', 'ENUM'} and not getattr(p, 'is_array', False)}
        mods.append((m.type, props))
    return dict(path=fc.data_path, index=fc.array_index, group=fc.group.name if fc.group else "", arrays=arrays,
                enums={k: [getattr(p, k) for p in fc.keyframe_points] for k in ENUMS},
                extra=[(p.amplitude, p.back, p.period) for p in fc.keyframe_points],
                extrapolation=fc.extrapolation, mods=mods, mute=fc.mute, lock=fc.lock, color_mode=fc.color_mode)


def load_curve(bag, s):
    old = bag.fcurves.find(s['path'], index=s['index'])
    if old:
        bag.fcurves.remove(old)
    fc = bag.fcurves.new(s['path'], index=s['index'], group_name=s['group'])
    n = len(s['arrays']['co']) // 2
    fc.keyframe_points.add(n)
    fc.keyframe_points.foreach_set('co', s['arrays']['co'])
    for i, p in enumerate(fc.keyframe_points):
        for k in ENUMS:
            setattr(p, k, s['enums'][k][i])
        p.amplitude, p.back, p.period = s['extra'][i]
    for k in KEYS:
        fc.keyframe_points.foreach_set(k, s['arrays'][k])
    fc.extrapolation, fc.mute, fc.lock, fc.color_mode = s['extrapolation'], s['mute'], s['lock'], s['color_mode']
    for kind, props in s['mods']:
        m = fc.modifiers.new(kind)
        for k, v in props.items():
            try:
                setattr(m, k, v)
            except (AttributeError, TypeError, ValueError):
                pass
    fc.update()
    return fc


class Saved:
    """Every curve of a take on the given paths, so it can be put back exactly."""

    def __init__(self, take, wanted):
        self.take, self.wanted = take, wanted
        self.curves = [save_curve(fc) for fc in take.curves() if wanted(fc.data_path)]

    def restore(self):
        bag = self.take.bag(make=True)
        for fc in [f for f in bag.fcurves if self.wanted(f.data_path)]:
            bag.fcurves.remove(fc)
        for s in self.curves:
            load_curve(bag, s)


def rescale(fc, k=1.0, add=0.0):
    """value -> value * k + add, for keys and handles alike."""
    n = len(fc.keyframe_points)
    for name in KEYS:
        a = np.empty(n * 2, np.float32)
        fc.keyframe_points.foreach_get(name, a)
        a[1::2] = a[1::2].astype(np.float64) * k + add
        fc.keyframe_points.foreach_set(name, a)
    for p in fc.keyframe_points:
        if p.interpolation == 'ELASTIC':
            p.amplitude *= abs(k)
    for m in fc.modifiers:
        if m.type == 'NOISE':
            m.strength *= k
            m.offset *= k
        elif m.type == 'STEPPED' or m.type == 'CYCLES':
            pass
        elif m.type == 'LIMITS':
            lo, hi, ulo, uhi = m.min_y * k + add, m.max_y * k + add, m.use_min_y, m.use_max_y
            if k < 0:
                lo, hi, ulo, uhi = hi, lo, uhi, ulo
            m.min_y, m.max_y, m.use_min_y, m.use_max_y = lo, hi, ulo, uhi
    fc.update()


def needs_whole_scene(fcs):
    """Curves that carry on past their last key, so the sampled range has to cover the scene."""
    return any(fc and (len(fc.modifiers) or fc.extrapolation == 'LINEAR') for fc in fcs)


LOOP = ('mode_before', 'mode_after', 'cycles_before', 'cycles_after')


def loop_of(fcs):
    """If the curves all repeat over the same stretch, the way they repeat; otherwise None."""
    fcs = [f for f in fcs if f and len(f.keyframe_points)]
    if not fcs:
        return None
    spans = {tuple(round(float(x), 3) for x in f.range()) for f in fcs}
    if len(spans) != 1:
        return None
    ways = set()
    for f in fcs:
        mods = [m for m in f.modifiers if not m.mute]
        if len(mods) != 1 or len(f.modifiers) != 1 or mods[0].type != 'CYCLES' or mods[0].use_restricted_range or mods[0].use_influence:
            return None
        ways.add(tuple(getattr(mods[0], k) for k in LOOP))
    if any('MIRROR' in str(w) for w in ways) and len(ways) > 1:
        return None
    return spans.pop(), ways


def loops_on(fcs):
    return {f.array_index: [{k: getattr(m, k) for k in LOOP} for m in f.modifiers if m.type == 'CYCLES'] for f in fcs if f}


def sample(fcs, defaults, times):
    """Values of a set of curves at the given times, one column each."""
    out = np.empty((len(times), len(fcs)))
    for j, fc in enumerate(fcs):
        if fc is None or fc.mute or not (len(fc.keyframe_points) or len(fc.modifiers)):
            out[:, j] = defaults[j]
        else:
            out[:, j] = [fc.evaluate(t) for t in times]
    return out


def key_times(fcs):
    s = set()
    for fc in fcs:
        if fc:
            a = np.empty(len(fc.keyframe_points) * 2, np.float32)
            fc.keyframe_points.foreach_get('co', a)
            s.update(round(float(x), 4) for x in a[0::2])
    return s


def held(fcs):
    """Times of keys that hold their value until the next key (stepped animation)."""
    s = {}
    for fc in fcs:
        if fc:
            for p in fc.keyframe_points:
                t = round(p.co.x, 4)
                s[t] = s.get(t, True) and p.interpolation == 'CONSTANT'
    return {t for t, v in s.items() if v}


def _slopes(t, y):
    """Slope at every sample, from its neighbours."""
    m = np.zeros_like(y)
    if len(t) > 1:
        dt = np.diff(t)[:, None]
        s = np.diff(y, axis=0) / dt
        m[0], m[-1] = s[0], s[-1]
        if len(t) > 2:
            m[1:-1] = (s[:-1] * dt[1:] + s[1:] * dt[:-1]) / (dt[1:] + dt[:-1])
    return m


def _segment(t, y, m, i, j):
    """Best bezier from sample i to sample j. Returns both handle values and the worst error, with where it is."""
    h = t[j] - t[i]
    b0, c0 = y[i] + m[i] * h / 3, y[j] - m[j] * h / 3
    if j - i < 2:
        return b0, c0, np.zeros(y.shape[1]), i
    u = (t[i + 1:j] - t[i]) / h
    v = 1 - u
    B, C = 3 * v * v * u, 3 * v * u * u
    rest = y[i + 1:j] - (v ** 3)[:, None] * y[i] - (u ** 3)[:, None] * y[j]
    w = 1e-6                                                    # a light pull to the natural slope, for short gaps
    a11, a12, a22 = B @ B + w, B @ C, C @ C + w
    r1, r2 = B @ rest + w * b0, C @ rest + w * c0
    det = a11 * a22 - a12 * a12
    b, c = (a22 * r1 - a12 * r2) / det, (a11 * r2 - a12 * r1) / det
    e = np.abs(rest - B[:, None] * b - C[:, None] * c)
    return b, c, e.max(0), i + 1 + int((e / 1.0).max(1).argmax())


def fit(t, y, keys, tol, steps=()):
    """Keys for the columns of y (all columns share key times). The original key times stay, and each stretch between them
    is covered with as few extra keys as possible, on whole frames. Returns (index, hold, left handle, right handle)."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    m = _slopes(t, y)
    where = {round(float(x), 4): i for i, x in enumerate(t)}
    start = sorted({0, len(t) - 1} | {where[k] for k in keys if k in where})
    stepped = {where[k] for k in steps if k in where}
    whole = np.array([i for i, x in enumerate(t) if abs(x - round(x)) < 1e-6], int)
    out = {i: dict(left=None, right=None, hold=False) for i in start}
    for i, j in zip(start, start[1:]):
        if i in stepped and np.all(np.abs(y[i:j] - y[i]) <= tol):
            out[i]['hold'] = True
            # the jump must not bend its neighbours
            m[i] = (y[i] - y[i - 1]) / (t[i] - t[i - 1]) if i else 0
            m[j] = (y[j + 1] - y[j]) / (t[j + 1] - t[j]) if j + 1 < len(t) else 0
    for i, j in zip(start, start[1:]):
        if out[i]['hold']:
            continue
        at = i
        while at < j:
            stops = np.append(whole[(whole > at) & (whole < j)], j)
            lo, hi, best = 0, len(stops) - 1, None
            seg = _segment(t, y, m, at, stops[hi])
            if np.all(seg[2] <= tol):
                best = (hi, seg)
            else:
                hi -= 1
                while lo <= hi:                                 # the furthest frame one curve piece can reach
                    mid = (lo + hi) // 2
                    seg = _segment(t, y, m, at, stops[mid])
                    if np.all(seg[2] <= tol):
                        best, lo = (mid, seg), mid + 1
                    else:
                        hi = mid - 1
            if best is None:                                    # not even one frame: take it, or split inside it if it's a jump
                nxt = stops[0]
                seg = _segment(t, y, m, at, nxt)
                if nxt - at > 1 and np.any(seg[2] > 50 * tol):
                    nxt = at + 1
                    seg = _segment(t, y, m, at, nxt)
            else:
                nxt, seg = stops[best[0]], best[1]
            out.setdefault(int(nxt), dict(left=None, right=None, hold=False))
            out[at]['right'], out[int(nxt)]['left'] = seg[0], seg[1]
            at = int(nxt)
    return [(i, d['hold'], d['left'], d['right']) for i, d in sorted(out.items())]


def write(take, path, columns, t, y, tol, group, keys=(), steps=(), kinds=None, loops=None):
    """Replace the curves at `path` with fitted ones. Columns that never change keep one key at each end only."""
    bag = take.bag(make=True)
    result = fit(t, y, keys, tol, steps)
    third = lambda a, b: (t[b] - t[a]) / 3
    idx = [r[0] for r in result]
    for col, index in enumerate(columns):
        old = bag.fcurves.find(path, index=index)
        color = old.color_mode if old else 'AUTO_RGB'
        if old:
            bag.fcurves.remove(old)
        fc = bag.fcurves.new(path, index=index, group_name=group)
        fc.color_mode = color
        n = len(result)
        fc.keyframe_points.add(n)
        co, hl, hr = np.empty(n * 2, np.float32), np.empty(n * 2, np.float32), np.empty(n * 2, np.float32)
        for k, (i, hold, left, right) in enumerate(result):
            v = y[i, col]
            co[2 * k:2 * k + 2] = t[i], v
            dl = third(idx[k - 1], i) if k else (third(i, idx[k + 1]) if k + 1 < n else 1)
            dr = third(i, idx[k + 1]) if k + 1 < n else dl
            hl[2 * k:2 * k + 2] = t[i] - dl, left[col] if left is not None else v
            hr[2 * k:2 * k + 2] = t[i] + dr, right[col] if right is not None else v
        fc.keyframe_points.foreach_set('co', co)
        for k, (i, hold, left, right) in enumerate(result):
            p = fc.keyframe_points[k]
            p.interpolation = 'CONSTANT' if hold else 'BEZIER'
            sl = (co[2 * k + 1] - hl[2 * k + 1]) / max(co[2 * k] - hl[2 * k], 1e-9)
            sr = (hr[2 * k + 1] - co[2 * k + 1]) / max(hr[2 * k] - co[2 * k], 1e-9)
            kind = 'ALIGNED' if abs(sl - sr) < 1e-4 * (1 + abs(sl)) else 'FREE'
            p.handle_left_type = p.handle_right_type = kind
            p.type = (kinds or {}).get(round(float(t[i]), 4), 'KEYFRAME')
        fc.keyframe_points.foreach_set('handle_left', hl)
        fc.keyframe_points.foreach_set('handle_right', hr)
        for props in (loops or {}).get(index, ()):
            md = fc.modifiers.new('CYCLES')
            for k, v in props.items():
                setattr(md, k, v)
        fc.update()
    return len(result)


def kinds_of(fcs):
    """Breakdowns, extremes and so on, by time."""
    return {round(p.co.x, 4): p.type for fc in fcs if fc for p in fc.keyframe_points}
