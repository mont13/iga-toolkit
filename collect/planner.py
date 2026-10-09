"""Layout planning for autonomous collection (plan section 4).

A layout transition = a sequence of moves (pick object from its current place, carry at
transfer height, place at the new random place or at a parking slot outside the view).
Every move is checked against the positions of the other objects AT THAT MOMENT:
  * placement centres at least sampling.min_separation_m apart (>= 0.10 m),
  * open fingers (two rectangles along the closing axis) do not touch a neighbour,
  * the gripper body does not come down onto a taller neighbour,
  * all poses are inside the workspace / motion box (robot-side IK check comes later),
  * final layout: every present object fully inside the image, absent object out of view,
    occlusion only in occlusion layouts and only within [occlusion_min, occlusion_max].
"""
from __future__ import annotations

import itertools
import math
from dataclasses import asdict, dataclass, field

import numpy as np

from geometry.camera import CameraModel
from geometry.planes import Plane
from geometry.shapes import footprint_radius, visibility_masks
from robot.safety import tool_down_pose

HALF_PI = math.pi / 2


class PlanningError(RuntimeError):
    pass


@dataclass
class Placement:
    id: str
    x: float
    y: float
    yaw: float = 0.0
    where: str = 'table'          # table | parking | operator (not yet inserted)
    slot: int | None = None


@dataclass
class Move:
    object_id: str
    pick_x: float
    pick_y: float
    pick_alpha: float             # closing-axis angle in the base frame (rad)
    center: bool                  # two grasps rotated by 90 deg at the pick place
    center_alpha2: float | None
    place_x: float
    place_y: float
    place_alpha: float
    place_where: str              # table | parking
    place_slot: int | None
    new_yaw: float
    held_rho: float               # (closing axis - object yaw) while held: 0 or pi/2
    insert: bool = False          # pick from the insert spot (object put there by the operator)
    center_postponed: bool = False  # centering requested but blocked by neighbours -> next layout


@dataclass
class LayoutPlan:
    index: int
    layout_id: str
    condition: str                # normal | occlusion | absent
    absent_id: str | None
    occluder_id: str | None
    occluded_id: str | None
    final: dict                   # id -> Placement (as dict)
    moves: list
    predicted: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    attempts: int = 0

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


class Context:
    """Static geometry for planning: config, table plane, camera (may be None for dry runs)."""

    def __init__(self, cfg: dict, table: Plane, camera: CameraModel | None):
        self.cfg = cfg
        self.table = table
        self.camera = camera
        self.objects = {o['id']: o for o in cfg['objects']}
        self.order_ids = [o['id'] for o in cfg['objects']]
        w = cfg['workspace']
        m = w['edge_margin_m']
        self.x_range = (w['x_m'][0] + m, w['x_m'][1] - m)
        self.y_range = (w['y_m'][0] + m, w['y_m'][1] - m)
        self.sep = float(cfg['sampling']['min_separation_m'])
        self.g = cfg['gripper']
        self.parking = [tuple(s) for s in cfg['parking']['slots_xy_m']]
        self.insert_xy = tuple(cfg['centering']['insert_xy_m']) if cfg['centering'].get('insert_xy_m') else None
        self.closing_offset = math.radians(float(self.g['closing_axis_deg']))
        self.yaw_lo, self.yaw_hi = (math.radians(v) for v in cfg['robot']['yaw_limits_deg'])
        corners = [(x, y) for x in cfg['workspace']['x_m'] for y in cfg['workspace']['y_m']] + self.parking
        if self.insert_xy:
            corners.append(self.insert_xy)
        table_top = max(float(table.z_at(x, y)) for x, y in corners)
        self.max_height = max(o['height_m'] for o in cfg['objects'])
        max_r = max(footprint_radius(o) for o in cfg['objects'])
        # free radius around the insert mark: open fingers in both centering directions + neighbour
        self.insert_clearance = max(self.sep, float(self.g['max_opening_m']) / 2 + float(self.g['finger_thickness_m'])
                                    + max_r + float(self.g['collision_margin_m']))
        self.max_grasp = max(float(o.get('grasp_height_m', o['height_m'] / 2)) for o in cfg['objects'])
        # TCP height during transfer: the carried object hangs grasp_height below the TCP, so its
        # bottom stays >= transfer_clearance_m above the tallest standing object (plan 4.5).
        self.transfer_z = table_top + self.max_height + self.max_grasp + float(cfg['motion']['transfer_clearance_m'])

    # --- gripper geometry ----------------------------------------------------------
    def opening(self, obj: dict) -> float:
        return float(self.g['max_opening_m'])

    def grasp_z(self, obj: dict, x: float, y: float) -> float:
        return float(self.table.z_at(x, y)) + float(obj.get('grasp_height_m', obj['height_m'] / 2))

    def gripper_yaw(self, alpha: float) -> float:
        """Tool yaw for a closing-axis angle, using the 180-degree symmetry to stay in limits."""
        theta = alpha - self.closing_offset
        for k in range(-3, 4):
            cand = theta + k * math.pi
            if self.yaw_lo - 1e-9 <= cand <= self.yaw_hi + 1e-9:
                return cand
        raise PlanningError(f'closing axis {math.degrees(alpha):.1f} deg not reachable within yaw limits')

    def pose(self, x: float, y: float, z: float, alpha: float) -> list[float]:
        return tool_down_pose(self.cfg, x, y, z, self.gripper_yaw(alpha))

    def fingers_clear(self, x: float, y: float, alpha: float, obj: dict, others: list[tuple]) -> bool:
        """others: [(x, y, footprint_radius, top_z)] of objects currently on the table."""
        t = float(self.g['finger_thickness_m'])
        fw = float(self.g['finger_width_m'])
        margin = float(self.g['collision_margin_m'])
        o = self.opening(obj)
        c, s = math.cos(alpha), math.sin(alpha)
        for sign in (1.0, -1.0):
            fx, fy = x + sign * (o / 2 + t / 2) * c, y + sign * (o / 2 + t / 2) * s
            for ox, oy, r, _ in others:
                dx, dy = ox - fx, oy - fy
                u, w = dx * c + dy * s, -dx * s + dy * c
                du, dw = max(abs(u) - t / 2, 0.0), max(abs(w) - fw / 2, 0.0)
                if math.hypot(du, dw) < r + margin:
                    return False
        tcp_z = self.grasp_z(obj, x, y)
        body_bottom = tcp_z + float(self.g['finger_length_m'])
        for ox, oy, r, top in others:
            if math.hypot(ox - x, oy - y) < float(self.g['body_radius_m']) + r and top > body_bottom - margin:
                return False
        return True

    def obstacles(self, state: dict, exclude: str) -> list[tuple]:
        out = []
        for pid, p in state.items():
            if pid == exclude or p.where == 'operator':
                continue
            obj = self.objects[pid]
            out.append((p.x, p.y, footprint_radius(obj), float(self.table.z_at(p.x, p.y)) + obj['height_m']))
        return out

    def in_workspace(self, x: float, y: float) -> bool:
        return self.x_range[0] <= x <= self.x_range[1] and self.y_range[0] <= y <= self.y_range[1]

    def static_check(self) -> list[str]:
        """Configuration problems that make planning impossible (Czech, for the operator)."""
        problems = []
        if self.insert_xy and not (self.cfg['workspace']['x_m'][0] <= self.insert_xy[0] <= self.cfg['workspace']['x_m'][1]
                                   and self.cfg['workspace']['y_m'][0] <= self.insert_xy[1] <= self.cfg['workspace']['y_m'][1]):
            problems.append(f'místo vložení {self.insert_xy} leží mimo pracovní prostor')
        if self.camera is None:
            return problems
        ws = self.cfg['workspace']
        corners = [[x, y, float(self.table.z_at(x, y)) + h] for x in ws['x_m'] for y in ws['y_m']
                   for h in (0.0, self.max_height)]
        if not self.camera.in_image(self.camera.project(corners)).all():
            problems.append('rohy pracovního prostoru (i ve výšce nejvyššího předmětu) nejsou celé v záběru kamery')
        for k, slot in enumerate(self.parking):
            for oid, obj in self.objects.items():
                vis = visibility_masks(self.camera, [{'obj': obj, 'x': slot[0], 'y': slot[1], 'yaw': 0.0}],
                                       self.table, scale=0.5)[oid]
                if vis['inside_fraction'] > 0.0:
                    problems.append(f'odkládací místo {k} {list(slot)} je v záběru kamery (předmět {oid} by byl vidět)')
                    break
        return problems


def schedule(cfg: dict, n_layouts: int, n_absent: int, seed: int, object_ids: list[str]) -> list[dict]:
    """Pre-registered layout conditions. Layouts 1-2 always have all objects present (colour learning,
    operator watching). Absent objects cycle through the object list."""
    if n_absent > max(0, n_layouts - 2):
        raise PlanningError('too many absent layouts for the number of layouts')
    rng = np.random.default_rng(seed)
    candidates = list(range(3, n_layouts + 1))
    absent = sorted(rng.choice(candidates, size=n_absent, replace=False).tolist()) if n_absent else []
    remaining = [k for k in range(2, n_layouts + 1) if k not in absent]
    n_occ = int(round(float(cfg['sampling']['occlusion_share']) * len(remaining)))
    occl = sorted(rng.choice(remaining, size=min(n_occ, len(remaining)), replace=False).tolist()) if n_occ else []
    out = []
    for k in range(1, n_layouts + 1):
        entry = {'index': k, 'layout_id': f'L{k:04d}', 'condition': 'normal', 'absent_id': None}
        if k in absent:
            entry['condition'] = 'absent'
            entry['absent_id'] = object_ids[absent.index(k) % len(object_ids)]
        elif k in occl:
            entry['condition'] = 'occlusion'
        out.append(entry)
    return out


def _wrap_pi(a: float) -> float:
    return a % math.pi


def _pick_alphas(ctx: Context, obj: dict, p: Placement, rng, insert: bool = False) -> list[float]:
    if obj['shape'] == 'box':
        if insert:      # operator puts boxes with the width along robot x: first grasp along x
            return [0.0]
        cands = [_wrap_pi(p.yaw), _wrap_pi(p.yaw + HALF_PI)]
        rng.shuffle(cands)
        return cands
    cands = [k * math.pi / 12 for k in range(12)]
    rng.shuffle(cands)
    return cands


def _place_alphas(ctx: Context, obj: dict, rho: float, old_yaw: float, rng) -> list[float]:
    if obj['shape'] == 'box' and not obj.get('random_yaw', False):
        return [_wrap_pi(old_yaw + rho)]
    return [float(a) for a in rng.uniform(0, math.pi, 12)]


def _plan_move(ctx: Context, state: dict, oid: str, target: Placement, center: bool, insert: bool, rng) -> Move | None:
    obj = ctx.objects[oid]
    cur = state[oid]
    others = ctx.obstacles(state, oid)
    px, py = (ctx.insert_xy if insert else (cur.x, cur.y))
    if insert:
        cur = Placement(oid, px, py, 0.0, 'operator')
    pick = None
    postponed = False
    for want_center in ([True, False] if (center and not insert) else [center]):
        for alpha in _pick_alphas(ctx, obj, cur, rng, insert):
            if not ctx.fingers_clear(px, py, alpha, obj, others):
                continue
            alpha2 = None
            if want_center:
                alpha2 = _wrap_pi(alpha + HALF_PI)
                if not ctx.fingers_clear(px, py, alpha2, obj, others):
                    continue
            pick = (alpha, alpha2)
            break
        if pick is not None:
            postponed = center and not want_center
            center = want_center
            break
    if pick is None:
        return None
    hold_alpha = pick[1] if center else pick[0]
    # relative angle of the object while held (boxes: 0 or pi/2); after centering the box yaw is
    # whatever it was when inserted; we track it as the yaw at the pick place.
    rho = _wrap_pi(hold_alpha - cur.yaw) if obj['shape'] == 'box' else 0.0
    if obj['shape'] == 'box':
        rho = 0.0 if min(rho, math.pi - rho) < 1e-6 else HALF_PI
    # place: the target must be free NOW (others at their current positions, incl. parking slots)
    r_self = footprint_radius(obj)
    margin = float(ctx.g['collision_margin_m'])
    for ox, oy, r, _ in others:
        d = math.hypot(target.x - ox, target.y - oy)
        if (target.where == 'table' and d < ctx.sep - 1e-12) or d < r_self + r + margin:
            return None
    for alpha in _place_alphas(ctx, obj, rho, cur.yaw, rng):
        if target.where == 'table' and not ctx.fingers_clear(target.x, target.y, alpha, obj, others):
            continue
        new_yaw = _wrap_pi(alpha - rho) if obj['shape'] == 'box' else 0.0   # boxes: 180-degree symmetric
        return Move(oid, px, py, pick[0], center, pick[1], target.x, target.y, alpha, target.where, target.slot,
                    new_yaw, rho, insert, postponed)
    return None


def _sample_xy(ctx: Context, rng) -> tuple[float, float]:
    return float(rng.uniform(*ctx.x_range)), float(rng.uniform(*ctx.y_range))


def _far(ctx: Context, x: float, y: float) -> float:
    return math.hypot(x, y)       # robot base is the origin of the base frame


def _sample_targets(ctx: Context, entry: dict, present: list[str], rng) -> tuple[dict, dict] | None:
    """Random final positions for present objects; occlusion pair if requested."""
    pos = {}
    info = {'occluder_id': None, 'occluded_id': None}
    ids = list(present)
    rng.shuffle(ids)
    if entry['condition'] == 'occlusion' and len(ids) >= 2 and ctx.camera is not None:
        a_id, b_id = ids[0], ids[1]
        ax, ay = _sample_xy(ctx, rng)
        cx, cy = ctx.camera.center_base[:2]
        u = np.array([ax - cx, ay - cy])
        u /= max(np.linalg.norm(u), 1e-9)
        perp = np.array([-u[1], u[0]])
        d = ctx.sep + rng.uniform(0.0, 0.05)
        lat = rng.uniform(-0.035, 0.035)
        bx, by = ax + d * u[0] + lat * perp[0], ay + d * u[1] + lat * perp[1]
        if not ctx.in_workspace(bx, by):
            return None
        pos[a_id], pos[b_id] = (ax, ay), (bx, by)
        info = {'occluder_id': a_id, 'occluded_id': b_id}
        ids = ids[2:]
    for oid in ids:
        for _ in range(60):
            x, y = _sample_xy(ctx, rng)
            if all(math.hypot(x - qx, y - qy) >= ctx.sep for qx, qy in pos.values()):
                if ctx.insert_xy is None or entry.get('insertion') is not True or \
                        math.hypot(x - ctx.insert_xy[0], y - ctx.insert_xy[1]) >= ctx.insert_clearance:
                    pos[oid] = (x, y)
                    break
        else:
            return None
    if any(math.hypot(a[0] - b[0], a[1] - b[1]) < ctx.sep for a, b in itertools.combinations(pos.values(), 2)):
        return None
    return pos, info


def predict_view(ctx: Context, final: dict) -> dict:
    if ctx.camera is None:
        return {}
    placed = [{'obj': ctx.objects[p.id], 'x': p.x, 'y': p.y, 'yaw': p.yaw} for p in final.values()
              if p.where in ('table', 'parking')]
    vis = visibility_masks(ctx.camera, placed, ctx.table, scale=0.5)
    return {oid: {k: v[k] for k in ('occluded_fraction', 'visible_px', 'inside_fraction', 'full_px')}
            for oid, v in vis.items()}


def _view_ok(ctx: Context, entry: dict, final: dict, view: dict, info: dict) -> tuple[bool, str]:
    s = ctx.cfg['sampling']
    if ctx.camera is None:
        return True, 'no camera: view not checked'
    for oid, p in final.items():
        v = view.get(oid)
        if v is None:
            continue
        if p.where == 'table':
            if v['inside_fraction'] < 0.999:
                return False, f'{oid} not fully in image'
            if v['visible_px'] < float(s['min_visible_px']):
                return False, f'{oid} visible area too small'
            if oid == info.get('occluded_id'):
                if not float(s['occlusion_min']) <= v['occluded_fraction'] <= float(s['occlusion_max']):
                    return False, f'occlusion {v["occluded_fraction"]:.2f} outside range'
            elif v['occluded_fraction'] > 0.05:
                return False, f'{oid} unintentionally occluded ({v["occluded_fraction"]:.2f})'
        elif p.where == 'parking' and v['inside_fraction'] > 0.0:
            return False, f'parked {oid} is visible in the image'
    return True, ''


def plan_layout(ctx: Context, state: dict, entry: dict, centering: bool, rng, insertion: bool = False,
                max_tries: int | None = None) -> LayoutPlan:
    """Plan the transition from `state` (id -> Placement) to a new random layout for `entry`."""
    max_tries = int(max_tries or ctx.cfg['sampling']['max_tries'])
    center_ids = set(ctx.order_ids) if centering is True else set(centering or ())
    absent_id = entry.get('absent_id')
    if absent_id and ctx.camera is not None:
        slot = ctx.order_ids.index(absent_id) % len(ctx.parking)
        vis = visibility_masks(ctx.camera, [{'obj': ctx.objects[absent_id], 'x': ctx.parking[slot][0],
                                             'y': ctx.parking[slot][1], 'yaw': 0.0}], ctx.table, 0.5)[absent_id]
        if vis['inside_fraction'] > 0.0:
            raise PlanningError(f'odkládací místo {ctx.parking[slot]} je v záběru kamery - posuň ho v konfiguraci')
    present = [oid for oid in ctx.order_ids if oid != absent_id]
    entry = dict(entry, insertion=insertion)
    best_occl = None
    reasons: dict[str, int] = {}
    for attempt in range(1, max_tries + 1):
        sampled = _sample_targets(ctx, entry, present, rng)
        if sampled is None:
            reasons['sampling'] = reasons.get('sampling', 0) + 1
            continue
        pos, info = sampled
        final = {}
        for oid in ctx.order_ids:
            if oid == absent_id:
                slot = ctx.order_ids.index(oid) % len(ctx.parking)
                final[oid] = Placement(oid, *ctx.parking[slot], yaw=0.0, where='parking', slot=slot)
            else:
                final[oid] = Placement(oid, *pos[oid])
        # move order: absent first (frees space), then far-from-base first
        movers = [oid for oid in ctx.order_ids]
        base_order = sorted(movers, key=lambda o: (o != absent_id, -_far(ctx, final[o].x, final[o].y)))
        orders = [base_order] + [list(p) for p in itertools.permutations(movers) if list(p) != base_order]
        plan_moves = None
        for order in orders[:6]:
            sim = {k: Placement(**asdict(v)) for k, v in state.items()}
            moves = []
            ok = True
            for oid in order:
                target = final[oid]
                cur = sim[oid]
                if cur.where == target.where == 'parking' and cur.slot == target.slot:
                    continue            # stays parked
                mv = _plan_move(ctx, sim, oid, target, (oid in center_ids) or insertion, insertion, rng)
                if mv is None:
                    ok = False
                    break
                moves.append(mv)
                sim[oid] = Placement(oid, target.x, target.y, mv.new_yaw if target.where == 'table' else 0.0,
                                     target.where, target.slot)
            if ok:
                plan_moves, final_state = moves, sim
                break
        if plan_moves is None:
            reasons['fingers/order'] = reasons.get('fingers/order', 0) + 1
            continue
        view = predict_view(ctx, final_state)
        ok, why = _view_ok(ctx, entry, final_state, view, info)
        if not ok:
            key = 'occlusion' if 'occlusion' in why else ('visibility' if 'image' in why or 'visible' in why
                                                          else 'occluded')
            reasons[key] = reasons.get(key, 0) + 1
            if info.get('occluded_id') and 'occlusion' in why:
                occ = view.get(info['occluded_id'], {}).get('occluded_fraction', 0)
                if best_occl is None or occ > best_occl[0]:
                    best_occl = (occ, plan_moves, final_state, view, info)
            continue
        notes = [f'centering of {m.object_id} postponed (neighbours block the fingers)'
                 for m in plan_moves if m.center_postponed]
        return LayoutPlan(entry['index'], entry['layout_id'], entry['condition'], absent_id,
                          info.get('occluder_id'), info.get('occluded_id'),
                          {k: asdict(v) for k, v in final_state.items()}, [asdict(m) for m in plan_moves],
                          view, notes, attempt)
    if entry['condition'] == 'occlusion':
        # pre-registered fallback: occlusion not achievable -> plan as a normal layout and say so
        alt = dict(entry, condition='normal')
        plan = plan_layout(ctx, state, alt, centering, rng, insertion, max_tries)
        plan.notes.append(f'occlusion infeasible with this camera/object geometry (best {best_occl[0]:.2f})'
                          if best_occl else 'occlusion infeasible with this camera/object geometry')
        plan.condition = 'normal'
        return plan
    raise PlanningError(f'layout {entry["layout_id"]}: no feasible plan in {max_tries} tries ({reasons}). '
                        'Zvětši pracovní prostor, zmenši předměty nebo prsty v konfiguraci, zkontroluj kameru.')


def move_waypoints(ctx: Context, mv: dict) -> list[tuple[str, list[float], str]]:
    """(label, pose, speed_kind) for one move; speed_kind: fast | near. Gripper actions are labels
    without poses: ('close'|'open', None, '')."""
    obj = ctx.objects[mv['object_id']]
    rel = float(ctx.cfg['motion']['place_release_above_m'])
    # slow phase starts near_height above the object's top, not only above the grasp height
    near = float(ctx.cfg['motion']['near_height_m']) + float(obj['height_m']) - float(obj.get('grasp_height_m', obj['height_m'] / 2))
    zt = ctx.transfer_z
    px, py = mv['pick_x'], mv['pick_y']
    zg = ctx.grasp_z(obj, px, py)
    a1 = mv['pick_alpha']
    w = [('above_pick', ctx.pose(px, py, zt, a1), 'fast'), ('open', None, ''),
         ('near_pick', ctx.pose(px, py, zg + near, a1), 'fast'), ('grasp', ctx.pose(px, py, zg, a1), 'near'),
         ('close', None, '')]
    if mv['center']:
        a2 = mv['center_alpha2']
        w += [('open', None, ''), ('lift_center', ctx.pose(px, py, zt, a1), 'near'),
              ('rotate_center', ctx.pose(px, py, zt, a2), 'fast'),
              ('near_center', ctx.pose(px, py, zg + near, a2), 'fast'),
              ('grasp_center', ctx.pose(px, py, zg, a2), 'near'), ('close', None, '')]
    a_hold = mv['center_alpha2'] if mv['center'] else a1
    w += [('lift', ctx.pose(px, py, zt, a_hold), 'near')]
    qx, qy = mv['place_x'], mv['place_y']
    zp = ctx.grasp_z(obj, qx, qy) + rel
    a3 = mv['place_alpha']
    w += [('above_place', ctx.pose(qx, qy, zt, a3), 'fast'), ('near_place', ctx.pose(qx, qy, zp + near, a3), 'fast'),
          ('place', ctx.pose(qx, qy, zp, a3), 'near'), ('open', None, ''),
          ('retreat', ctx.pose(qx, qy, zp + near, a3), 'near'), ('above_place_out', ctx.pose(qx, qy, zt, a3), 'fast')]
    return w


def ready_pose(ctx: Context) -> list[float]:
    """Above the workspace centre at transfer height (target of the joint move from HOME)."""
    x = (ctx.cfg['workspace']['x_m'][0] + ctx.cfg['workspace']['x_m'][1]) / 2
    y = (ctx.cfg['workspace']['y_m'][0] + ctx.cfg['workspace']['y_m'][1]) / 2
    return ctx.pose(x, y, ctx.transfer_z, ctx.closing_offset)
