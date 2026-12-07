"""Kubric scene generator.  Runs INSIDE the official Kubric container:

    docker run --rm -v $PWD:/code -v $SIBPO_DATA:/data kubricdockerhub/kubruntu \
        python3 /code/sibpo/data/kubric_worker.py --family throw --index 17 --split train --out /data/kubric

Families (Appendix B: "throws, bounces and collisions of rigid objects generated with the
public Kubric simulator, 4,000 histories per family with the restitution and initial
velocity drawn per scene"):
  throw   : a GSO object leaves the frame-0 pose with an unobserved velocity; outcome =
            landing position along the throw direction
  bounce  : an object dropped from rest with unobserved restitution; outcome = bounces
  collide : a projectile slides into a resting target; unobserved speed / mass / restitution;
            outcome = exit direction of the projectile
  pisadist: PisaBench distribution-protocol first frames (single object, no shadows,
            camera height 0.4-0.6 m, depth in [2, 18] m left open by the image)

--resim N re-runs ONLY the simulator N times from the same frame-0 pose with restitution,
mass and initial speed redrawn from the training ranges (Kubric test split, 500 per scene),
and stores the raw outcome of each re-simulation in image space.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

W, H, FPS, T = 448, 256, 16, 25          # rendered at the training resolution, 16 fps, 25 frames
RANGES = {
    "throw": dict(speed=(1.0, 4.0), vz=(0.0, 2.0), height=(0.5, 1.5), restitution=(0.1, 0.7), mass=(0.2, 2.0)),
    "bounce": dict(height=(0.5, 2.0), restitution=(0.3, 0.9), mass=(0.2, 2.0)),
    "collide": dict(speed=(1.0, 4.0), restitution=(0.1, 0.9), mass=(0.2, 2.0), target_mass=(0.2, 2.0)),
}


def _u(rng, lo_hi):
    return float(rng.uniform(*lo_hi))


def build_scene(family, seed, split, resim_params=None, render=True):
    import kubric as kb
    from kubric.simulator.pybullet import PyBullet as KubricSimulator

    rng = np.random.RandomState(seed)
    scene = kb.Scene(resolution=(W, H), frame_start=1, frame_end=T, frame_rate=FPS, step_rate=240)
    sim = KubricSimulator(scene)
    gso = kb.AssetSource.from_manifest("gs://kubric-public/assets/GSO/GSO.json")
    hdri = kb.AssetSource.from_manifest("gs://kubric-public/assets/HDRI_haven/HDRI_haven.json")
    kubasic = kb.AssetSource.from_manifest("gs://kubric-public/assets/KuBasic/KuBasic.json")
    train_ids, test_ids = gso.get_test_split(fraction=0.1)
    obj_ids = train_ids if split != "test" else test_ids
    hdri_train, hdri_test = hdri.get_test_split(fraction=0.1)
    renderer = None
    if render:
        from kubric.renderer.blender import Blender as KubricRenderer
        import bpy
        renderer = KubricRenderer(scene, use_denoising=True, samples_per_pixel=64)
        bg = hdri.create(asset_id=rng.choice(hdri_train if split != "test" else hdri_test))
        renderer._set_ambient_light_hdri(bg.filename)
        dome = kubasic.create(asset_id="dome", name="dome", friction=0.3, restitution=0.5, static=True, background=True)
        scene += dome
        node = dome.linked_objects[renderer].data.materials[0].node_tree.nodes["Image Texture"]
        node.image = bpy.data.images.load(bg.filename)
    floor = kb.Cube(name="floor", scale=(20, 20, 0.05), position=(0, 0, -0.05), static=True,
                    friction=0.5, restitution=0.5)
    scene += floor
    scene.metadata["floor_object"] = "floor"
    globals()["_FLOOR"] = floor

    p = resim_params or {}
    meta = {"family": family, "seed": seed}
    cam_h = 0.5
    if family == "pisadist":
        cam_h = float(rng.uniform(0.4, 0.6))
    scene.camera = kb.PerspectiveCamera(focal_length=35.0, sensor_width=32)
    if family == "pisadist":
        scene.camera.position = (0, -0.0, cam_h)
        scene.camera.look_at((0, 10.0, cam_h))           # level camera: the image fixes Y only up to depth
    else:
        az = rng.uniform(0, 2 * np.pi)
        scene.camera.position = (6 * np.cos(az), 6 * np.sin(az), rng.uniform(1.0, 2.0))
        scene.camera.look_at((0, 0, 0.4))

    def add_obj(name, scale, position, mass, restitution, velocity=(0, 0, 0)):
        o = gso.create(asset_id=rng.choice(obj_ids), name=name)
        o.scale = scale / np.max(o.bounds[1] - o.bounds[0])
        o.position, o.velocity, o.mass = position, velocity, mass
        o.friction, o.restitution = 0.5, restitution
        yaw = rng.uniform(0, 360)
        o.quaternion = kb.Quaternion(axis=[0, 0, 1], degrees=yaw)
        if name == "obj":
            meta["visible_pose"] = float(yaw)
        scene.add(o)
        return o

    if family == "throw":
        r = RANGES["throw"]
        d = rng.uniform(0, 2 * np.pi)
        speed, vz = p.get("speed", _u(rng, r["speed"])), p.get("vz", _u(rng, r["vz"]))
        h0 = _u(rng, r["height"])
        obj = add_obj("obj", 0.25, (0, 0, h0), p.get("mass", _u(rng, r["mass"])), p.get("restitution", _u(rng, r["restitution"])),
                      (speed * np.cos(d), speed * np.sin(d), vz))
        meta.update(direction=[float(np.cos(d)), float(np.sin(d))], prompt=f"A {obj.asset_id.replace('_', ' ')} is thrown.",
                    initial_speed_mps=float(np.hypot(speed, vz)), restitution=float(obj.restitution), mass_ratio=float(obj.mass))
    elif family == "bounce":
        r = RANGES["bounce"]
        obj = add_obj("obj", 0.2, (0, 0, _u(rng, r["height"])), p.get("mass", _u(rng, r["mass"])),
                      p.get("restitution", _u(rng, r["restitution"])))
        meta.update(prompt=f"A {obj.asset_id.replace('_', ' ')} is dropped onto the floor.",
                    initial_speed_mps=0.0, restitution=float(obj.restitution), mass_ratio=float(obj.mass))
    elif family == "collide":
        r = RANGES["collide"]
        d = rng.uniform(0, 2 * np.pi)
        target = add_obj("target", 0.25, (0, 0, 0.13), p.get("target_mass", _u(rng, r["target_mass"])), p.get("restitution", _u(rng, r["restitution"])))
        start = np.array([-1.2 * np.cos(d) + rng.uniform(-0.1, 0.1), -1.2 * np.sin(d) + rng.uniform(-0.1, 0.1), 0.13])
        speed = p.get("speed", _u(rng, r["speed"]))
        obj = add_obj("obj", 0.2, tuple(start), p.get("mass", _u(rng, r["mass"])), p.get("restitution", _u(rng, r["restitution"])),
                      (speed * np.cos(d), speed * np.sin(d), 0))
        meta.update(direction=[float(np.cos(d)), float(np.sin(d))],
                    prompt=f"A {obj.asset_id.replace('_', ' ')} slides into a {target.asset_id.replace('_', ' ')}.",
                    initial_speed_mps=float(speed), restitution=float(obj.restitution),
                    mass_ratio=float(obj.mass / target.mass))
    elif family == "pisadist":
        # the object's bottom is seen at elevation tan_e above the horizon; at depth Z it starts at
        # height Y = cam_h + Z tan_e, so the image fixes the drop height only up to the unknown depth
        Z = float(rng.uniform(2, 18))
        f_px = 35.0 / 32 * W
        cy = H / 2
        tan_e = float(rng.uniform(0.03, 0.10))
        v = cy - tan_e * f_px
        Y = cam_h + Z * tan_e
        size = 0.012 * Z                              # object scaled with depth so the image looks the same
        obj = add_obj("obj", size, (0, Z, Y + size / 2), 1.0, 0.2)
        meta.update(prompt=f"A {obj.asset_id.replace('_', ' ')} falls.", camera_height=cam_h, focal_px=f_px, cy=cy,
                    bottom_row=float(v), depth=Z, elevation_tan=tan_e)
        if render:
            scene.metadata["disable_shadows"] = True
    anim, coll = sim.run(frame_start=0, frame_end=T + 1)
    return scene, renderer, obj, anim, coll, meta, locals().get("target")


def _project(scene, xyz, frame):
    u, v, _ = scene.camera.project_point(point3d=xyz, frame=frame)
    return np.array([u * W, v * H])


def outcome_raw(family, scene, obj, anim, coll, meta, target=None):
    """Image-space outcome of one simulation, with the same definitions as the readouts."""
    pos = np.array(anim[obj]["position"])            # [T+1, 3]
    pts = np.array([_project(scene, pos[t], t) for t in range(1, T + 1)])
    if family == "throw":
        z = pos[1:, 2]
        land = int(np.argmax(z < 0.13 + 0.02)) if np.any(z < 0.15) else None
        if land is None:
            return None
        d3 = np.array(meta["direction"] + [0.0])
        dimg = _project(scene, pos[1] + 0.5 * d3, 1) - pts[0]
        dimg = dimg / (np.linalg.norm(dimg) + 1e-9)
        return float((pts[land] - pts[0]) @ dimg / W)
    if family == "bounce":
        z = pos[1:, 2]
        floor = z.min()
        n, air = 0, False
        for val in z[int(np.argmin(np.abs(z - floor) < 0.01)):]:
            if not air and val - floor > 0.03:
                air = True
            elif air and val - floor < 0.01:
                n, air = n + 1, False
        return n
    if family == "collide":
        tpos = np.array(anim[target]["position"])
        moved = np.linalg.norm(tpos[1:, :2] - tpos[1, :2], axis=1) > 0.01
        if not moved.any():
            return None
        t0 = int(np.argmax(moved))
        t1 = min(t0 + 4, T - 1)
        dx, dy = pts[t1] - pts[t0]
        return float(np.arctan2(dy, dx)) if np.hypot(dx, dy) >= 1.0 else None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=["throw", "bounce", "collide", "pisadist"])
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--resim", type=int, default=0)
    a = ap.parse_args()
    seed = {"train": 0, "val": 10**6, "test": 2 * 10**6}[a.split] + {"throw": 0, "bounce": 1, "collide": 2, "pisadist": 3}[a.family] * 10**5 + a.index
    out = os.path.join(a.out, a.family, a.split, f"{a.index:05d}")
    os.makedirs(out, exist_ok=True)
    scene, renderer, obj, anim, coll, meta, target = build_scene(a.family, seed, a.split)
    data = renderer.render()
    seg = data["segmentation"][..., 0]
    np.savez_compressed(os.path.join(out, "frames.npz"), frames=data["rgba"][..., :3].astype(np.uint8))
    np.savez_compressed(os.path.join(out, "object_mask0.npz"), mask=seg[0] == obj.segmentation_id)
    np.savez_compressed(os.path.join(out, "ground_mask0.npz"), mask=seg[0] == _FLOOR.segmentation_id)
    np.savez_compressed(os.path.join(out, "record_masks.npz"), masks=(seg == obj.segmentation_id)[:, None])
    if target is not None:
        np.savez_compressed(os.path.join(out, "target_mask0.npz"), mask=seg[0] == target.segmentation_id)
    if a.family != "pisadist":
        pts0 = _project(scene, np.array(anim[obj]["position"])[1], 1)
        if "direction" in meta:
            d3 = np.array(meta["direction"] + [0.0])
            dimg = _project(scene, np.array(anim[obj]["position"])[1] + 0.5 * d3, 1) - pts0
            meta["throw_dir_xy"] = (dimg / (np.linalg.norm(dimg) + 1e-9)).tolist()
        meta["record_raw"] = outcome_raw(a.family, scene, obj, anim, coll, meta, target)
    if a.resim:
        rr, rp = [], []
        rng = np.random.RandomState(seed + 7)
        ranges = RANGES[a.family]
        for k in range(a.resim):
            params = {key: _u(rng, rngs) for key, rngs in ranges.items() if key != "height"}
            s2, _, o2, an2, co2, m2, t2 = build_scene(a.family, seed, a.split, resim_params=params, render=False)
            rr.append(outcome_raw(a.family, s2, o2, an2, co2, {**m2, **meta}, t2))
            params.update(initial_speed_mps=m2.get("initial_speed_mps"), restitution=m2.get("restitution"),
                          mass_ratio=m2.get("mass_ratio"))
            rp.append(params)
        meta["resim_raw"] = rr
        meta["resim_params"] = rp
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"))


if __name__ == "__main__":
    main()
