#!/usr/bin/env python3
"""Writes the shelves of isaacimi with open bins, and with cubes at random places in the bins of some shelves.

isaacimi treats the bins as solid boxes. That is enough to move them, but nothing can lie inside.

    make_shelf.py cell_shelf.usda [--seed 1] [--shelves one] [--second] [--many]

--second replaces the last shelf of the row by a copy of the single one, as they have slightly different shapes.
"""

import argparse
import math
import random
from pathlib import Path

from pxr import Gf, Usd, UsdGeom, UsdPhysics

SOURCE = Path(__file__).resolve().parents[3] / "isaacimi" / "examples" / "environments" / "shelf_group_light.usda"
SHELF = "/Root/shelf_group/shelf_with_bins_04/shelf_with_bins"
OTHER_SHELVES = ["shelf_with_bins", *(f"shelf_with_bins_0{i}" for i in (1, 2, 3, 5))]
SECOND_SHELF, SECOND_OFFSET = "/Root/second/shelf", (2.24, 3.02)  # m, from the single shelf
BINS = ["euro_bin", *(f"euro_bin_0{i}" for i in range(1, 6))]

# A bin in the frame of its mesh, in millimetres
CORNER, SIZE = (189.12, 87.59, 0.0), (600.0, 400.0, 200.0)
WALL, FLOOR = 18.0, 4.0  # the walls are thin, but they lean outwards

CUBE, CUBE_MASS = 50.0, 0.1  # mm, kg
MAIN, OTHERS = 7, 3  # cubes in a bin with many cubes
COLORS = {"blue": (0.05, 0.2, 0.85), "green": (0.05, 0.6, 0.15), "yellow": (0.95, 0.8, 0.05)}


def open_bin(stage, mesh) -> None:
    """Replace the solid collision shape by a floor and four walls."""
    UsdPhysics.CollisionAPI(mesh).CreateCollisionEnabledAttr().Set(False)
    (x, y, z), (length, width, height) = CORNER, SIZE
    boxes = {
        "floor": ((x, y, z), (length, width, FLOOR)),
        "front": ((x, y, z), (WALL, width, height)),
        "back": ((x + length - WALL, y, z), (WALL, width, height)),
        "right": ((x, y, z), (length, WALL, height)),
        "left": ((x, y + width - WALL, z), (length, WALL, height)),
    }
    for name, (corner, size) in boxes.items():
        box = UsdGeom.Cube.Define(stage, mesh.GetPath().AppendChild(name))
        box.CreateSizeAttr(1.0)
        box.AddTranslateOp().Set(Gf.Vec3d(*(c + s / 2 for c, s in zip(corner, size))))
        box.AddScaleOp().Set(Gf.Vec3f(*size))
        box.CreatePurposeAttr(UsdGeom.Tokens.guide)  # not drawn
        UsdPhysics.CollisionAPI.Apply(box.GetPrim())


def random_places(rng, count: int) -> list:
    """Places (x, y, angle) on the floor of a bin that do not overlap."""
    margin = WALL + 0.75 * CUBE  # to the centre of a cube, whatever its angle
    places = []
    while len(places) < count:
        x, y = (corner + rng.uniform(margin, size - margin) for corner, size in zip(CORNER[:2], SIZE[:2]))
        if all(math.hypot(x - other[0], y - other[1]) > 1.45 * CUBE for other in places):
            places.append((x, y, rng.uniform(0, 90)))
    return places


def many_colors(rng) -> list:
    """The colours for a full bin: MAIN of one colour, and OTHERS that do not belong to it."""
    main = rng.choice(list(COLORS))
    return [main] * MAIN + [rng.choice([color for color in COLORS if color != main]) for _ in range(OTHERS)]


def add_cube(stage, path: str, pose: Gf.Matrix4d, color) -> None:
    prim = UsdGeom.Xform.Define(stage, path)
    prim.AddTransformOp().Set(pose)
    UsdPhysics.RigidBodyAPI.Apply(prim.GetPrim())
    UsdPhysics.MassAPI.Apply(prim.GetPrim()).CreateMassAttr(CUBE_MASS)
    cube = UsdGeom.Cube.Define(stage, f"{path}/shape")
    cube.CreateSizeAttr(CUBE)
    cube.CreateDisplayColorAttr([color])
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())


def add_second_shelf(stage) -> None:
    stage.GetPrimAtPath("/Root/shelf_group/shelf_with_bins_05").SetActive(False)
    original = stage.GetPrimAtPath(SHELF).GetParent()
    outer = UsdGeom.Xform.Define(stage, Path(SECOND_SHELF).parent.as_posix())
    copy = stage.DefinePrim(SECOND_SHELF)
    copy.GetReferences().AddReference(str(SOURCE), str(original.GetPath()))
    cache = UsdGeom.XformCache()
    goal = cache.GetLocalToWorldTransform(original) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(*SECOND_OFFSET, 0))
    outer.AddTransformOp().Set(cache.GetLocalToWorldTransform(copy).GetInverse() * goal)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--shelves", choices=["all", "one"], default="all", help="one: without the five in a row")
    parser.add_argument("--second", action="store_true", help="a second filled shelf, at the end of the row")
    parser.add_argument("--many", action="store_true", help="ten cubes in each bin of the first shelf")
    arguments = parser.parse_args()
    rng = random.Random(arguments.seed)

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(arguments.output))
    root = UsdGeom.Xform.Define(stage, "/Root").GetPrim()
    root.GetReferences().AddReference(str(SOURCE))
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    if arguments.shelves == "one":
        for name in OTHER_SHELVES:
            stage.GetPrimAtPath(f"/Root/shelf_group/{name}").SetActive(False)

    cache = UsdGeom.XformCache()
    to_root = cache.GetLocalToWorldTransform(root).GetInverse()
    number = 0
    shelves = [SHELF]
    if arguments.second:
        add_second_shelf(stage)
        shelves.append(f"{SECOND_SHELF}/shelf_with_bins")
        cache.Clear()
    for name in [f"{shelf}/{name}" for shelf in shelves for name in BINS]:
        mesh = stage.GetPrimAtPath(f"{name}/euro_bin/node_/mesh_")
        open_bin(stage, mesh)
        frame = cache.GetLocalToWorldTransform(mesh) * to_root
        many = arguments.many and name.startswith(SHELF)
        colors = many_colors(rng) if many else None
        for i, (x, y, angle) in enumerate(random_places(rng, len(colors) if many else rng.randint(2, 4))):
            place = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d.ZAxis(), angle))
            place.SetTranslateOnly(Gf.Vec3d(x, y, FLOOR + CUBE / 2 + 1))
            color = colors[i] if many else rng.choice(list(COLORS))
            add_cube(stage, f"/Root/cubes/{color}_{number}", place * frame, COLORS[color])
            number += 1
    stage.Save()
    print(f"{number} cubes with seed {arguments.seed}: {arguments.output}")


if __name__ == "__main__":
    main()
