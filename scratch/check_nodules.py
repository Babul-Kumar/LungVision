import json
from pathlib import Path

data_path = Path("Viewer Result/lungvision_3d_model_data.json")
if not data_path.exists():
    data_path = Path("../Viewer Result/lungvision_3d_model_data.json")

data = json.load(open(data_path, "r", encoding="utf-8"))
orig = [-193.100006, -166.699997, -307.25]
spc = [0.7421879768371582, 0.7421879768371582, 1.25]

print("Authoritative LUNA16 Nodules from Viewer Result:")
for n in data["nodules"]:
    vx = (n["coordX_mm"] - orig[0]) / spc[0]
    vy = (n["coordY_mm"] - orig[1]) / spc[1]
    vz = (n["coordZ_mm"] - orig[2]) / spc[2]
    print(f"ID {n['id']:02d}: physical=({n['coordX_mm']:7.2f}, {n['coordY_mm']:7.2f}, {n['coordZ_mm']:7.2f}) mm | voxel=({vx:5.1f}, {vy:5.1f}, {vz:5.1f}) | host={n['host_structure']}")
