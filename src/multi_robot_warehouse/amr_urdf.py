"""Procedural URDF builder for color-coded warehouse Autonomous Mobile Robots (AMRs)."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

# Physical geometry constants shared by PyBullet bodies and clearance metrics
AMR_RADIUS = 0.28  # m (chassis cylindrical collision envelope radius -> 0.56 m diameter)
AMR_HEIGHT = 0.18  # m (chassis height)
AMR_MASS = 18.0    # kg
PALLET_SIZE = (0.34, 0.34, 0.16)  # m (L, W, H)


def generate_amr_urdf(
    robot_id: int,
    rgb: Tuple[float, float, float],
    output_dir: Path,
) -> Path:
    """Write a procedural URDF for a low-profile differential-drive warehouse AMR."""
    output_dir.mkdir(parents=True, exist_ok=True)
    urdf_path = output_dir / f"amr_{robot_id}.urdf"

    r, g, b = rgb
    # Lighter accent color for LED beacon ring
    lr = min(1.0, r * 0.65 + 0.35)
    lg = min(1.0, g * 0.65 + 0.35)
    lb = min(1.0, b * 0.65 + 0.35)

    urdf_xml = f"""<?xml version="1.0"?>
<robot name="warehouse_amr_{robot_id}">
  <material name="chassis_dark">
    <color rgba="0.16 0.19 0.24 1.0"/>
  </material>
  <material name="body_accent">
    <color rgba="{r:.3f} {g:.3f} {b:.3f} 1.0"/>
  </material>
  <material name="led_ring">
    <color rgba="{lr:.3f} {lg:.3f} {lb:.3f} 1.0"/>
  </material>
  <material name="deck_steel">
    <color rgba="0.58 0.62 0.68 1.0"/>
  </material>
  <material name="bumper_yellow">
    <color rgba="0.95 0.78 0.12 1.0"/>
  </material>

  <link name="base_link">
    <inertial>
      <origin xyz="0 0 0.09" rpy="0 0 0"/>
      <mass value="{AMR_MASS:.2f}"/>
      <inertia ixx="0.42" ixy="0.0" ixz="0.0" iyy="0.42" iyz="0.0" izz="0.70"/>
    </inertial>

    <!-- Primary cylindrical collision envelope for accurate contact & clearance checks -->
    <collision>
      <origin xyz="0 0 0.09" rpy="0 0 0"/>
      <geometry>
        <cylinder radius="{AMR_RADIUS:.3f}" length="{AMR_HEIGHT:.3f}"/>
      </geometry>
    </collision>

    <!-- Lower dark armored skirt -->
    <visual>
      <origin xyz="0 0 0.055" rpy="0 0 0"/>
      <geometry>
        <cylinder radius="{AMR_RADIUS:.3f}" length="0.09"/>
      </geometry>
      <material name="chassis_dark"/>
    </visual>

    <!-- Color-coded upper chassis shell -->
    <visual>
      <origin xyz="0 0 0.125" rpy="0 0 0"/>
      <geometry>
        <cylinder radius="{AMR_RADIUS - 0.015:.3f}" length="0.06"/>
      </geometry>
      <material name="body_accent"/>
    </visual>

    <!-- Glowing status LED ring -->
    <visual>
      <origin xyz="0 0 0.160" rpy="0 0 0"/>
      <geometry>
        <cylinder radius="{AMR_RADIUS - 0.035:.3f}" length="0.016"/>
      </geometry>
      <material name="led_ring"/>
    </visual>

    <!-- Top pallet lift platform -->
    <visual>
      <origin xyz="0 0 0.180" rpy="0 0 0"/>
      <geometry>
        <box size="0.34 0.34 0.024"/>
      </geometry>
      <material name="deck_steel"/>
    </visual>

    <!-- Front directional bumper indicator (+X is forward) -->
    <visual>
      <origin xyz="{AMR_RADIUS - 0.02:.3f} 0 0.095" rpy="0 0 0"/>
      <geometry>
        <box size="0.06 0.22 0.045"/>
      </geometry>
      <material name="bumper_yellow"/>
    </visual>
  </link>
</robot>
"""
    urdf_path.write_text(urdf_xml, encoding="utf-8")
    return urdf_path
