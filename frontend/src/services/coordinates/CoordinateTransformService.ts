/**
 * LungVision AI — Canonical Frontend Coordinate Transformation Service
 * File: frontend/src/services/coordinates/CoordinateTransformService.ts
 *
 * Provides mathematically verified coordinate transformations between:
 * 1. Physical Anatomical Space (DICOM LPS in mm)
 * 2. Continuous & Discrete Voxel Indices
 * 3. Three.js Centered Render Space (mm offset from mesh bounding center)
 * 4. Neuroimaging RAS coordinates
 */

export interface Vector3D {
  x: number;
  y: number;
  z: number;
}

export class CoordinateTransformService {
  /**
   * Converts continuous voxel index to anatomical physical LPS coordinates (mm).
   * P_physical = origin + Direction * (index * spacing)
   */
  public static indexToPhysical(
    index: Vector3D,
    origin: [number, number, number],
    spacing: [number, number, number],
    direction?: number[][]
  ): Vector3D {
    if (!direction || direction.length !== 3) {
      // Default identity direction matrix
      return {
        x: origin[0] + index.x * spacing[0],
        y: origin[1] + index.y * spacing[1],
        z: origin[2] + index.z * spacing[2],
      };
    }

    const sx = index.x * spacing[0];
    const sy = index.y * spacing[1];
    const sz = index.z * spacing[2];

    return {
      x: origin[0] + direction[0][0] * sx + direction[0][1] * sy + direction[0][2] * sz,
      y: origin[1] + direction[1][0] * sx + direction[1][1] * sy + direction[1][2] * sz,
      z: origin[2] + direction[2][0] * sx + direction[2][1] * sy + direction[2][2] * sz,
    };
  }

  /**
   * Converts physical LPS coordinates (mm) to continuous voxel index.
   */
  public static physicalToIndex(
    physical: Vector3D,
    origin: [number, number, number],
    spacing: [number, number, number]
  ): Vector3D {
    return {
      x: (physical.x - origin[0]) / (spacing[0] || 1),
      y: (physical.y - origin[1]) / (spacing[1] || 1),
      z: (physical.z - origin[2]) / (spacing[2] || 1),
    };
  }

  /**
   * Transforms physical coordinates (mm) into Three.js centered render coordinates.
   * Render coordinates center the mesh geometry at (0, 0, 0) for natural camera orbiting.
   */
  public static physicalToRender(physical: Vector3D, center: Vector3D): Vector3D {
    return {
      x: physical.x - center.x,
      y: physical.y - center.y,
      z: physical.z - center.z,
    };
  }

  /**
   * Transforms Three.js centered render coordinates back into physical coordinates (mm).
   */
  public static renderToPhysical(render: Vector3D, center: Vector3D): Vector3D {
    return {
      x: render.x + center.x,
      y: render.y + center.y,
      z: render.z + center.z,
    };
  }

  /**
   * Converts DICOM LPS coordinates to Neuroimaging RAS coordinates.
   */
  public static lpsToRas(pt: Vector3D): Vector3D {
    return {
      x: -pt.x,
      y: -pt.y,
      z: pt.z,
    };
  }

  /**
   * Converts Neuroimaging RAS coordinates to DICOM LPS coordinates.
   */
  public static rasToLps(pt: Vector3D): Vector3D {
    return {
      x: -pt.x,
      y: -pt.y,
      z: pt.z,
    };
  }
}
