import * as THREE from 'three';

/**
 * Bilinearly samples a normalized 2D Grad-CAM heatmap grid (`heatmap[row][col]` in [0, 1])
 * at normalized image coordinates `(u, v)` in [0, 1] x [0, 1].
 */
export function sampleHeatmapGrid(grid: number[][], u: number, v: number): number {
  const rows = grid.length;
  const cols = rows > 0 ? grid[0].length : 0;
  if (rows === 0 || cols === 0) return 0;

  const cu = Math.min(1, Math.max(0, u)) * (cols - 1);
  const cv = Math.min(1, Math.max(0, v)) * (rows - 1);

  const c0 = Math.floor(cu);
  const c1 = Math.min(cols - 1, c0 + 1);
  const r0 = Math.floor(cv);
  const r1 = Math.min(rows - 1, r0 + 1);

  const dc = cu - c0;
  const dr = cv - r0;

  const v00 = grid[r0]?.[c0] ?? 0;
  const v01 = grid[r0]?.[c1] ?? 0;
  const v10 = grid[r1]?.[c0] ?? 0;
  const v11 = grid[r1]?.[c1] ?? 0;

  const top = v00 * (1 - dc) + v01 * dc;
  const bot = v10 * (1 - dc) + v11 * dc;
  return Math.min(1, Math.max(0, top * (1 - dr) + bot * dr));
}

/**
 * Maps a scalar intensity t in [0, 1] to a perceptually clear Jet/Thermal clinical RGB tuple in [0, 1].
 * Low activation transitions through cool slate-blue/cyan; moderate becomes amber/yellow; peak hotspots glow crimson.
 */
export function heatmapIntensityToRgb(
  t: number,
  baseRgb: [number, number, number] = [0.22, 0.35, 0.55]
): [number, number, number] {
  const clamped = Math.min(1, Math.max(0, t));
  if (clamped < 0.12) {
    return baseRgb;
  }

  let r = 0;
  let g = 0;
  let b = 0;
  if (clamped < 0.35) {
    const k = (clamped - 0.12) / 0.23;
    r = 0.05;
    g = 0.35 + 0.55 * k;
    b = 0.92;
  } else if (clamped < 0.65) {
    const k = (clamped - 0.35) / 0.30;
    r = 0.05 + 0.92 * k;
    g = 0.90;
    b = 0.92 * (1 - k);
  } else {
    const k = (clamped - 0.65) / 0.35;
    r = 0.98;
    g = 0.90 * (1 - k * 0.82);
    b = 0.08 * (1 - k);
  }

  const blend = Math.min(1, (clamped - 0.12) / 0.35);
  return [
    baseRgb[0] * (1 - blend) + r * blend,
    baseRgb[1] * (1 - blend) + g * blend,
    baseRgb[2] * (1 - blend) + b * blend,
  ];
}

export interface ProjectHeatmapOptions {
  flipHorizontal?: boolean;
  lateralGrid?: number[][] | null;
  baseRgb?: [number, number, number];
  globalBounds?: {
    minX: number;
    maxX: number;
    minY: number;
    maxY: number;
    minZ: number;
    maxZ: number;
  };
}

/**
 * Applies back-projected 2D Grad-CAM activations as vertex colors on a Three.js BufferGeometry.
 * When `globalBounds` is supplied, normalization is consistent across bilateral left+right sub-meshes.
 */
export function applyGradCamVertexColors(
  geometry: THREE.BufferGeometry,
  frontalGrid: number[][],
  options: ProjectHeatmapOptions = {}
): void {
  const posAttr = geometry.getAttribute('position');
  if (!posAttr || frontalGrid.length === 0) return;

  let bounds = options.globalBounds;
  if (!bounds) {
    geometry.computeBoundingBox();
    const bb = geometry.boundingBox;
    if (!bb) return;
    bounds = {
      minX: bb.min.x,
      maxX: bb.max.x,
      minY: bb.min.y,
      maxY: bb.max.y,
      minZ: bb.min.z,
      maxZ: bb.max.z,
    };
  }

  const spanX = Math.max(bounds.maxX - bounds.minX, 1e-3);
  const spanY = Math.max(bounds.maxY - bounds.minY, 1e-3);
  const spanZ = Math.max(bounds.maxZ - bounds.minZ, 1e-3);
  const flipH = Boolean(options.flipHorizontal);
  const baseRgb = options.baseRgb ?? [0.22, 0.36, 0.54];
  const lateral = options.lateralGrid && options.lateralGrid.length > 0 ? options.lateralGrid : null;

  const colors = new Float32Array(posAttr.count * 3);
  for (let i = 0; i < posAttr.count; i++) {
    const x = posAttr.getX(i);
    const y = posAttr.getY(i);
    const z = posAttr.getZ(i);

    const uFrontal = flipH ? (bounds.maxX - x) / spanX : (x - bounds.minX) / spanX;
    const vSupInf = (bounds.maxZ - z) / spanZ;
    let heat = sampleHeatmapGrid(frontalGrid, uFrontal, vSupInf);

    if (lateral) {
      const uLat = (y - bounds.minY) / spanY;
      const latHeat = sampleHeatmapGrid(lateral, uLat, vSupInf);
      heat = Math.sqrt(Math.max(0, heat * latHeat));
    }

    const [r, g, b] = heatmapIntensityToRgb(heat, baseRgb);
    colors[i * 3] = r;
    colors[i * 3 + 1] = g;
    colors[i * 3 + 2] = b;
  }

  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
}
