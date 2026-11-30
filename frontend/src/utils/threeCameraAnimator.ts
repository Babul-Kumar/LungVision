import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';

export type AnatomicalCameraPreset = 'AP' | 'PA' | 'RL' | 'LL' | 'SI' | 'OBLIQUE';

export interface CameraTransitionState {
  active: boolean;
  startTime: number;
  durationMs: number;
  fromPos: THREE.Vector3;
  toPos: THREE.Vector3;
  fromUp: THREE.Vector3;
  toUp: THREE.Vector3;
  fromTarget: THREE.Vector3;
  toTarget: THREE.Vector3;
}

export const createCameraTransitionState = (): CameraTransitionState => ({
  active: false,
  startTime: 0,
  durationMs: 380,
  fromPos: new THREE.Vector3(),
  toPos: new THREE.Vector3(),
  fromUp: new THREE.Vector3(0, 0, 1),
  toUp: new THREE.Vector3(0, 0, 1),
  fromTarget: new THREE.Vector3(),
  toTarget: new THREE.Vector3(),
});

/**
 * Computes canonical anatomical camera position and up-vector around a target center.
 */
export const computeCameraPresetPose = (
  view: AnatomicalCameraPreset,
  dist: number,
  center: THREE.Vector3 = new THREE.Vector3(0, 0, 0),
  obliqueElevationRatio: number = 0.42
): { position: THREE.Vector3; up: THREE.Vector3; target: THREE.Vector3 } => {
  const safeDist = Math.max(dist, 40);
  const up = new THREE.Vector3(0, 0, 1);
  let offset: THREE.Vector3;

  switch (view) {
    case 'AP':
      offset = new THREE.Vector3(0, -safeDist, 0);
      break;
    case 'PA':
      offset = new THREE.Vector3(0, safeDist, 0);
      break;
    case 'RL':
      offset = new THREE.Vector3(safeDist, 0, 0);
      break;
    case 'LL':
      offset = new THREE.Vector3(-safeDist, 0, 0);
      break;
    case 'SI':
      offset = new THREE.Vector3(0, 0, safeDist);
      up.set(0, 1, 0);
      break;
    case 'OBLIQUE':
    default:
      offset = new THREE.Vector3(0, -safeDist, safeDist * obliqueElevationRatio);
      break;
  }

  return {
    position: center.clone().add(offset),
    up,
    target: center.clone(),
  };
};

/**
 * Schedules a smooth ease-out camera transition interpolated inside the rAF loop.
 */
export const scheduleCameraTransition = (
  state: CameraTransitionState,
  camera: THREE.PerspectiveCamera,
  controls: OrbitControls,
  toPos: THREE.Vector3,
  toUp: THREE.Vector3,
  toTarget: THREE.Vector3,
  durationMs: number = 380
): void => {
  state.active = true;
  state.startTime = performance.now();
  state.durationMs = durationMs;
  state.fromPos.copy(camera.position);
  state.toPos.copy(toPos);
  state.fromUp.copy(camera.up);
  state.toUp.copy(toUp);
  state.fromTarget.copy(controls.target);
  state.toTarget.copy(toTarget);
};

export const cancelCameraTransition = (state: CameraTransitionState): void => {
  state.active = false;
};

/**
 * Advances active camera interpolation and returns true while animating.
 */
export const stepCameraTransition = (
  state: CameraTransitionState,
  camera: THREE.PerspectiveCamera,
  controls: OrbitControls,
  now: number = performance.now()
): boolean => {
  if (!state.active) return false;
  const elapsed = Math.max(0, now - state.startTime);
  const rawT = Math.min(1, elapsed / Math.max(1, state.durationMs));
  // Cubic ease-out for responsive, natural settle
  const eased = 1 - Math.pow(1 - rawT, 3);

  camera.position.lerpVectors(state.fromPos, state.toPos, eased);
  camera.up.lerpVectors(state.fromUp, state.toUp, eased).normalize();
  controls.target.lerpVectors(state.fromTarget, state.toTarget, eased);

  if (rawT >= 1) {
    state.active = false;
  }
  return state.active;
};

/**
 * Formats user-friendly orientation badge text from current camera position.
 */
export const formatAnatomicalViewLabel = (pos: THREE.Vector3): string => {
  const x = Math.abs(pos.x);
  const y = Math.abs(pos.y);
  const z = Math.abs(pos.z);

  if (z > x * 2 && z > y * 2) {
    return pos.z > 0 ? 'Superior (Top)' : 'Inferior (Bottom)';
  }
  if (y > x * 1.5 && y > z * 1.5) {
    return pos.y < 0 ? 'Frontal (AP)' : 'Posterior (PA)';
  }
  if (x > y * 1.5 && x > z * 1.5) {
    return pos.x > 0 ? 'Right Side' : 'Left Side';
  }
  return '3D Oblique';
};

/**
 * Captures and downloads a crisp PNG snapshot from a Three.js WebGLRenderer.
 */
export const triggerCanvasPngSnapshot = (
  renderer: THREE.WebGLRenderer | null,
  filename: string
): void => {
  if (!renderer) return;
  const dataUrl = renderer.domElement.toDataURL('image/png');
  const link = document.createElement('a');
  link.download = filename;
  link.href = dataUrl;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
};
